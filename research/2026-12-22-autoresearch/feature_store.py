"""Unified canonical feature-store loader aligned strictly to all_ids = train_ids + test_ids (9,298 rows)."""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

from eval_utils import CACHE_DIR
from src.config import FEATURES_DIR

KT_300K = 0.596161
TOP_MOLJEPA_MODALITIES = ("ecfp", "cls", "bioxmol", "pcba_targets", "graph", "uma", "moe", "tdc_targets")


def _fsl_to_f32(col) -> np.ndarray:
    comb = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    flat = comb.values.to_numpy(zero_copy_only=False)
    return np.ascontiguousarray(flat.reshape(len(comb), comb.type.list_size), dtype=np.float32)


def _align(table_ids: list[str], mat: np.ndarray, all_ids: list[str]) -> np.ndarray:
    pos = {lid: i for i, lid in enumerate(table_ids)}
    return np.ascontiguousarray(mat[np.array([pos[lid] for lid in all_ids], dtype=np.int64)])


def load_all_feature_blocks(data: dict, include_oneadmet: bool = True) -> dict[str, np.ndarray]:
    """Load all high-signal 2D, 3D ETKDGv3, 15-pocket Docked, ProLIF, Similarity, Mol-JEPA, and OneADMET blocks.

    Every dense matrix has shape (9298, D) where [:6509] = train_ids and [6509:] = test_ids.
    """
    all_ids = data["all_ids"]
    id_to_all = data["id_to_all"]
    n_all = len(all_ids)
    out: dict[str, np.ndarray] = {}

    # 1. CheMeleon frozen (2048)
    t = pq.read_table(FEATURES_DIR / "chemeleon" / "ligands.parquet")
    out["chemeleon"] = _align(t["ligand_id"].to_pylist(), _fsl_to_f32(t["emb"]), all_ids)

    # 2. RDKit 2D descriptors (217; stabilize notorious RDKit `Ipc` polynomial overflow >1e24 via monotone log1p)
    df2d = pq.read_table(FEATURES_DIR / "rdkit" / "2d-descriptors.parquet").to_pandas()
    if "Ipc" in df2d.columns:
        ipc = df2d["Ipc"].to_numpy(dtype=np.float64)
        df2d["Ipc"] = np.where(np.isfinite(ipc), np.sign(ipc) * np.log1p(np.abs(ipc)), np.nan)
    out["rdkit_2d"] = np.ascontiguousarray(df2d.set_index("ligand_id").loc[all_ids].to_numpy(dtype=np.float32))

    # 3. Best compact/topological RDKit fingerprints (atompair, maccs, ecfp4)
    tfp = pq.read_table(FEATURES_DIR / "rdkit" / "fingerprints.parquet", columns=["ligand_id", "atompair", "maccs", "ecfp4"])
    fp_ids = tfp["ligand_id"].to_pylist()
    out["fp_atompair"] = np.log1p(np.maximum(_align(fp_ids, _fsl_to_f32(tfp["atompair"]), all_ids), 0.0))
    out["fp_maccs"] = _align(fp_ids, _fsl_to_f32(tfp["maccs"]), all_ids)
    out["fp_ecfp4"] = np.log1p(np.maximum(_align(fp_ids, _fsl_to_f32(tfp["ecfp4"]), all_ids), 0.0))

    # 4. Uni-Mol2 ETKDGv3 atom_mean Boltzmann-300K (1536)
    et = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    e_rows = np.array([id_to_all[lid] for lid in et["ligand_id"].to_pylist()], dtype=np.int64)
    rel_e = et["rel_energy_kcal"].to_numpy(zero_copy_only=False).astype(np.float64)
    ew = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    ebw = (ew / np.maximum(np.bincount(e_rows, weights=ew, minlength=n_all)[e_rows], 1e-12)).astype(np.float32)
    u2_vac_raw = _fsl_to_f32(pq.read_table(FEATURES_DIR / "unimol2" / "etkdgv3.parquet", columns=["atom_mean"])["atom_mean"])
    w_vac = sp.csr_matrix((ebw, (e_rows, np.arange(len(e_rows)))), shape=(n_all, len(e_rows)), dtype=np.float32)
    out["u2_vac_mean_boltz"] = np.asarray(w_vac @ u2_vac_raw, dtype=np.float32)

    # 5. Mol-JEPA top modalities (512 each)
    tmj = pq.read_table(FEATURES_DIR / "moljepa" / "ligands.parquet")
    mj_ids = np.array(tmj["ligand_id"].to_pylist(), dtype=object)
    mj_mods = np.array(tmj["modality"].to_pylist(), dtype=object)
    mj_embs = _fsl_to_f32(tmj["emb"])
    for m in TOP_MOLJEPA_MODALITIES:
        mask = mj_mods == m
        out[f"moljepa_{m}"] = _align(mj_ids[mask].tolist(), mj_embs[mask], all_ids)

    # 6. Cached docked / ProLIF / DrugCLIP / SAND / UniMol2-GNINA
    out["gnina_scores"] = np.load(CACHE_DIR / "gnina_scores.npz")["X"].astype(np.float32)
    dc = np.load(CACHE_DIR / "drugclip_sand_sims.npz")
    out["drugclip_sims"] = dc["dclip_sims"].astype(np.float32)
    out["sand_sims"] = dc["sand_sims"].astype(np.float32)
    out["prolif_summary"] = np.load(CACHE_DIR / "prolif_summary.npz")["X"].astype(np.float32)
    out["prolif_res_csr"] = sp.load_npz(CACHE_DIR / "prolif_res_csr.npz").log1p()

    u2g = np.load(CACHE_DIR / "unimol2_gnina.npz")
    for k in ("u2_dock_all15_cnn", "u2_dock_herg", "u2_dock_cyp6", "u2_dock_ppb3", "u2_dock_efflux2", "u2_dock_renal3", "u2_dock_shifts"):
        out[k] = u2g[k].astype(np.float32)

    p_dom = CACHE_DIR / "adme_domain_feats.npz"
    p_dom2 = CACHE_DIR / "adme_domain_v2_feats.npz"
    p_dom3c = CACHE_DIR / "adme_domain_3d_conf_feats.npz"
    p_dom3d = CACHE_DIR / "adme_domain_3d_dock_feats.npz"
    if p_dom.exists():
        dom_parts = [np.load(p_dom)["X"].astype(np.float32)]
        if p_dom2.exists():
            dom2 = np.load(p_dom2)["X"].astype(np.float32)
            dom_parts.append(dom2)
            out["adme_domain_v2"] = dom2
        if p_dom3c.exists():
            dom3c = np.load(p_dom3c)["X"].astype(np.float32)
            dom_parts.append(dom3c)
            out["adme_domain_3d_conf"] = dom3c
        if p_dom3d.exists():
            dom3d = np.load(p_dom3d)["X"].astype(np.float32)
            dom_parts.append(dom3d)
            out["adme_domain_3d_dock"] = dom3d
        out["adme_domain"] = np.hstack(dom_parts).astype(np.float32)

    # 6b. Cached Boltz-2 affinity/co-folding scores & PairFormer protein-ligand embeddings (if extracted)
    b2_files = sorted(CACHE_DIR.glob("boltz2_affinity_gnina_*.npz")) + sorted(CACHE_DIR.glob("boltz2_cofold_pocket_*.npz"))
    if b2_files:
        b2_scores_list, b2_aff_vals, b2_aff_probs = [], [], []
        for bf in b2_files:
            pk = bf.stem.replace("boltz2_affinity_gnina_", "").replace("boltz2_cofold_pocket_", "")
            if f"boltz2_scores_{pk}" in out:
                continue
            d_b2 = np.load(bf)
            if "done" in d_b2 and int(d_b2["done"].sum()) < n_all:
                continue
            sc_raw = d_b2["scores"].astype(np.float32)
            # Keep NaNs in scores for missing poses (fold-pure imputation happens inside each model on tr_idx!)
            sc = np.where(np.isfinite(sc_raw), sc_raw, np.nan).astype(np.float32)
            em_raw = d_b2["emb"].astype(np.float32)
            em = np.where(np.isfinite(em_raw), em_raw, 0.0).astype(np.float32)
            out[f"boltz2_scores_{pk}"] = sc
            out[f"boltz2_emb_{pk}"] = em
            b2_scores_list.append(sc)
            b2_aff_vals.append(sc[:, 0:1])
            b2_aff_probs.append(sc[:, 1:2])
        if b2_scores_list:
            import warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("ignore", RuntimeWarning)
                parts = list(b2_scores_list)
                if len(b2_aff_vals) >= 2:
                    av = np.hstack(b2_aff_vals)
                    ap = np.hstack(b2_aff_probs)
                    parts.append(av - np.nanmean(av, axis=1, keepdims=True))
                    parts.append(ap - np.nanmean(ap, axis=1, keepdims=True))
                # Explicit ADME physiological contrasts (NOTE: aff_val is log10(IC50 uM), so LOWER = STRONGER binding -> nanmin!)
                c_extra = []
                cyp_pks = [pk for pk in ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8") if f"boltz2_scores_{pk}" in out]
                if len(cyp_pks) >= 2:
                    cyp_v = np.hstack([out[f"boltz2_scores_{pk}"][:, 0:1] for pk in cyp_pks])
                    cyp_p = np.hstack([out[f"boltz2_scores_{pk}"][:, 1:2] for pk in cyp_pks])
                    c_extra.extend([np.nanmin(cyp_v, axis=1, keepdims=True), np.nanmean(cyp_v, axis=1, keepdims=True), np.nanmax(cyp_p, axis=1, keepdims=True)])
                up_pks = [pk for pk in ("OCT2_SLC22A2", "OAT1_SLC22A6") if f"boltz2_scores_{pk}" in out]
                ef_pks = [pk for pk in ("MATE1_SLC47A1", "Pgp_ABCB1") if f"boltz2_scores_{pk}" in out]
                if up_pks and ef_pks:
                    up_v = np.nanmin(np.hstack([out[f"boltz2_scores_{pk}"][:, 0:1] for pk in up_pks]), axis=1, keepdims=True)
                    ef_v = np.nanmin(np.hstack([out[f"boltz2_scores_{pk}"][:, 0:1] for pk in ef_pks]), axis=1, keepdims=True)
                    up_p = np.nanmax(np.hstack([out[f"boltz2_scores_{pk}"][:, 1:2] for pk in up_pks]), axis=1, keepdims=True)
                    ef_p = np.nanmax(np.hstack([out[f"boltz2_scores_{pk}"][:, 1:2] for pk in ef_pks]), axis=1, keepdims=True)
                    # Higher (-up_v) - (-ef_v) = ef_v - up_v means STRONGER renal uptake relative to efflux (same sign as up_p - ef_p!)
                    c_extra.extend([ef_v - up_v, up_p - ef_p])
                if "boltz2_scores_HSA_ALB_Site1" in out and "boltz2_scores_AGP_ORM" in out:
                    hsa_v = out["boltz2_scores_HSA_ALB_Site1"][:, 0:1]
                    agp_v = out["boltz2_scores_AGP_ORM"][:, 0:1]
                    c_extra.extend([np.nanmin(np.hstack([hsa_v, agp_v]), axis=1, keepdims=True), hsa_v - agp_v])
                if c_extra:
                    parts.extend(c_extra)
                out["boltz2_scores_all"] = np.hstack(parts).astype(np.float32)

    # 6c. Cached Chai-1 protein-ligand confidence scores & PairFormer trunk embeddings (if extracted)
    c1_files = sorted(CACHE_DIR.glob("chai1_gnina_conf_*.npz")) + sorted(CACHE_DIR.glob("chai1_cofold_*.npz"))
    if c1_files:
        c1_scores_list, c1_iptms = [], []
        for cf in c1_files:
            pk = cf.stem.replace("chai1_gnina_conf_", "").replace("chai1_cofold_", "")
            if f"chai1_scores_{pk}" in out:
                continue
            d_c1 = np.load(cf)
            if "done" in d_c1 and int(d_c1["done"].sum()) < n_all:
                continue
            sc_raw = d_c1["scores"].astype(np.float32)
            sc = np.where(np.isfinite(sc_raw), sc_raw, np.nan).astype(np.float32)
            em_raw = d_c1["emb"].astype(np.float32)
            em = np.where(np.isfinite(em_raw), em_raw, 0.0).astype(np.float32)
            out[f"chai1_scores_{pk}"] = sc
            out[f"chai1_emb_{pk}"] = em
            c1_scores_list.append(sc)
            c1_iptms.append(sc[:, 0:1])
        if c1_scores_list:
            parts = list(c1_scores_list)
            if len(c1_iptms) >= 2:
                iv = np.hstack(c1_iptms)
                parts.append(iv - np.nanmean(iv, axis=1, keepdims=True))
            out["chai1_scores_all"] = np.hstack(parts).astype(np.float32)

    # 6d. Cached oxpig/AEV-PLIG 3D Atomic-Environment-Vector GATv2 binding affinities & embeddings (if extracted)
    aev_files = sorted(CACHE_DIR.glob("aev_plig_*.npz"))
    if aev_files:
        aev_scores_list, aev_pks = [], []
        for af in aev_files:
            pk = af.stem.replace("aev_plig_", "")
            d_a = np.load(af)
            if "done" in d_a and int(d_a["done"].sum()) < int(0.95 * n_all):
                continue
            sc_raw = d_a["scores"].astype(np.float32)
            sc = np.where(np.isfinite(sc_raw), sc_raw, np.nan).astype(np.float32)
            em_raw = d_a["emb"].astype(np.float32)
            em = np.where(np.isfinite(em_raw), em_raw, 0.0).astype(np.float32)
            out[f"aev_plig_scores_{pk}"] = sc
            out[f"aev_plig_emb_{pk}"] = em
            aev_scores_list.append(sc)
            aev_pks.append(sc[:, 0:1])
        if aev_scores_list:
            import warnings as _wa
            with _wa.catch_warnings():
                _wa.simplefilter("ignore", RuntimeWarning)
                parts = list(aev_scores_list)
                if len(aev_pks) >= 2:
                    pv = np.hstack(aev_pks)
                    parts.append(pv - np.nanmean(pv, axis=1, keepdims=True))
                cyp_a = [pk for pk in ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8") if f"aev_plig_scores_{pk}" in out]
                if len(cyp_a) >= 2:
                    cv = np.hstack([out[f"aev_plig_scores_{pk}"][:, 0:1] for pk in cyp_a])
                    parts.extend([np.nanmax(cv, axis=1, keepdims=True), np.nanmean(cv, axis=1, keepdims=True)])
                out["aev_plig_scores_all"] = np.hstack(parts).astype(np.float32)

    # 7. Cached leak-free OneADMET transfer features
    if include_oneadmet:
        p_ch = CACHE_DIR / "oneadmet_chemeleon_feats.npz"
        if p_ch.exists():
            d_ch = np.load(p_ch)
            out["oa_chemeleon_preds"] = d_ch["preds"].astype(np.float32)
            out["oa_chemeleon_emb"] = d_ch["emb"].astype(np.float32)
        p_fp = CACHE_DIR / "oneadmet_fp_mlp_feats.npz"
        if p_fp.exists():
            d_fp = np.load(p_fp)
            out["oa_fp_mlp_preds"] = d_fp["preds"].astype(np.float32)
            out["oa_fp_mlp_emb"] = d_fp["emb"].astype(np.float32)
        p_lgb = CACHE_DIR / "oneadmet_lgb_feats.npz"
        if p_lgb.exists():
            d_lgb = np.load(p_lgb)
            out["oa_lgb_preds"] = d_lgb["preds"].astype(np.float32)
        p_mf = CACHE_DIR / "oneadmet_molformer_feats.npz"
        if p_mf.exists():
            d_mf = np.load(p_mf)
            out["oa_molformer_preds"] = d_mf["preds"].astype(np.float32)
            out["oa_molformer_emb"] = d_mf["emb"].astype(np.float32)
        for key_p, key_e, fname in (
            ("ext_adme_ch_preds", "ext_adme_ch_emb", "ext_adme_chemeleon_feats.npz"),
            ("ext_herg_ch_preds", "ext_herg_ch_emb", "ext_herg_central_feats.npz"),
            ("ext_adme_mf_preds", "ext_adme_mf_emb", "ext_adme_molformer_feats.npz"),
            ("oa_mega_gps_preds", "oa_mega_gps_emb", "oneadmet_mega_graphgps_feats.npz"),
            ("ext_adme_gps_preds", "ext_adme_gps_emb", "ext_adme_graphgps_feats.npz"),
            ("ext_herg_gps_preds", "ext_herg_gps_emb", "ext_herg_graphgps_feats.npz"),
            ("ext_adme_u2_preds", "ext_adme_u2_emb", "ext_adme_unimol2_feats.npz"),
        ):
            pf = CACHE_DIR / fname
            if pf.exists():
                df_ = np.load(pf)
                out[key_p] = df_["preds"].astype(np.float32)
                out[key_e] = df_["emb"].astype(np.float32)

    return out
