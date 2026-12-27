"""Shared read-only 3D complete feature loader (15 Boltz-2 + 5 Chai-1 + 15 AEV-PLIG) & Option A baseline loader.

Strictly preserves read-only integrity of:
  - `research/2026-12-22-autoresearch/` (restored Checkpoint #3)
  - `research/2026-12-25-coadd-chembl37/` (current Option A baseline)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache"
PREDS_DIR = EXP_DIR / "preds"
SUB_DIR = EXP_DIR / "submission"

AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
BASE_CACHE_DIR = AUTORESEARCH_DIR / "cache"
HOLD_CACHE_DIR = BASE_CACHE_DIR / "post_ckpt3_hold"
CKPT3_PREDS_DIR = AUTORESEARCH_DIR / "preds"

CB37_DIR = EXP_DIR.parent / "2026-12-25-coadd-chembl37"
CB37_CACHE_DIR = CB37_DIR / "cache"
CB37_PREDS_DIR = CB37_DIR / "preds"

if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from feature_store import load_all_feature_blocks  # noqa: E402
from train_tabm_v2_and_pocket import _load_u2_vac_cls  # noqa: E402

OPTION_A_MARAE = 0.7162
OPTION_A_LL = 0.6035
OPTION_A_MCC = 0.5186
PER_LEG_MIN_GAIN = 0.010

OPTION_A_CB37_MAP = {
    "causilo_mega_v3": "causilo_mega_v3_cb37",
    "graphgps_cofold_ft": "graphgps_cofold_ft_cb37",
    "kumo_mega_v3": "kumo_mega_v3_cb37",
    "l2_causilo_adme_v2": "l2_causilo_adme_v2_cb37",
    "l2_kumo_adme_v2": "l2_kumo_adme_v2_cb37",
}

B2_TARGET_PK = {
    "HLM_CLint": ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8"),
    "MDCK-MDR1_Papp": ("Pgp_ABCB1", "BCRP_ABCG2"),
    "PPB_fu": ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"),
    "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6"),
    "hERG_Inhibition": ("hERG_KCNH2",),
}

C1_TARGET_PK = {
    "HLM_CLint": ("CYP3A4",),
    "MDCK-MDR1_Papp": ("Pgp_ABCB1", "MATE1_SLC47A1"),
    "PPB_fu": ("HSA_ALB_Site1",),
    "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "Pgp_ABCB1"),
    "hERG_Inhibition": ("hERG_KCNH2",),
}

AEV_TARGET_PK = B2_TARGET_PK


def load_pred_entry(path: Path) -> dict:
    d = np.load(path)
    return {
        "oof": d["oof_novel"].astype(np.float64),
        "test": d["test_pred"].astype(np.float64),
        "probs": d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None,
        "probs_te": d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None,
    }


def load_option_a_baseline_pool() -> dict[str, dict]:
    """Load the exact 16-leg frozen Option A baseline (`290833f`: 5 CB37 legs + 11 Ckpt #3 legs)."""
    pool: dict[str, dict] = {}
    for p in sorted(CKPT3_PREDS_DIR.glob("*.npz")):
        if p.name.startswith("ablate_"):
            continue
        nm = p.stem
        if nm in OPTION_A_CB37_MAP:
            cb_path = CB37_PREDS_DIR / f"{OPTION_A_CB37_MAP[nm]}.npz"
            assert cb_path.exists(), f"Missing Option A CB37 leg: {cb_path}"
            pool[nm] = load_pred_entry(cb_path)
        else:
            pool[nm] = load_pred_entry(p)
    assert len(pool) == 16, f"Expected 16 Option A baseline legs, got {len(pool)}"
    return pool


def select_fold_topk_transfer(P_all: np.ndarray, y_tr: np.ndarray, tr_idx: np.ndarray, k_top: int = 160) -> np.ndarray:
    """Strictly fold-pure inside-`tr_idx` Spearman rank top-K transfer feature selector (ZERO val peeking)."""
    m = np.isfinite(y_tr)
    X_sub = P_all[tr_idx[m]]
    yt = y_tr[m]
    ry = rankdata(yt).astype(np.float64)
    ry -= ry.mean()
    ry /= max(np.linalg.norm(ry), 1e-12)
    scores = np.zeros(X_sub.shape[1], dtype=np.float64)
    for c in range(X_sub.shape[1]):
        col = X_sub[:, c]
        fin = np.isfinite(col)
        if fin.sum() < 50 or np.nanstd(col) < 1e-7:
            continue
        rx = rankdata(np.where(fin, col, np.nanmedian(col))).astype(np.float64)
        rx -= rx.mean()
        nrx = np.linalg.norm(rx)
        if nrx > 1e-12:
            scores[c] = abs(float(np.dot(rx / nrx, ry)))
    return np.sort(np.argsort(-scores)[: min(k_top, X_sub.shape[1])])


def load_complete_3d_and_selective_features(data: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load canonical features + all 15 Boltz-2 + 5 Chai-1 + 15 AEV-PLIG + 3D physics + selective nov35 blocks."""
    n_all = len(data["all_ids"])
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(BASE_CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    # 1. Complete 3D conformer + 3D docking ADME domain physics descriptors
    dom_parts = [feats["adme_domain"]]
    for key, fn in (
        ("adme_domain_v2", "adme_domain_v2_feats.npz"),
        ("adme_domain_3d_conf", "adme_domain_3d_conf_feats.npz"),
        ("adme_domain_3d_dock", "adme_domain_3d_dock_feats.npz"),
    ):
        p = BASE_CACHE_DIR / fn
        if p.exists():
            arr = np.load(p)["X"].astype(np.float32)
            feats[key] = arr
            dom_parts.append(arr)
    feats["adme_domain_full3d"] = np.hstack(dom_parts).astype(np.float32)

    # 2. Add remaining 3 Boltz-2 pockets from post_ckpt3_hold/ -> 15/15 Boltz-2 pockets!
    b2_all_files = sorted(BASE_CACHE_DIR.glob("boltz2_affinity_gnina_*.npz")) + sorted(
        HOLD_CACHE_DIR.glob("boltz2_affinity_gnina_*.npz")
    )
    b2_scores_list, b2_aff_vals, b2_aff_probs = [], [], []
    for bf in sorted(b2_all_files, key=lambda x: x.name):
        pk = bf.stem.replace("boltz2_affinity_gnina_", "")
        d_b2 = np.load(bf)
        if "done" in d_b2 and int(d_b2["done"].sum()) < n_all:
            continue
        sc = np.where(np.isfinite(d_b2["scores"]), d_b2["scores"], np.nan).astype(np.float32)
        em = np.where(np.isfinite(d_b2["emb"]), d_b2["emb"], 0.0).astype(np.float32)
        feats[f"boltz2_scores_{pk}"] = sc
        feats[f"boltz2_emb_{pk}"] = em
        b2_scores_list.append(sc)
        b2_aff_vals.append(sc[:, 0:1])
        b2_aff_probs.append(sc[:, 1:2])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        parts = list(b2_scores_list)
        av = np.hstack(b2_aff_vals)
        ap = np.hstack(b2_aff_probs)
        parts.append(av - np.nanmean(av, axis=1, keepdims=True))
        parts.append(ap - np.nanmean(ap, axis=1, keepdims=True))
        cyp_pks = [pk for pk in B2_TARGET_PK["HLM_CLint"] if f"boltz2_scores_{pk}" in feats]
        if len(cyp_pks) >= 2:
            cyp_v = np.hstack([feats[f"boltz2_scores_{pk}"][:, 0:1] for pk in cyp_pks])
            cyp_p = np.hstack([feats[f"boltz2_scores_{pk}"][:, 1:2] for pk in cyp_pks])
            parts.extend([np.nanmin(cyp_v, axis=1, keepdims=True), np.nanmean(cyp_v, axis=1, keepdims=True), np.nanmax(cyp_p, axis=1, keepdims=True)])
        up_pks = [pk for pk in ("OCT2_SLC22A2", "OAT1_SLC22A6") if f"boltz2_scores_{pk}" in feats]
        ef_pks = [pk for pk in ("MATE1_SLC47A1", "Pgp_ABCB1", "BCRP_ABCG2") if f"boltz2_scores_{pk}" in feats]
        if up_pks and ef_pks:
            up_v = np.nanmin(np.hstack([feats[f"boltz2_scores_{pk}"][:, 0:1] for pk in up_pks]), axis=1, keepdims=True)
            ef_v = np.nanmin(np.hstack([feats[f"boltz2_scores_{pk}"][:, 0:1] for pk in ef_pks]), axis=1, keepdims=True)
            up_p = np.nanmax(np.hstack([feats[f"boltz2_scores_{pk}"][:, 1:2] for pk in up_pks]), axis=1, keepdims=True)
            ef_p = np.nanmax(np.hstack([feats[f"boltz2_scores_{pk}"][:, 1:2] for pk in ef_pks]), axis=1, keepdims=True)
            parts.extend([ef_v - up_v, up_p - ef_p])
        ppb_pks = [pk for pk in ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM") if f"boltz2_scores_{pk}" in feats]
        if len(ppb_pks) >= 2:
            pv = np.hstack([feats[f"boltz2_scores_{pk}"][:, 0:1] for pk in ppb_pks])
            parts.append(np.nanmin(pv, axis=1, keepdims=True))
            if "boltz2_scores_HSA_ALB_Site1" in feats and "boltz2_scores_AGP_ORM" in feats:
                parts.append(feats["boltz2_scores_HSA_ALB_Site1"][:, 0:1] - feats["boltz2_scores_AGP_ORM"][:, 0:1])
        feats["boltz2_scores_all15"] = np.hstack(parts).astype(np.float32)

    # 3. Load all 5/5 Chai-1 pockets from post_ckpt3_hold/
    c1_files = sorted(HOLD_CACHE_DIR.glob("chai1_gnina_conf_*.npz"))
    c1_scores_list, c1_iptms = [], []
    for cf in c1_files:
        pk = cf.stem.replace("chai1_gnina_conf_", "")
        d_c1 = np.load(cf)
        if "done" in d_c1 and int(d_c1["done"].sum()) < n_all:
            continue
        sc = np.where(np.isfinite(d_c1["scores"]), d_c1["scores"], np.nan).astype(np.float32)
        em = np.where(np.isfinite(d_c1["emb"]), d_c1["emb"], 0.0).astype(np.float32)
        feats[f"chai1_scores_{pk}"] = sc
        feats[f"chai1_emb_{pk}"] = em
        c1_scores_list.append(sc)
        c1_iptms.append(sc[:, 0:1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c1_parts = list(c1_scores_list)
        if len(c1_iptms) >= 2:
            iv = np.hstack(c1_iptms)
            c1_parts.append(iv - np.nanmean(iv, axis=1, keepdims=True))
        feats["chai1_scores_all5"] = np.hstack(c1_parts).astype(np.float32)

    # 4. Load all 15/15 AEV-PLIG 3D GATv2 binding affinities & pocket embeddings
    aev_files = sorted(BASE_CACHE_DIR.glob("aev_plig_*.npz"))
    aev_scores_list, aev_pks = [], []
    for af in aev_files:
        pk = af.stem.replace("aev_plig_", "")
        d_a = np.load(af)
        if "done" in d_a and int(d_a["done"].sum()) < int(0.95 * n_all):
            continue
        sc = np.where(np.isfinite(d_a["scores"]), d_a["scores"], np.nan).astype(np.float32)
        em = np.where(np.isfinite(d_a["emb"]), d_a["emb"], 0.0).astype(np.float32)
        feats[f"aev_plig_scores_{pk}"] = sc
        feats[f"aev_plig_emb_{pk}"] = em
        aev_scores_list.append(sc)
        aev_pks.append(sc[:, 0:1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        aev_parts = list(aev_scores_list)
        if len(aev_pks) >= 2:
            pv = np.hstack(aev_pks)
            aev_parts.append(pv - np.nanmean(pv, axis=1, keepdims=True))
        cyp_a = [pk for pk in AEV_TARGET_PK["HLM_CLint"] if f"aev_plig_scores_{pk}" in feats]
        if len(cyp_a) >= 2:
            cv = np.hstack([feats[f"aev_plig_scores_{pk}"][:, 0:1] for pk in cyp_a])
            aev_parts.extend([np.nanmax(cv, axis=1, keepdims=True), np.nanmean(cv, axis=1, keepdims=True)])
        feats["aev_plig_scores_all15"] = np.hstack(aev_parts).astype(np.float32)

    # 5. Load Mega-OneADMET & cached 3D Uni-Mol2 ADME features + new selective nov35 features
    dm = np.load(BASE_CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    d_mmf = np.load(BASE_CACHE_DIR / "oneadmet_mega_molformer_feats.npz")
    feats["oa_mega_mf_preds"] = d_mmf["preds"].astype(np.float32)
    feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)

    p_u2_cf85 = BASE_CACHE_DIR / "ext_adme_unimol2_cf85_feats.npz"
    if p_u2_cf85.exists():
        du2 = np.load(p_u2_cf85)
        feats["ext_u2_cf85_preds"] = du2["preds"].astype(np.float32)
        feats["ext_u2_cf85_emb"] = du2["emb"].astype(np.float32)

    for kp, ke, fn in (
        ("sel_ch_preds", "sel_ch_emb", "sel_cb37_chemeleon_nov35_feats.npz"),
        ("sel_mf_preds", "sel_mf_emb", "sel_cb37_molformer_nov35_feats.npz"),
        ("sel_u2_preds", "sel_u2_emb", "sel_cb37_unimol2_nov35_feats.npz"),
    ):
        pf = CACHE_DIR / fn
        assert pf.exists(), f"Missing selective pretrain feature file: {pf}"
        d_s = np.load(pf)
        feats[kp] = d_s["preds"].astype(np.float32)
        feats[ke] = d_s["emb"].astype(np.float32)

    # Assemble clean transfer pool (selective nov35 + Wave-2 nov35 + 3D Uni-Mol2; zero noisy multi-lab cb37_cf85!)
    transfer_blocks = [
        feats["sel_ch_preds"],
        feats["sel_mf_preds"],
        feats["sel_u2_preds"],
        feats["oa_chemeleon_preds"],
        feats["oa_fp_mlp_preds"],
        feats["oa_molformer_preds"],
        feats["oa_mega_preds"],
        feats["oa_mega_mf_preds"],
    ]
    for opt_k in (
        "ext_adme_ch_preds",
        "ext_herg_ch_preds",
        "ext_adme_mf_preds",
        "oa_mega_gps_preds",
        "ext_adme_gps_preds",
        "ext_herg_gps_preds",
        "ext_u2_cf85_preds",
    ):
        if opt_k in feats:
            transfer_blocks.append(feats[opt_k])
    feats["transfer_pool_clean"] = np.hstack(transfer_blocks).astype(np.float32)

    n_b2 = sum(1 for k in feats if k.startswith("boltz2_emb_"))
    n_c1 = sum(1 for k in feats if k.startswith("chai1_emb_"))
    n_aev = sum(1 for k in feats if k.startswith("aev_plig_emb_"))
    assert n_b2 == 15 and n_c1 == 5 and n_aev == 15, f"Expected 15 B2 / 5 C1 / 15 AEV, got {n_b2} / {n_c1} / {n_aev}"
    print(
        f"[Features] Loaded {n_b2} Boltz-2 ({feats['boltz2_scores_all15'].shape[1]} sc) + "
        f"{n_c1} Chai-1 ({feats['chai1_scores_all5'].shape[1]} sc) + "
        f"{n_aev} AEV-PLIG ({feats['aev_plig_scores_all15'].shape[1]} sc) + "
        f"3D-phys ({feats['adme_domain_full3d'].shape[1]}) + "
        f"clean transfer pool ({feats['transfer_pool_clean'].shape[1]})",
        flush=True,
    )
    return feats, c6a_fold
