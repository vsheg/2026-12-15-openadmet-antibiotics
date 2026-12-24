"""Extract & cache canonical docked / protein-ligand feature blocks aligned to [train_ids + test_ids].

All 9,298 challenge ligands are mapped explicitly by ligand_id (never positional slicing).
Handles all feature-store safeguards:
- float32 accumulation for unimol2/gnina.parquet (fp16 overflows on norms ~1500)
- pocket-by-pocket streaming via fast CSR matmul (W @ arr)
- shifted & clipped Boltzmann weights on minimized_affinity (clashes up to +839 kcal/mol)
- un-renormalized pose weights from gnina/scores.parquet applied to prolif/gnina.parquet (197 empty poses)
- exact (pdb_id, pocket_id) matching for primary docked pockets + all-44 holo aggregations
"""

from __future__ import annotations

import time

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

from eval_utils import CACHE_DIR, load_canonical_data
from src.config import FEATURES_DIR

PRIORITY_POCKETS = [
    "hERG_KCNH2",
    "CYP3A4",
    "HSA_ALB_Site1",
    "Pgp_ABCB1",
    "OAT1_SLC22A6",
    "CYP2D6",
    "HSA_ALB_Site2",
    "AGP_ORM",
    "BCRP_ABCG2",
    "OCT2_SLC22A2",
    "CYP2C9",
    "MATE1_SLC47A1",
    "CYP1A2",
    "CYP2C8",
    "CYP2C19",
]
POCKET_GROUPS = {
    "herg": ["hERG_KCNH2"],
    "cyp6": ["CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C8", "CYP2C19"],
    "ppb3": ["HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"],
    "efflux2": ["Pgp_ABCB1", "BCRP_ABCG2"],
    "renal3": ["OCT2_SLC22A2", "OAT1_SLC22A6", "MATE1_SLC47A1"],
}
INTERACTION_TYPES = [
    "Anionic",
    "CationPi",
    "Cationic",
    "HBAcceptor",
    "HBDonor",
    "Hydrophobic",
    "MetalAcceptor",
    "PiCation",
    "PiStacking",
    "VdWContact",
    "XBDonor",
]
KT_300K = 0.596161


def _fsl_to_f32(col) -> np.ndarray:
    comb = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    flat = comb.values.to_numpy(zero_copy_only=False)
    arr = flat.reshape(len(comb), comb.type.list_size)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_etkdgv3_unimol2_mean_boltz(id_to_all: dict[str, int], n_all: int) -> np.ndarray:
    e_tbl = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    rows = np.array([id_to_all[lid] for lid in e_tbl["ligand_id"].to_pylist()], dtype=np.int64)
    rel_e = e_tbl["rel_energy_kcal"].to_numpy(zero_copy_only=False).astype(np.float64)
    w = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    denom = np.bincount(rows, weights=w, minlength=n_all)
    bw = (w / np.maximum(denom[rows], 1e-12)).astype(np.float32)

    u2 = _fsl_to_f32(pq.read_table(FEATURES_DIR / "unimol2" / "etkdgv3.parquet", columns=["atom_mean"])["atom_mean"])
    w_mat = sp.csr_matrix((bw, (rows, np.arange(len(rows)))), shape=(n_all, len(rows)), dtype=np.float32)
    return np.asarray(w_mat @ u2, dtype=np.float32)


def build_gnina_drugclip_sand_prolif(data: dict):
    """Build and cache gnina_scores.npz, drugclip_sand_sims.npz, and prolif_ifp.npz."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_ids = data["all_ids"]
    id_to_all = data["id_to_all"]
    n_all = len(all_ids)
    n_p = len(PRIORITY_POCKETS)

    t0 = time.monotonic()
    print("Loading gnina/scores.parquet ...", flush=True)
    sc_tbl = pq.read_table(FEATURES_DIR / "gnina" / "scores.parquet")
    sc_pockets = np.array(sc_tbl["pocket_id"].to_pylist(), dtype=object)
    sc_lids = sc_tbl["ligand_id"].to_pylist()
    sc_rows = np.array([id_to_all[lid] for lid in sc_lids], dtype=np.int32)
    sc_pose = sc_tbl["pose_idx"].to_numpy(zero_copy_only=False).astype(np.int32)
    aff = sc_tbl["minimized_affinity"].to_numpy(zero_copy_only=False).astype(np.float64)
    cnn_s = sc_tbl["cnn_score"].to_numpy(zero_copy_only=False).astype(np.float64)
    cnn_a = sc_tbl["cnn_affinity"].to_numpy(zero_copy_only=False).astype(np.float64)
    cnn_vs = sc_tbl["cnn_vs"].to_numpy(zero_copy_only=False).astype(np.float64)

    # Precompute pocket slice indices (table is ordered contiguously by pocket_id)
    pocket_slices: dict[str, tuple[int, int]] = {}
    pos = 0
    for pid in PRIORITY_POCKETS:
        idx = np.flatnonzero(sc_pockets == pid)
        assert len(idx) > 0 and idx[0] == pos and idx[-1] == pos + len(idx) - 1, f"Non-contiguous {pid}"
        pocket_slices[pid] = (int(idx[0]), int(idx[-1]) + 1)
        pos += len(idx)
    assert pos == len(sc_rows)

    per_pocket_feats = []
    gnina_names = []
    pose_w_cnn = np.zeros(len(sc_rows), dtype=np.float32)

    for pid in PRIORITY_POCKETS:
        s0, s1 = pocket_slices[pid]
        r_p = sc_rows[s0:s1]
        p_idx = sc_pose[s0:s1]
        aff_p = aff[s0:s1]
        aff_clip = np.clip(aff_p, -20.0, 20.0)
        cs_p = cnn_s[s0:s1]
        ca_p = cnn_a[s0:s1]
        cvs_p = cnn_vs[s0:s1]

        cs_sum = np.bincount(r_p, weights=np.maximum(cs_p, 1e-6), minlength=n_all)
        w_cnn = np.maximum(cs_p, 1e-6) / np.maximum(cs_sum[r_p], 1e-12)
        pose_w_cnn[s0:s1] = w_cnn.astype(np.float32)

        min_aff = np.full(n_all, np.inf, dtype=np.float64)
        np.minimum.at(min_aff, r_p, aff_clip)
        e_rel = np.clip(aff_clip - min_aff[r_p], 0.0, 50.0)
        wb_raw = np.exp(-e_rel / KT_300K)
        wb_sum = np.bincount(r_p, weights=wb_raw, minlength=n_all)
        w_boltz = wb_raw / np.maximum(wb_sum[r_p], 1e-12)

        is_top1 = p_idx == 0
        top1_aff = np.zeros(n_all, dtype=np.float64)
        top1_cs = np.zeros(n_all, dtype=np.float64)
        top1_ca = np.zeros(n_all, dtype=np.float64)
        top1_cvs = np.zeros(n_all, dtype=np.float64)
        top1_aff[r_p[is_top1]] = aff_clip[is_top1]
        top1_cs[r_p[is_top1]] = cs_p[is_top1]
        top1_ca[r_p[is_top1]] = ca_p[is_top1]
        top1_cvs[r_p[is_top1]] = cvs_p[is_top1]

        max_cvs = np.full(n_all, -np.inf, dtype=np.float64)
        max_ca = np.full(n_all, -np.inf, dtype=np.float64)
        np.maximum.at(max_cvs, r_p, cvs_p)
        np.maximum.at(max_ca, r_p, ca_p)

        wmean_aff = np.bincount(r_p, weights=w_cnn * aff_clip, minlength=n_all)
        wmean_ca = np.bincount(r_p, weights=w_cnn * ca_p, minlength=n_all)
        wmean_cvs = np.bincount(r_p, weights=w_cnn * cvs_p, minlength=n_all)
        boltz_aff = np.bincount(r_p, weights=w_boltz * aff_clip, minlength=n_all)
        n_poses = np.bincount(r_p, minlength=n_all).astype(np.float64)
        clash_frac = np.bincount(r_p, weights=(aff_p > 0).astype(np.float64), minlength=n_all) / np.maximum(n_poses, 1.0)

        blk = np.column_stack([
            top1_aff, top1_cs, top1_ca, top1_cvs,
            min_aff, max_ca, max_cvs,
            wmean_aff, wmean_ca, wmean_cvs, boltz_aff,
            np.log1p(n_poses), clash_frac,
        ]).astype(np.float32)
        per_pocket_feats.append(blk)
        for nm in [
            "top1_aff", "top1_cs", "top1_ca", "top1_cvs",
            "min_aff", "max_ca", "max_cvs",
            "wmean_aff", "wmean_ca", "wmean_cvs", "boltz_aff",
            "log_nposes", "clash_frac",
        ]:
            gnina_names.append(f"gnina_{pid}_{nm}")

    stack_cvs = np.column_stack([b[:, 6] for b in per_pocket_feats])
    stack_ca = np.column_stack([b[:, 5] for b in per_pocket_feats])
    stack_aff = np.column_stack([b[:, 4] for b in per_pocket_feats])
    stack_cs = np.column_stack([b[:, 1] for b in per_pocket_feats])
    p_to_idx = {p: i for i, p in enumerate(PRIORITY_POCKETS)}
    agg_cols = [
        stack_cvs.mean(1), stack_cvs.max(1), stack_cvs.std(1),
        stack_ca.mean(1), stack_ca.max(1), stack_ca.std(1),
        stack_aff.mean(1), stack_aff.min(1), stack_aff.std(1),
        stack_cs.mean(1), stack_cs.max(1), stack_cs.std(1),
    ]
    agg_names = [
        "gnina_all_cvs_mean", "gnina_all_cvs_max", "gnina_all_cvs_std",
        "gnina_all_ca_mean", "gnina_all_ca_max", "gnina_all_ca_std",
        "gnina_all_aff_mean", "gnina_all_aff_min", "gnina_all_aff_std",
        "gnina_all_cs_mean", "gnina_all_cs_max", "gnina_all_cs_std",
    ]
    for gname, plist in POCKET_GROUPS.items():
        gi = [p_to_idx[p] for p in plist]
        agg_cols.extend([stack_cvs[:, gi].mean(1), stack_ca[:, gi].mean(1), stack_aff[:, gi].mean(1)])
        agg_names.extend([f"gnina_grp_{gname}_cvs", f"gnina_grp_{gname}_ca", f"gnina_grp_{gname}_aff"])
    gnina_mat = np.hstack([*per_pocket_feats, np.column_stack(agg_cols).astype(np.float32)])
    assert np.isfinite(gnina_mat).all()
    np.savez_compressed(CACHE_DIR / "gnina_scores.npz", X=gnina_mat, names=np.array(gnina_names + agg_names))
    print(f"Saved gnina_scores.npz {gnina_mat.shape} in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. DrugCLIP & SAND contrastive similarity profiles
    t1 = time.monotonic()
    pk_tbl = pq.read_table(FEATURES_DIR / "drugclip" / "pockets.parquet")
    pk_pdbs = pk_tbl["pdb_id"].to_pylist()
    pk_pids = pk_tbl["pocket_id"].to_pylist()
    pk_embs = _fsl_to_f32(pk_tbl["emb"])
    pk_key_to_i = {(pdb, pid): i for i, (pdb, pid) in enumerate(zip(pk_pdbs, pk_pids, strict=True))}
    pid_to_pk_is = {pid: [i for i, p in enumerate(pk_pids) if p == pid] for pid in PRIORITY_POCKETS}

    sl_tbl = pq.read_table(FEATURES_DIR / "sand" / "ligands.parquet")
    sl_pos = {lid: i for i, lid in enumerate(sl_tbl["ligand_id"].to_pylist())}
    sl_embs = _fsl_to_f32(sl_tbl["emb"])[np.array([sl_pos[lid] for lid in all_ids], dtype=np.int64)]
    sr_tbl = pq.read_table(FEATURES_DIR / "sand" / "ref-ligands.parquet")
    sr_embs = _fsl_to_f32(sr_tbl["emb"])
    sand_sim44 = (sl_embs @ sr_embs.T).astype(np.float32)
    sand_pmax = np.column_stack([sand_sim44[:, pid_to_pk_is[pid]].max(1) for pid in PRIORITY_POCKETS])
    sand_pmean = np.column_stack([sand_sim44[:, pid_to_pk_is[pid]].mean(1) for pid in PRIORITY_POCKETS])
    sand_sims = np.hstack([sand_sim44, sand_pmax, sand_pmean]).astype(np.float32)

    e_tbl = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    e_rows = np.array([id_to_all[lid] for lid in e_tbl["ligand_id"].to_pylist()], dtype=np.int64)
    rel_e = e_tbl["rel_energy_kcal"].to_numpy(zero_copy_only=False).astype(np.float64)
    ew = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    ebw = (ew / np.maximum(np.bincount(e_rows, weights=ew, minlength=n_all)[e_rows], 1e-12)).astype(np.float32)
    dc_vac = _fsl_to_f32(pq.read_table(FEATURES_DIR / "drugclip" / "etkdgv3.parquet")["emb"])
    dc_vac_sim44 = dc_vac @ pk_embs.T
    w_vac_csr = sp.csr_matrix((ebw, (e_rows, np.arange(len(e_rows)))), shape=(n_all, len(e_rows)), dtype=np.float32)
    dc_vac_boltz = np.asarray(w_vac_csr @ dc_vac_sim44, dtype=np.float32)
    dc_vac_max = np.full((n_all, 44), -np.inf, dtype=np.float32)
    np.maximum.at(dc_vac_max, e_rows, dc_vac_sim44)

    dc_pf = pq.ParquetFile(FEATURES_DIR / "drugclip" / "gnina.parquet")
    dc_dock_prim = np.zeros((n_all, n_p, 3), dtype=np.float32)
    dc_dock_all44_wmean = np.zeros((n_all, 44), dtype=np.float32)
    dc_dock_all44_max = np.full((n_all, 44), -np.inf, dtype=np.float32)
    dc_dock_delta = np.zeros((n_all, n_p), dtype=np.float32)

    for rg_i in range(dc_pf.num_row_groups):
        t_rg = dc_pf.read_row_group(rg_i)
        pid = t_rg["pocket_id"][0].as_py()
        pdb_docked = t_rg["pdb_id"][0].as_py()
        p_j = p_to_idx[pid]
        s0, s1 = pocket_slices[pid]
        assert len(t_rg) == (s1 - s0), f"DrugCLIP row count mismatch for {pid}"
        assert t_rg["ligand_id"][0].as_py() == sc_lids[s0] and t_rg["ligand_id"][-1].as_py() == sc_lids[s1 - 1]
        r_p = sc_rows[s0:s1]
        p_idx = sc_pose[s0:s1]
        w_p = pose_w_cnn[s0:s1]
        emb_p = _fsl_to_f32(t_rg["emb"])

        prim_i = pk_key_to_i[(pdb_docked, pid)]
        s_prim = emb_p @ pk_embs[prim_i]
        top1_m = p_idx == 0
        dc_dock_prim[r_p[top1_m], p_j, 0] = s_prim[top1_m]
        dc_dock_prim[:, p_j, 1] = np.bincount(r_p, weights=w_p * s_prim, minlength=n_all).astype(np.float32)
        mx = np.full(n_all, -np.inf, dtype=np.float32)
        np.maximum.at(mx, r_p, s_prim)
        dc_dock_prim[:, p_j, 2] = mx
        dc_dock_delta[:, p_j] = dc_dock_prim[:, p_j, 1] - dc_vac_boltz[:, prim_i]

        for pk_i in pid_to_pk_is[pid]:
            s_k = emb_p @ pk_embs[pk_i]
            dc_dock_all44_wmean[:, pk_i] = np.bincount(r_p, weights=w_p * s_k, minlength=n_all).astype(np.float32)
            mx_k = np.full(n_all, -np.inf, dtype=np.float32)
            np.maximum.at(mx_k, r_p, s_k)
            dc_dock_all44_max[:, pk_i] = mx_k

    dclip_sims = np.hstack([
        dc_dock_prim.reshape(n_all, -1),
        dc_dock_all44_wmean,
        dc_dock_all44_max,
        dc_dock_delta,
        dc_vac_boltz,
        dc_vac_max,
    ]).astype(np.float32)
    assert np.isfinite(dclip_sims).all() and np.isfinite(sand_sims).all()
    np.savez_compressed(
        CACHE_DIR / "drugclip_sand_sims.npz",
        dclip_sims=dclip_sims,
        dclip_dock_only=np.hstack([dc_dock_prim.reshape(n_all, -1), dc_dock_all44_wmean, dc_dock_all44_max, dc_dock_delta]).astype(np.float32),
        sand_sims=sand_sims,
    )
    print(f"Saved drugclip_sand_sims.npz dclip={dclip_sims.shape}, sand={sand_sims.shape} in {time.monotonic()-t1:.1f}s", flush=True)

    # 3. ProLIF 3D residue-level interaction fingerprints (NO renormalizing over missing poses!)
    t2 = time.monotonic()
    print("Building ProLIF pocket interaction summaries & sparse residue IFP ...", flush=True)
    itype_to_i = {it: i for i, it in enumerate(INTERACTION_TYPES)}
    prolif_summary_w = np.zeros((n_all, n_p, len(INTERACTION_TYPES)), dtype=np.float32)
    prolif_summary_top1 = np.zeros((n_all, n_p, len(INTERACTION_TYPES)), dtype=np.float32)

    sparse_blocks = []
    sparse_col_names: list[str] = []

    for p_j, pid in enumerate(PRIORITY_POCKETS):
        s0, s1 = pocket_slices[pid]
        r_p = sc_rows[s0:s1]
        p_idx = sc_pose[s0:s1]
        w_p = pose_w_cnn[s0:s1]

        max_pose = int(p_idx.max()) + 1
        w_lut = np.zeros((n_all, max_pose), dtype=np.float32)
        w_lut[r_p, p_idx] = w_p

        pt = pq.read_table(
            FEATURES_DIR / "prolif" / "gnina.parquet",
            columns=["ligand_id", "pose_idx", "residue", "interaction", "count"],
            filters=[("pocket_id", "=", pid)],
        )
        pl_rows = np.array([id_to_all[lid] for lid in pt["ligand_id"].to_pylist()], dtype=np.int32)
        pl_pose = pt["pose_idx"].to_numpy(zero_copy_only=False).astype(np.int32)
        pl_cnt = pt["count"].to_numpy(zero_copy_only=False).astype(np.float32)
        pl_it = np.array([itype_to_i[x] for x in pt["interaction"].to_pylist()], dtype=np.int32)
        pl_w = w_lut[pl_rows, pl_pose]
        pl_wcnt = pl_w * pl_cnt

        flat_idx = pl_rows * len(INTERACTION_TYPES) + pl_it
        prolif_summary_w[:, p_j, :] = np.bincount(
            flat_idx, weights=pl_wcnt, minlength=n_all * len(INTERACTION_TYPES)
        ).reshape(n_all, len(INTERACTION_TYPES)).astype(np.float32)
        t1_m = pl_pose == 0
        prolif_summary_top1[:, p_j, :] = np.bincount(
            flat_idx[t1_m], weights=pl_cnt[t1_m], minlength=n_all * len(INTERACTION_TYPES)
        ).reshape(n_all, len(INTERACTION_TYPES)).astype(np.float32)

        res_list = pt["residue"].to_pylist()
        it_list = pt["interaction"].to_pylist()
        pair_strs = [f"{r}:{i}" for r, i in zip(res_list, it_list, strict=True)]
        uniq_pairs, col_ids = np.unique(pair_strs, return_inverse=True)
        csr_p = sp.csr_matrix(
            (pl_wcnt, (pl_rows, col_ids)),
            shape=(n_all, len(uniq_pairs)),
            dtype=np.float32,
        )
        csr_p.sum_duplicates()
        sparse_blocks.append(csr_p)
        sparse_col_names.extend([f"{pid}|{u}" for u in uniq_pairs])

    prolif_csr = sp.hstack(sparse_blocks, format="csr", dtype=np.float32)
    prolif_sum = np.hstack([
        np.log1p(prolif_summary_w.reshape(n_all, -1)),
        np.log1p(prolif_summary_top1.reshape(n_all, -1)),
    ]).astype(np.float32)
    assert np.isfinite(prolif_sum).all()
    sp.save_npz(CACHE_DIR / "prolif_res_csr.npz", prolif_csr)
    np.savez_compressed(
        CACHE_DIR / "prolif_summary.npz",
        X=prolif_sum,
        col_names=np.array(sparse_col_names),
    )
    print(
        f"Saved prolif_summary.npz {prolif_sum.shape} & prolif_res_csr.npz {prolif_csr.shape} "
        f"(nnz={prolif_csr.nnz:,}) in {time.monotonic()-t2:.1f}s",
        flush=True,
    )
    return pocket_slices, sc_rows, sc_pose, sc_lids, pose_w_cnn


def build_unimol2_gnina(data: dict, pocket_slices, sc_rows, sc_pose, sc_lids, pose_w_cnn) -> None:
    """Stream unimol2/gnina.parquet (21.5 GB) pocket-by-pocket via CSR matmul in float32."""
    out_path = CACHE_DIR / "unimol2_gnina.npz"
    if out_path.exists():
        print(f"{out_path} already exists, skipping.", flush=True)
        return

    t0 = time.monotonic()
    id_to_all = data["id_to_all"]
    n_all = len(data["all_ids"])
    dim = 1536
    u_vac = _load_etkdgv3_unimol2_mean_boltz(id_to_all, n_all)
    u_vac_norm = np.maximum(np.linalg.norm(u_vac, axis=1), 1e-6)

    pf = pq.ParquetFile(FEATURES_DIR / "unimol2" / "gnina.parquet")
    rg_by_pocket: dict[str, list[int]] = {p: [] for p in PRIORITY_POCKETS}
    for rg_i in range(pf.num_row_groups):
        t_head = pf.read_row_group(rg_i, columns=["pocket_id"])
        pid = t_head["pocket_id"][0].as_py()
        rg_by_pocket[pid].append(rg_i)

    u_all15_cnn = np.zeros((n_all, dim), dtype=np.float64)
    u_all15_top1 = np.zeros((n_all, dim), dtype=np.float64)
    group_acc = {g: np.zeros((n_all, dim), dtype=np.float64) for g in POCKET_GROUPS}
    shifts = np.zeros((n_all, len(PRIORITY_POCKETS) * 3), dtype=np.float32)

    for p_j, pid in enumerate(PRIORITY_POCKETS):
        tp = time.monotonic()
        s0, s1 = pocket_slices[pid]
        r_p = sc_rows[s0:s1]
        p_idx = sc_pose[s0:s1]
        w_p = pose_w_cnn[s0:s1]

        acc_cnn = np.zeros((n_all, dim), dtype=np.float64)
        acc_top1 = np.zeros((n_all, dim), dtype=np.float32)

        offset = 0
        for rg_i in rg_by_pocket[pid]:
            tbl = pf.read_row_group(rg_i, columns=["ligand_id", "atom_mean"])
            m = len(tbl)
            assert tbl["ligand_id"][0].as_py() == sc_lids[s0 + offset], f"Alignment mismatch {pid} rg {rg_i}"
            arr = _fsl_to_f32(tbl["atom_mean"])  # float32! never accumulate in float16
            r_rg = r_p[offset : offset + m]
            w_rg = w_p[offset : offset + m]
            p_rg = p_idx[offset : offset + m]

            # Fast CSR sparse matmul accumulation (C speed, exact float32/64)
            w_mat = sp.csr_matrix((w_rg, (r_rg, np.arange(m))), shape=(n_all, m), dtype=np.float32)
            acc_cnn += np.asarray(w_mat @ arr, dtype=np.float64)

            t1_m = p_rg == 0
            if t1_m.any():
                acc_top1[r_rg[t1_m]] = arr[t1_m]
            offset += m
            del tbl, arr

        assert offset == (s1 - s0), f"Row count mismatch for {pid}: {offset} vs {s1 - s0}"
        u_p = acc_cnn.astype(np.float32)
        u_t1 = acc_top1
        assert np.isfinite(u_p).all() and np.isfinite(u_t1).all()

        u_all15_cnn += u_p / len(PRIORITY_POCKETS)
        u_all15_top1 += u_t1 / len(PRIORITY_POCKETS)
        for gname, plist in POCKET_GROUPS.items():
            if pid in plist:
                group_acc[gname] += u_p / len(plist)

        u_p_norm = np.maximum(np.linalg.norm(u_p, axis=1), 1e-6)
        shifts[:, 3 * p_j] = np.linalg.norm(u_p - u_vac, axis=1) / u_vac_norm
        shifts[:, 3 * p_j + 1] = np.sum(u_p * u_vac, axis=1) / (u_p_norm * u_vac_norm)
        shifts[:, 3 * p_j + 2] = np.linalg.norm(u_t1 - u_p, axis=1) / u_p_norm
        print(f"  [{p_j+1:2d}/15] {pid:15s} ({s1-s0:7,d} poses) done in {time.monotonic()-tp:.1f}s", flush=True)

    np.savez_compressed(
        out_path,
        u2_dock_all15_cnn=u_all15_cnn.astype(np.float16),
        u2_dock_all15_top1=u_all15_top1.astype(np.float16),
        u2_dock_herg=group_acc["herg"].astype(np.float16),
        u2_dock_cyp6=group_acc["cyp6"].astype(np.float16),
        u2_dock_ppb3=group_acc["ppb3"].astype(np.float16),
        u2_dock_efflux2=group_acc["efflux2"].astype(np.float16),
        u2_dock_renal3=group_acc["renal3"].astype(np.float16),
        u2_dock_shifts=shifts.astype(np.float32),
    )
    print(f"Saved {out_path} in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    data = load_canonical_data()
    pocket_slices, sc_rows, sc_pose, sc_lids, pose_w_cnn = build_gnina_drugclip_sand_prolif(data)
    build_unimol2_gnina(data, pocket_slices, sc_rows, sc_pose, sc_lids, pose_w_cnn)


if __name__ == "__main__":
    main()
