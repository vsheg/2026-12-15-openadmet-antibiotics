"""Load canonical 2D + ETKDGv3 Parquet feature blocks aligned to pharebio_train.csv."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import FEATURES_DIR, ID_COL, LOG10_TARGETS, RAW_DATA_DIR

ALL_REG_TARGETS = [
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
    "RPTEC_Cytotoxicity",
    "hERG_Inhibition",
]
TRACK1_TARGETS = ALL_REG_TARGETS[:4]
ASSAY_BOUNDS = {
    "HLM_CLint": (float(np.log10(23.1)), float(np.log10(1108.8))),
    "MDCK-MDR1_Papp": (float(np.log10(0.001)), float(np.log10(80.0))),
    "PPB_fu": (float(np.log10(0.001)), float(np.log10(0.999))),
    "RPTEC_Cytotoxicity": (0.0, 99.0),
    "hERG_Inhibition": (-300.0, 300.0),
}
KT_300K = 0.596161  # kcal/mol at 300 K

COUNT_FP_COLS = ("ecfp4", "ecfp6", "fcfp4", "fcfp6", "atompair", "torsion", "rdk")
FP_COLS = (*COUNT_FP_COLS, "maccs")
MOLJEPA_MODALITIES = (
    "cls",
    "bioxmol",
    "boltz",
    "boltz_preds",
    "chembl_targets",
    "ecfp",
    "graph",
    "moe",
    "nabla_targets",
    "pcba_targets",
    "tdc_targets",
    "uma",
    "xtb_targets",
)
COUNT_BLOCKS = {f"fp_{c}" for c in COUNT_FP_COLS}

ALL_BLOCKS = [
    "chemeleon",
    "drugclip_etkdgv3_boltz",
    "drugclip_etkdgv3_minE",
    *(f"moljepa_{m}" for m in MOLJEPA_MODALITIES),
    "rdkit_2d",
    *(f"fp_{c}" for c in FP_COLS),
    "sand",
    "unimol2_etkdgv3_mean_boltz",
    "unimol2_etkdgv3_cls_boltz",
    "unimol2_etkdgv3_mean_minE",
    "unimol2_etkdgv3_cls_minE",
]


def load_targets() -> dict:
    """Return train IDs, uncensored eval targets, and interval-censored [L, U, W] arrays."""
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv").set_index(ID_COL).loc[tr[ID_COL]].reset_index()
    lig_ids = tr[ID_COL].astype(str).tolist()
    n, t_cnt = len(lig_ids), len(ALL_REG_TARGETS)

    y_eval = np.full((n, t_cnt), np.nan, dtype=np.float32)
    lo = np.full((n, t_cnt), -np.inf, dtype=np.float32)
    hi = np.full((n, t_cnt), np.inf, dtype=np.float32)
    w = np.zeros((n, t_cnt), dtype=np.float32)

    for j, col in enumerate(ALL_REG_TARGETS):
        ev = tr[col].to_numpy(dtype=np.float64)
        if col in LOG10_TARGETS:
            ok = np.isfinite(ev) & (ev > 0)
            y_eval[ok, j] = np.log10(ev[ok]).astype(np.float32)
        else:
            ok = np.isfinite(ev)
            y_eval[ok, j] = ev[ok].astype(np.float32)

        vals = raw[col].to_numpy(dtype=np.float64)
        mc = f"{col}_modifier"
        mods = raw[mc].fillna("").to_numpy() if mc in raw.columns else np.full(n, "=", dtype=object)
        eq_m = (mods == "=") & np.isfinite(vals)
        lt_m = (mods == "<") & np.isfinite(vals)
        gt_m = (mods == ">") & np.isfinite(vals)
        lo_b, _ = ASSAY_BOUNDS[col]

        if col in LOG10_TARGETS:
            y_eq = np.log10(np.clip(vals[eq_m], 1e-6, None))
            b_lt = np.where(vals[lt_m] > 0, np.log10(np.clip(vals[lt_m], 1e-6, None)), lo_b)
            b_gt = np.log10(np.clip(vals[gt_m], 1e-6, None))
        else:
            y_eq, b_lt, b_gt = vals[eq_m], vals[lt_m], vals[gt_m]

        lo[eq_m, j], hi[eq_m, j], w[eq_m, j] = y_eq, y_eq, 1.0
        hi[lt_m, j], w[lt_m, j] = b_lt, 0.25
        lo[gt_m, j], w[gt_m, j] = b_gt, 0.25

    return {
        "ligand_ids": lig_ids,
        "id_to_row": {lid: i for i, lid in enumerate(lig_ids)},
        "y_eval": y_eval,
        "L": lo,
        "U": hi,
        "W": w,
        "herg_tier": tr["hERG_Tier"].to_numpy(dtype=np.float64),
    }


def _fsl_to_numpy(arr) -> np.ndarray:
    comb = arr.combine_chunks() if hasattr(arr, "combine_chunks") else arr
    flat = comb.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return np.ascontiguousarray(flat.reshape(len(comb), comb.type.list_size))


def _align_rows(table_ids: list[str], mat: np.ndarray, lig_ids: list[str]) -> np.ndarray:
    pos = {lid: i for i, lid in enumerate(table_ids)}
    return np.ascontiguousarray(mat[np.array([pos[lid] for lid in lig_ids], dtype=np.int64)])


def _etkdgv3_pool_weights(
    id_to_row: dict[str, int], n_ligs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (keep_mask, lig_rows, boltz_weights, minE_pos) aligned to etkdgv3/energies.parquet."""
    t = pq.read_table(FEATURES_DIR / "etkdgv3" / "energies.parquet")
    rows = np.array([id_to_row.get(lid, -1) for lid in t["ligand_id"].to_pylist()], dtype=np.int32)
    keep = rows >= 0
    rows_k = rows[keep]
    rel_e = t["rel_energy_kcal"].to_numpy(zero_copy_only=False)[keep].astype(np.float64)

    w = np.exp(-np.clip(rel_e, 0.0, 50.0) / KT_300K)
    denom = np.bincount(rows_k, weights=w, minlength=n_ligs)
    boltz = (w / np.maximum(denom[rows_k], 1e-12)).astype(np.float32)

    # Explicit argmin(rel_energy_kcal) per ligand
    best_e = np.full(n_ligs, np.inf, dtype=np.float64)
    min_pos = np.full(n_ligs, -1, dtype=np.int64)
    for pos_i, (r, e) in enumerate(zip(rows_k, rel_e, strict=True)):
        if e < best_e[r]:
            best_e[r] = e
            min_pos[r] = pos_i
    assert (min_pos >= 0).all(), "Missing ETKDGv3 conformer for at least one ligand"
    return keep, rows_k, boltz, min_pos


def _pool_boltz(embs: np.ndarray, rows: np.ndarray, bw: np.ndarray, n_ligs: int) -> np.ndarray:
    acc = np.zeros((n_ligs, embs.shape[1]), dtype=np.float64)
    np.add.at(acc, rows, embs * bw[:, None])
    return acc.astype(np.float32)


def load_feature_blocks(
    blocks: list[str], lig_ids: list[str], id_to_row: dict[str, int]
) -> dict[str, np.ndarray]:
    """Load requested 2D + ETKDGv3 feature blocks aligned to lig_ids."""
    req = set(blocks)
    out: dict[str, np.ndarray] = {}
    n = len(lig_ids)

    if "chemeleon" in req:
        t = pq.read_table(FEATURES_DIR / "chemeleon" / "ligands.parquet")
        out["chemeleon"] = _align_rows(t["ligand_id"].to_pylist(), _fsl_to_numpy(t["emb"]), lig_ids)

    if "sand" in req:
        t = pq.read_table(FEATURES_DIR / "sand" / "ligands.parquet")
        out["sand"] = _align_rows(t["ligand_id"].to_pylist(), _fsl_to_numpy(t["emb"]), lig_ids)

    if "rdkit_2d" in req:
        df = pq.read_table(FEATURES_DIR / "rdkit" / "2d-descriptors.parquet").to_pandas()
        out["rdkit_2d"] = np.ascontiguousarray(df.set_index("ligand_id").loc[lig_ids].to_numpy(dtype=np.float32))

    need_fps = [c for c in FP_COLS if f"fp_{c}" in req]
    if need_fps:
        t = pq.read_table(FEATURES_DIR / "rdkit" / "fingerprints.parquet", columns=["ligand_id", *need_fps])
        t_ids = t["ligand_id"].to_pylist()
        for c in need_fps:
            out[f"fp_{c}"] = _align_rows(t_ids, _fsl_to_numpy(t[c]), lig_ids)

    need_mj = [m for m in MOLJEPA_MODALITIES if f"moljepa_{m}" in req]
    if need_mj:
        t = pq.read_table(FEATURES_DIR / "moljepa" / "ligands.parquet")
        t_ids = np.array(t["ligand_id"].to_pylist(), dtype=object)
        t_mods = np.array(t["modality"].to_pylist(), dtype=object)
        t_embs = _fsl_to_numpy(t["emb"])
        for m in need_mj:
            mask = t_mods == m
            out[f"moljepa_{m}"] = _align_rows(t_ids[mask].tolist(), t_embs[mask], lig_ids)

    need_dc = req & {"drugclip_etkdgv3_boltz", "drugclip_etkdgv3_minE"}
    need_u2 = req & {
        "unimol2_etkdgv3_mean_boltz",
        "unimol2_etkdgv3_cls_boltz",
        "unimol2_etkdgv3_mean_minE",
        "unimol2_etkdgv3_cls_minE",
    }
    if need_dc or need_u2:
        keep, rows_k, bw, min_pos = _etkdgv3_pool_weights(id_to_row, n)
        if need_dc:
            dc = _fsl_to_numpy(pq.read_table(FEATURES_DIR / "drugclip" / "etkdgv3.parquet")["emb"])[keep]
            if "drugclip_etkdgv3_boltz" in req:
                out["drugclip_etkdgv3_boltz"] = _pool_boltz(dc, rows_k, bw, n)
            if "drugclip_etkdgv3_minE" in req:
                out["drugclip_etkdgv3_minE"] = np.ascontiguousarray(dc[min_pos])
        if need_u2:
            cols = []
            if req & {"unimol2_etkdgv3_mean_boltz", "unimol2_etkdgv3_mean_minE"}:
                cols.append("atom_mean")
            if req & {"unimol2_etkdgv3_cls_boltz", "unimol2_etkdgv3_cls_minE"}:
                cols.append("cls")
            t = pq.read_table(FEATURES_DIR / "unimol2" / "etkdgv3.parquet", columns=cols)
            if "atom_mean" in cols:
                am = _fsl_to_numpy(t["atom_mean"])[keep]
                if "unimol2_etkdgv3_mean_boltz" in req:
                    out["unimol2_etkdgv3_mean_boltz"] = _pool_boltz(am, rows_k, bw, n)
                if "unimol2_etkdgv3_mean_minE" in req:
                    out["unimol2_etkdgv3_mean_minE"] = np.ascontiguousarray(am[min_pos])
            if "cls" in cols:
                cl = _fsl_to_numpy(t["cls"])[keep]
                if "unimol2_etkdgv3_cls_boltz" in req:
                    out["unimol2_etkdgv3_cls_boltz"] = _pool_boltz(cl, rows_k, bw, n)
                if "unimol2_etkdgv3_cls_minE" in req:
                    out["unimol2_etkdgv3_cls_minE"] = np.ascontiguousarray(cl[min_pos])

    return out
