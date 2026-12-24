"""Modality-Separated TabM Specialists (guided by LOO ablation showing modality separation yields #1 ensemble gain!).

All strictly 7-fold pure-novel Butina, ZERO outer validation peeking, log1p(RPTEC), 8-inner-fold cluster bagging:
1. tabm_2d_jepa_oa_only : Pure 2D + Mol-JEPA (all 8) + CheMeleon + Mega-OneADMET + C6a (ZERO 3D/docking features!)
2. tabm_3d_dock_only    : Pure 3D Uni-Mol2 (vac + dock all15) + GNINA + DrugCLIP + SAND + ProLIF + C6a (ZERO 2D/OA!)
3. tabm_oa_transfer     : Pure OneADMET Transfer Specialist (300 Mega + 162 OA preds + OA CheMeleon/FP-MLP/MoLFormer emb + C6a)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from eval_utils import (
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_tabm_v2_and_pocket import _load_u2_vac_cls, _qt_fit, _svd_rob, _train_tabm_multitask


def _build_view(view: str, feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    tr_p, va_p, te_p = [], [], []
    if view == "2d_jepa_oa":
        svds = [
            ("chemeleon", 256), ("oa_chemeleon_emb", 256), ("oa_mega_emb", 256),
            ("oa_fp_mlp_emb", 192), ("oa_molformer_emb", 128), ("moljepa_top4", 256), ("moljepa_next4", 128),
        ]
        qts = [feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k]
    elif view == "3d_dock":
        svds = [
            ("u2_vac_mean_boltz", 256), ("u2_vac_cls_boltz", 160), ("u2_dock_all15_cnn", 256),
            ("u2_dock_herg", 128), ("u2_dock_cyp6", 128), ("u2_dock_efflux2", 128),
            ("u2_dock_ppb3", 128), ("u2_dock_renal3", 128), ("prolif_res_csr", 192),
        ]
        qts = [feats["dock_phys_all"], c6a_k]
    elif view == "oa_transfer":
        svds = [("oa_chemeleon_emb", 256), ("oa_mega_emb", 320), ("oa_fp_mlp_emb", 256), ("oa_molformer_emb", 192)]
        qts = [feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k]
    else:
        raise ValueError(view)

    for bname, nc in svds:
        if bname not in feats:
            continue
        a, b, c = _svd_rob(feats[bname], tr_idx, va_idx, te_idx, nc, seed=seed)
        tr_p.append(a); va_p.append(b); te_p.append(c)
    for mat in qts:
        a, b, c = _qt_fit(mat[tr_idx], mat[va_idx], mat[te_idx], seed=seed)
        tr_p.append(a); va_p.append(b); te_p.append(c)
    return np.hstack(tr_p), np.hstack(va_p), np.hstack(te_p)


def main() -> None:
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    rows = []
    for mname, view, seed in (
        ("tabm_2d_jepa_oa_only", "2d_jepa_oa", 301),
        ("tabm_3d_dock_only", "3d_dock", 401),
        ("tabm_oa_transfer", "oa_transfer", 501),
    ):
        t0 = time.monotonic()
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte = _build_view(view, feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=seed + k)
            pv, pt = _train_tabm_multitask(xtr, xva, xte, tr_idx, data, cluster_ids, log_rptec=True, n_inner=8, epochs=60, seed=seed + k)
            oof[va_idx] = pv
            te_p += pt / n_folds
        m = evaluate_novel_oof(oof[nov_idx], data)
        dt = time.monotonic() - t0
        print(format_metrics_line(mname, m, sec=dt), flush=True)
        save_model_preds(mname, oof[nov_idx], te_p.astype(np.float32))
        rows.append({"model": mname, **m, "sec": round(dt, 1)})

    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_modality_tabm.csv", index=False)


if __name__ == "__main__":
    main()
