"""Build Strictly Fold-Pure 7-Fold LOCO Multi-Similarity Local-SAR Features (`cache/local_sar_7f.npz`).

Unified 7-fold Full-6,509 UPGMA d=0.68 (`C2_UPGMA_d68_Full7F`) version of `build_local_sar_upgma5f.py`:
- Masks each training molecule's ENTIRE UPGMA d=0.68 cluster before neighbor lookup (LOCO), guaranteeing
  identical cross-cluster neighbor similarity regimes across train, val, and test_2789 (ZERO memorization).
- Output: `cache/local_sar_7f.npz`, `local_sar_fold` shape `(7, 9298, 50)` float32 aligned to `all_ids`.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from build_local_sar_upgma5f import _cosine_mat, _tanimoto_mat, _topk_class_probs, _topk_weighted_stats
from eval_utils import CACHE_DIR
from feature_store import load_all_feature_blocks
from wave_f_utils import evaluate_upgma7f_quad, format_quad_line, load_upgma7f_data

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    n_tr = len(data["train_ids"])
    n_all = len(data["all_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    y_eval = data["y_eval"]
    herg_tier = data["herg_tier"]

    print(f"[7F LOCO Local-SAR] Computing 2D ECFP4 & AtomPair similarity ({n_all} x {n_tr})...", flush=True)
    S_ecfp_all = _tanimoto_mat(feats["fp_ecfp4"], feats["fp_ecfp4"][:n_tr])
    S_ap_all = _tanimoto_mat(feats["fp_atompair"], feats["fp_atompair"][:n_tr])
    chemeleon = feats["chemeleon"].astype(np.float32)
    b2_sc = feats.get("boltz2_scores_all")

    out = np.zeros((n_folds, n_all, 50), dtype=np.float32)
    oof_sar_diag = np.full((n_tr, 5), np.nan, dtype=np.float32)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        tr_cl = cluster_ids[tr_idx]

        ch_mu = chemeleon[tr_idx].mean(axis=0, keepdims=True)
        ch_sd = np.maximum(chemeleon[tr_idx].std(axis=0, keepdims=True), 1e-4)
        Z_ch = (chemeleon - ch_mu) / ch_sd
        Z_ch /= np.maximum(np.linalg.norm(Z_ch, axis=1, keepdims=True), 1e-8)
        if b2_sc is not None:
            med_b = np.nanmedian(b2_sc[tr_idx].astype(np.float64), axis=0)
            med_b = np.where(np.isfinite(med_b), med_b, 0.0)
            b_imp = np.where(np.isfinite(b2_sc), b2_sc, med_b[None, :]).astype(np.float32)
            b_mu = b_imp[tr_idx].mean(axis=0, keepdims=True)
            b_sd = np.maximum(b_imp[tr_idx].std(axis=0, keepdims=True), 1e-4)
            Z_b = np.clip((b_imp - b_mu) / b_sd, -5.0, 5.0)
            Z_b /= np.maximum(np.linalg.norm(Z_b, axis=1, keepdims=True), 1e-8)
            Z_bio = np.hstack([Z_ch * 0.80, Z_b * 0.60]).astype(np.float32)
        else:
            Z_bio = Z_ch.astype(np.float32)

        S_ec = S_ecfp_all[:, tr_idx].copy()
        S_ap = S_ap_all[:, tr_idx].copy()
        S_bi = _cosine_mat(Z_bio, Z_bio[tr_idx])

        same_cl = cluster_ids[tr_idx][:, None] == tr_cl[None, :]
        S_ec[tr_idx] = np.where(same_cl, -1.0, S_ec[tr_idx])
        S_ap[tr_idx] = np.where(same_cl, -1.0, S_ap[tr_idx])
        S_bi[tr_idx] = np.where(same_cl, -1.0, S_bi[tr_idx])

        cols = []
        top5_ec = np.partition(-S_ec, kth=4, axis=1)[:, :5]
        cols.extend([
            S_ec.max(axis=1).astype(np.float32),
            (-top5_ec).mean(axis=1).astype(np.float32),
            S_ap.max(axis=1).astype(np.float32),
            S_bi.max(axis=1).astype(np.float32),
        ])

        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx[mj], j].astype(np.float32)
            yj_use = np.log1p(np.clip(yj, 0.0, 99.0)) if j == 3 else yj
            ms_e, m5_e, t1_e, wm5_e, wm15_e, ws10_e = _topk_weighted_stats(S_ec[:, mj], yj_use, k_max=15, power=5.0)
            _, _, _, _, wm15_a, _ = _topk_weighted_stats(S_ap[:, mj], yj_use, k_max=15, power=5.0)
            _, _, _, _, wm15_b, _ = _topk_weighted_stats(S_bi[:, mj], yj_use, k_max=15, power=6.0)
            cols.extend([ms_e, m5_e, t1_e, wm5_e, wm15_e, ws10_e, wm15_a, wm15_b])

            blend_va = 0.40 * wm15_e[va_idx] + 0.25 * wm15_a[va_idx] + 0.35 * wm15_b[va_idx]
            oof_sar_diag[va_idx, j] = np.clip(np.expm1(blend_va), 0.0, 99.0) if j == 3 else blend_va

        mh = np.isfinite(herg_tier[tr_idx])
        ch = herg_tier[tr_idx[mh]].astype(np.int64)
        p_ec = _topk_class_probs(S_ec[:, mh], ch, k_use=15, power=5.0)
        p_bi = _topk_class_probs(S_bi[:, mh], ch, k_use=15, power=6.0)
        for c_i in range(3):
            cols.append(p_ec[:, c_i])
        for c_i in range(3):
            cols.append(p_bi[:, c_i])

        out[k] = np.column_stack(cols).astype(np.float32)
        print(
            f"  [7F LOCO Local-SAR] fold {k}/{n_folds-1} ({time.monotonic()-tk:.1f}s) | "
            f"tr_med={np.median(out[k, tr_idx, 0]):.3f} va_med={np.median(out[k, va_idx, 0]):.3f} te_med={np.median(out[k, n_tr:, 0]):.3f}",
            flush=True,
        )

    q = evaluate_upgma7f_quad(oof_sar_diag, data)
    print(format_quad_line("Pure 7F LOCO Local-SAR (0p)", q, sec=time.monotonic() - t0), flush=True)
    p_out = CACHE_DIR / "local_sar_7f.npz"
    np.savez_compressed(p_out, local_sar_fold=out)
    print(f"Saved {p_out.name} shape={out.shape}, finite={np.isfinite(out).all()}", flush=True)


if __name__ == "__main__":
    main()
