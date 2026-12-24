"""Build Strictly Fold-Pure Leave-One-Cluster-Out (LOCO) Multi-Similarity Local-SAR Features (`cache/local_sar_upgma5f.npz`).

Directly attacks the #1 structural gap uncovered by Wave-E EDA:
- 42.2% of `test_2789` has a training analog at `Tc >= 0.40` (19.1% at `Tc >= 0.50`), yet global SVD TFMs have
  ZERO explicit visibility into nearest-neighbor training labels or local SAR cliffs!
- CRITICAL ANTI-MEMORIZATION SAFEGUARD (LOCO):
  For every training molecule `i in tr_idx_k`, we mask out its ENTIRE UPGMA `d=0.68` cluster (`cluster_id[r] == cluster_id[i]`)
  before computing neighbor similarities and weighted neighbor labels!
  Thus `tr_idx_k`, `va_idx_k`, and `test_2789` share the EXACT same cross-cluster neighbor similarity distribution
  (`med_nn = 0.377` vs `test 0.375`, `max_nn <= 0.708`) — ZERO in-cluster target memorization, ZERO outer-val leakage!

Outputs:
- `cache/local_sar_upgma5f.npz`: `local_sar_fold` of shape `(5, 9298, 50)` float32, aligned to `all_ids`!
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from eval_utils import ALL_REG_TARGETS, CACHE_DIR
from feature_store import load_all_feature_blocks
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data

warnings.filterwarnings("ignore")


def _tanimoto_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact Ruzicka/Tanimoto similarity (N_A, N_B) in float32."""
    A32 = A.astype(np.float32, copy=False)
    B32 = B.astype(np.float32, copy=False)
    dot = A32 @ B32.T
    na = (A32 * A32).sum(axis=1, keepdims=True)
    nb = (B32 * B32).sum(axis=1, keepdims=True).T
    return (dot / np.maximum(na + nb - dot, 1e-8)).astype(np.float32)


def _cosine_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A_n = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    B_n = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return (A_n @ B_n.T).astype(np.float32)


def _topk_weighted_stats(S: np.ndarray, y_ref: np.ndarray, k_max: int = 15, power: float = 5.0):
    """Vectorized top-k neighbor stats from similarity matrix S (N_all, N_ref) and finite y_ref (N_ref,)."""
    n_all = S.shape[0]
    k_use = min(k_max, S.shape[1])
    # Partial top-k indices along axis=1
    part = np.argpartition(-S, kth=k_use - 1, axis=1)[:, :k_use]
    s_top = np.take_along_axis(S, part, axis=1)
    ord_ = np.argsort(-s_top, axis=1)
    idx_top = np.take_along_axis(part, ord_, axis=1)
    s_top = np.take_along_axis(s_top, ord_, axis=1)
    y_top = y_ref[idx_top]

    s_pos = np.maximum(s_top, 0.0).astype(np.float64)
    w_k5 = np.power(s_pos[:, :5], power + 1.0) + 1e-9
    w_k15 = np.power(s_pos, power - 1.0) + 1e-9
    w_k10 = np.power(s_pos[:, :10], power) + 1e-9

    max_s = s_top[:, 0].astype(np.float32)
    mean5_s = s_top[:, :5].mean(axis=1).astype(np.float32)
    top1_y = y_top[:, 0].astype(np.float32)
    wmean5_y = (np.sum(w_k5 * y_top[:, :5], axis=1) / np.sum(w_k5, axis=1)).astype(np.float32)
    wmean15_y = (np.sum(w_k15 * y_top, axis=1) / np.sum(w_k15, axis=1)).astype(np.float32)
    wmean10_y = (np.sum(w_k10 * y_top[:, :10], axis=1) / np.sum(w_k10, axis=1)).astype(np.float32)
    wstd10_y = np.sqrt(np.maximum(np.sum(w_k10 * (y_top[:, :10] - wmean10_y[:, None]) ** 2, axis=1) / np.sum(w_k10, axis=1), 0.0)).astype(np.float32)
    return max_s, mean5_s, top1_y, wmean5_y, wmean15_y, wstd10_y


def _topk_class_probs(S: np.ndarray, c_ref: np.ndarray, k_use: int = 15, power: float = 5.0) -> np.ndarray:
    part = np.argpartition(-S, kth=min(k_use, S.shape[1]) - 1, axis=1)[:, : min(k_use, S.shape[1])]
    s_top = np.maximum(np.take_along_axis(S, part, axis=1), 0.0).astype(np.float64)
    c_top = c_ref[part]
    w = np.power(s_top, power) + 1e-9
    w_sum = np.sum(w, axis=1, keepdims=True)
    probs = np.zeros((S.shape[0], 3), dtype=np.float32)
    for cls in range(3):
        probs[:, cls] = (np.sum(w * (c_top == cls), axis=1) / w_sum[:, 0]).astype(np.float32)
    return probs


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma5f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    n_tr = len(data["train_ids"])
    n_all = len(data["all_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    y_eval = data["y_eval"]
    herg_tier = data["herg_tier"]

    print(f"Computing exact 2D ECFP4 & AtomPair similarity matrices ({n_all} x {n_tr})...", flush=True)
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
        tr_cl = cluster_ids[tr_idx]  # (N_tr_k,)

        # Fold-pure bioisostere + 15-pocket Boltz-2 cosine space (standardized strictly on tr_idx!)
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

        # CRITICAL LOCO SAFEGUARD: mask ENTIRE same cluster for every row i in tr_idx!
        # (va_idx and test_2789 already belong to disjoint clusters; masking tr_idx aligns train & val/test neighbor regimes!)
        same_cl = cluster_ids[tr_idx][:, None] == tr_cl[None, :]
        S_ec[tr_idx] = np.where(same_cl, -1.0, S_ec[tr_idx])
        S_ap[tr_idx] = np.where(same_cl, -1.0, S_ap[tr_idx])
        S_bi[tr_idx] = np.where(same_cl, -1.0, S_bi[tr_idx])

        cols = []
        # 4 global neighbor density / novelty indicators
        top5_ec = np.partition(-S_ec, kth=4, axis=1)[:, :5]
        cols.extend([
            S_ec.max(axis=1).astype(np.float32),
            (-top5_ec).mean(axis=1).astype(np.float32),
            S_ap.max(axis=1).astype(np.float32),
            S_bi.max(axis=1).astype(np.float32),
        ])

        # 5 targets x 8 features = 40 local-SAR features
        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx[mj], j].astype(np.float32)
            # Use log1p on RPTEC (j=3) so kNN mean isn't skewed by extreme high-cytotox outliers!
            yj_use = np.log1p(np.clip(yj, 0.0, 99.0)) if j == 3 else yj
            ms_e, m5_e, t1_e, wm5_e, wm15_e, ws10_e = _topk_weighted_stats(S_ec[:, mj], yj_use, k_max=15, power=5.0)
            _, _, _, _, wm15_a, _ = _topk_weighted_stats(S_ap[:, mj], yj_use, k_max=15, power=5.0)
            _, _, _, _, wm15_b, _ = _topk_weighted_stats(S_bi[:, mj], yj_use, k_max=15, power=6.0)
            cols.extend([ms_e, m5_e, t1_e, wm5_e, wm15_e, ws10_e, wm15_a, wm15_b])

            blend_va = 0.40 * wm15_e[va_idx] + 0.25 * wm15_a[va_idx] + 0.35 * wm15_b[va_idx]
            oof_sar_diag[va_idx, j] = np.clip(np.expm1(blend_va), 0.0, 99.0) if j == 3 else blend_va

        # 6 hERG_Tier neighbor class probabilities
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
            f"  LOCO local-SAR fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s) | "
            f"tr_med_nn={np.median(out[k, tr_idx, 0]):.3f} va_med_nn={np.median(out[k, va_idx, 0]):.3f} te_med_nn={np.median(out[k, n_tr:, 0]):.3f}",
            flush=True,
        )

    tr_m = evaluate_upgma5f_triple(oof_sar_diag, data)
    print(format_triple_line("Pure LOCO Local-SAR kNN (0 params!)", tr_m, sec=time.monotonic() - t0), flush=True)
    p_out = CACHE_DIR / "local_sar_upgma5f.npz"
    np.savez_compressed(p_out, local_sar_fold=out)
    print(f"Saved {p_out.name} shape={out.shape}, finite={np.isfinite(out).all()}", flush=True)


if __name__ == "__main__":
    main()
