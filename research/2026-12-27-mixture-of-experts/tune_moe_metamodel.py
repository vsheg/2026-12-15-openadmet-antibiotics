"""Strictly Nested 7-Fold Mixture of Experts (MoE) Metamodel Research Suite (Frozen Legs Only).

Every base leg stays 100% untouched. We tune ONLY the MoE metamodel on:
  - Primary Anchor: Restored Checkpoint #3 (16 frozen legs, verified 0.66 / 0.44 public LB)
  - Generalization Cross-Check: Option A cf85 (16 frozen legs)

All hyperparameters (L2, diversity penalty, temperature scaling, class tying, router gamma, competence pruning)
are selected STRICTLY inside each outer fold's 6 inner training folds (ZERO outer-val peeking!).

Tests:
  Track 1 (Regression — 4 slots: HLM, MDCK, PPB, RPTEC):
    - Control: Checkpoint #3 Sparse_PerTarget + TL-1p
    - Static Simplex (positive weights summing to 1, inner-CV L2)
    - Residual-Covariance Diversity Simplex (`w^T Sigma_err w`, automatically penalizes BOTH weak models AND twins!)
    - Prediction-Correlation Diversity Simplex (`w^T R_+ w`, inner-CV)
    - Inside-fold TL-1p on HLM vs All-4-bounded-endpoints
    - Weighted Median / Hybrid L1 Mean+Median Pooling
    - Explicit Competence-Pruned Sparse Weight Vector (inner-CV gap -> exact 0 on weak slots)
    - Molecule Router (5 basic traits: MolWt, MolLogP, TPSA, fold-pure train Tc, disagreement)

  Track 2 (hERG — 5-weight [1 slot] vs 7-weight [3 direct class slots]):
    - Control: Checkpoint #3 SparseShrunkLL + Bridge + BayesMCC, and Full LLBlend
    - Per-model inside-fold 1-parameter Temperature Scaling (`TempCal`) before blending (fixes neural overconfidence!)
    - Linear probability pool vs Log-opinion / Geometric pool (`LogPool` + inside-fold global temperature)
    - 5w Static, 5w Diversity (`w^T R_+ w`), 5w Error-Brier-Covariance Diversity (`w^T Sigma_brier w`), 5w Molecule Router
    - 7w Untied Joint Prob, 7w Tied/Hierarchical Joint Prob (shrinks toward 5w via inner-CV `lam_tie`),
      7w OvR Binary, 7w Ordinal Cumulative (`P(>=30%)`, `P(>=70%)`), 7w Direct Class Voting
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import brier_score_loss, f1_score, log_loss, matthews_corrcoef

from moe_blender import (
    MoEModel,
    _apply_herg_5w_router,
    _apply_reg_router,
    _fit_herg_5w_router,
    _fit_herg_5w_simplex,
    _fit_herg_7w_joint,
    _fit_herg_7w_ovr,
    _fit_reg_router,
    _fit_reg_simplex,
    _pred_corr_penalty_matrix,
    _prob_corr_penalty_matrix,
    _probs_to_direct_votes,
    _softmax,
    build_nested_herg_bridge,
    compute_molecule_traits,
    evaluate_ckpt3_control,
    load_ckpt3_pool,
    load_option_a_pool,
)
from eval_leaderboard import _norm_probs, _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ASSAY_BOUNDS, TRACK1_TARGETS, evaluate_novel_oof, load_canonical_data, official_rae

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Advanced Metamodel Primitives (All Zero-Leakage, Analytical Gradients)
# ---------------------------------------------------------------------------
def _residual_cov_matrix(X: np.ndarray, y: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    """Ledoit-Wolf-style shrunk residual covariance Sigma_err = E[(X - y)(X - y)^T] normalized by scale^2.

    Automatically penalizes BOTH high-error (weak) models (large diagonal) AND correlated twins (large off-diagonal)!
    """
    scale = max(float(np.mean(np.abs(y - np.mean(y)))), 1e-6)
    E = (X - y[:, None]) / scale
    C = (E.T @ E) / max(len(y), 1)
    # Shrink slightly toward diagonal for numerical stability on ~700 rows
    diag_C = np.diag(np.diag(C))
    return (1.0 - shrink) * C + shrink * diag_C


def _brier_err_cov_matrix(prob_list: list[np.ndarray], y: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    """Multiclass Brier residual covariance across models: E[(P_m - Y)(P_{m'} - Y)^T]."""
    n = len(y)
    Y_oh = np.eye(3, dtype=np.float64)[y]
    E = np.column_stack([(_norm_probs(p) - Y_oh).reshape(-1) for p in prob_list])  # (3N, M)
    C = (E.T @ E) / max(n, 1)
    return (1.0 - shrink) * C + shrink * np.diag(np.diag(C))


def _weighted_median_rows(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact row-wise weighted median for L1-optimal robust pooling."""
    w = np.asarray(w, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    order = np.argsort(X, axis=1)
    X_sorted = np.take_along_axis(X, order, axis=1)
    W_sorted = w[order]
    cdf = np.cumsum(W_sorted, axis=1)
    idx = np.argmax(cdf >= 0.5, axis=1)
    return X_sorted[np.arange(len(X)), idx]


def _temp_scale_probs(p: np.ndarray, T: float) -> np.ndarray:
    lp = np.log(np.clip(_norm_probs(p), 1e-6, 1.0)) / max(T, 0.1)
    return _softmax(lp)


def _fit_model_temperature(p_tr: np.ndarray, y_tr: np.ndarray) -> float:
    """Strictly inside-fold 1-parameter temperature calibration minimizing 3-class LogLoss."""
    lp = np.log(np.clip(_norm_probs(p_tr), 1e-6, 1.0))
    idx = np.arange(len(y_tr))

    def obj(T: float) -> float:
        q = _softmax(lp / T)
        return float(-np.mean(np.log(np.clip(q[idx, y_tr], 1e-9, 1.0))))

    res = minimize_scalar(obj, bounds=(0.35, 3.5), method="bounded")
    return float(res.x)


def _fit_logpool_5w(
    prob_list: list[np.ndarray],
    y: np.ndarray,
    l2: float = 0.0,
    div_lam: float = 0.0,
    Pen: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit 5w log-opinion pool: softmax(inv_T * sum_m w_m log(p_m)) with analytical gradient."""
    n_m = len(prob_list)
    n = len(y)
    L_stack = np.stack([np.log(np.clip(_norm_probs(p), 1e-6, 1.0)) for p in prob_list], axis=0)  # (M, N, 3)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        w = _softmax(x[:n_m])
        inv_T = float(np.exp(np.clip(x[n_m], -1.2, 1.2)))
        S = np.tensordot(w, L_stack, axes=(0, 0))  # (N, 3)
        P = _softmax(inv_T * S)
        loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1.0))))
        # dL/d(inv_T * S) = (P - Y_oh) / n
        G = (P - Y_oh) / n  # (N, 3)
        g_inv_T = float(np.sum(G * S))
        g_log_inv_T = g_inv_T * inv_T
        g_w = inv_T * np.einsum("nc,mnc->m", G, L_stack)
        if l2 > 0.0:
            diff = w - 1.0 / n_m
            loss += l2 * float(np.sum(diff * diff))
            g_w = g_w + 2.0 * l2 * diff
        if div_lam > 0.0 and Pen is not None:
            Pw = Pen @ w
            loss += div_lam * float(w @ Pw)
            g_w = g_w + 2.0 * div_lam * Pw
        # Mild prior on log(inv_T) near 0 (T=1)
        loss += 0.005 * float(x[n_m] ** 2)
        g_log_inv_T += 0.01 * float(x[n_m])
        g_logits = w * (g_w - float(np.dot(w, g_w)))
        return loss, np.concatenate([g_logits, [g_log_inv_T]])

    x0 = np.zeros(n_m + 1, dtype=np.float64)
    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return _softmax(res.x[:n_m]), float(np.exp(np.clip(res.x[n_m], -1.2, 1.2)))


def _apply_logpool_5w(prob_list: list[np.ndarray], w: np.ndarray, inv_T: float) -> np.ndarray:
    L_stack = np.stack([np.log(np.clip(_norm_probs(p), 1e-6, 1.0)) for p in prob_list], axis=0)
    S = np.tensordot(w, L_stack, axes=(0, 0))
    return _softmax(inv_T * S)


def _fit_herg_7w_tied(
    prob_list: list[np.ndarray],
    y: np.ndarray,
    div_lam: float = 0.0,
    Pen: np.ndarray | None = None,
    tie_lam: float = 0.2,
    use_logpool: bool = False,
) -> tuple[np.ndarray, float]:
    """Fit 7w (3 x M) simplex weights with hierarchical cross-class tying toward shared 5w mean!

    When tie_lam -> inf, recovers exact 5-weight model. When tie_lam = 0, recovers untied 7-weight model.
    """
    n_m = len(prob_list)
    n = len(y)
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=0)  # (M, N, 3)
    L_stack = np.log(np.clip(P_stack, 1e-6, 1.0))
    Y_oh = np.eye(3, dtype=np.float64)[y]

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        W = np.stack([_softmax(x[c * n_m : (c + 1) * n_m]) for c in range(3)], axis=0)  # (3, M)
        inv_T = float(np.exp(np.clip(x[3 * n_m], -1.2, 1.2))) if use_logpool else 1.0

        if use_logpool:
            S = np.stack([W[c] @ L_stack[:, :, c] for c in range(3)], axis=1)  # (N, 3)
            P = _softmax(inv_T * S)
            loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1.0))))
            G = (P - Y_oh) / n
            g_log_inv_T = float(np.sum(G * S)) * inv_T + 0.01 * float(x[3 * n_m])
            loss += 0.005 * float(x[3 * n_m] ** 2)
            g_W = np.stack([inv_T * (L_stack[:, :, c] @ G[:, c]) for c in range(3)], axis=0)
        else:
            Q = np.stack([np.clip(W[c] @ P_stack[:, :, c], 1e-7, 1.0) for c in range(3)], axis=1)  # (N, 3)
            S_q = Q.sum(axis=1)
            P = Q / S_q[:, None]
            loss = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-9, 1.0))))
            g_Q = (1.0 / S_q[:, None] - Y_oh / Q) / n
            g_W = np.stack([P_stack[:, :, c] @ g_Q[:, c] for c in range(3)], axis=0)
            g_log_inv_T = 0.0

        # Cross-class tying penalty: tie_lam * sum_c ||w_c - w_bar||^2
        w_bar = W.mean(axis=0, keepdims=True)
        diff_t = W - w_bar
        loss += tie_lam * float(np.sum(diff_t * diff_t))
        g_W = g_W + 2.0 * tie_lam * diff_t

        # Diversity / covariance penalty on each class weight vector
        if div_lam > 0.0 and Pen is not None:
            for c in range(3):
                Pw = Pen @ W[c]
                loss += (div_lam / 3.0) * float(W[c] @ Pw)
                g_W[c] = g_W[c] + (2.0 * div_lam / 3.0) * Pw

        grads = []
        for c in range(3):
            wc = W[c]
            grads.append(wc * (g_W[c] - float(np.dot(wc, g_W[c]))))
        if use_logpool:
            grads.append(np.array([g_log_inv_T], dtype=np.float64))
        return loss, np.concatenate(grads)

    dim = 3 * n_m + (1 if use_logpool else 0)
    res = minimize(obj_and_grad, np.zeros(dim), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    W = np.stack([_softmax(res.x[c * n_m : (c + 1) * n_m]) for c in range(3)], axis=0)
    inv_T = float(np.exp(np.clip(res.x[3 * n_m], -1.2, 1.2))) if use_logpool else 1.0
    return W, inv_T


def _apply_herg_7w_tied(prob_list: list[np.ndarray], W: np.ndarray, inv_T: float, use_logpool: bool = False) -> np.ndarray:
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=0)
    if use_logpool:
        L_stack = np.log(np.clip(P_stack, 1e-6, 1.0))
        S = np.stack([W[c] @ L_stack[:, :, c] for c in range(3)], axis=1)
        return _softmax(inv_T * S)
    Q = np.stack([np.clip(W[c] @ P_stack[:, :, c], 1e-7, 1.0) for c in range(3)], axis=1)
    return _norm_probs(Q)


def _fit_herg_ordinal(
    prob_list: list[np.ndarray],
    y: np.ndarray,
    div_lam: float = 0.0,
    Pen: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2 ordinal cumulative boundary simplexes: w_ge1 for P(y>=1) and w_ge2 for P(y>=2)."""
    n_m = len(prob_list)
    n = len(y)
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=0)  # (M, N, 3)
    Q1_mat = (P_stack[:, :, 1] + P_stack[:, :, 2]).T  # (N, M) = P(y>=1)
    Q2_mat = P_stack[:, :, 2].T                       # (N, M) = P(y>=2)

    ws = []
    for Q_mat, y_bin in ((Q1_mat, (y >= 1).astype(np.float64)), (Q2_mat, (y >= 2).astype(np.float64))):
        def obj_and_grad(logits: np.ndarray) -> tuple[float, np.ndarray]:
            w = _softmax(logits)
            q = np.clip(Q_mat @ w, 1e-7, 1.0 - 1e-7)
            loss = -float(np.mean(y_bin * np.log(q) + (1.0 - y_bin) * np.log(1.0 - q)))
            g_q = -(y_bin / q - (1.0 - y_bin) / (1.0 - q)) / n
            g_w = Q_mat.T @ g_q
            if div_lam > 0.0 and Pen is not None:
                Pw = Pen @ w
                loss += div_lam * float(w @ Pw)
                g_w = g_w + 2.0 * div_lam * Pw
            return loss, w * (g_w - float(np.dot(w, g_w)))

        res = minimize(obj_and_grad, np.zeros(n_m), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        ws.append(_softmax(res.x))
    return ws[0], ws[1]


def _apply_herg_ordinal(prob_list: list[np.ndarray], w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    P_stack = np.stack([_norm_probs(p) for p in prob_list], axis=0)
    q1 = np.clip((P_stack[:, :, 1] + P_stack[:, :, 2]).T @ w1, 1e-6, 1.0 - 1e-6)
    q2 = np.clip(P_stack[:, :, 2].T @ w2, 1e-6, 1.0 - 1e-6)
    q2 = np.minimum(q2, q1 - 1e-6)
    p0 = np.clip(1.0 - q1, 1e-6, 1.0)
    p1 = np.clip(q1 - q2, 1e-6, 1.0)
    p2 = np.clip(q2, 1e-6, 1.0)
    return _norm_probs(np.column_stack([p0, p1, p2]))


# ---------------------------------------------------------------------------
# Track-1 Metamodel Suite (Strictly Nested 7-Fold CV, Zero Outer Peeking)
# ---------------------------------------------------------------------------
def eval_reg_variant(
    models: list[MoEModel],
    data: dict,
    mode: str,
    traits: dict | None = None,
    n_boot: int = 500,
) -> dict:
    """Evaluate one regression MoE metamodel variant strictly nested inside 7 folds."""
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])

    ens_oof = np.zeros((n_nov, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    weights_mat = np.zeros((len(models), 4), dtype=np.float64)

    for j, col in enumerate(TRACK1_TARGETS):
        active_idx = [i for i, m in enumerate(models) if m.mask_5[j] and m.oof_reg is not None]
        n_a = len(active_idx)
        X_nov_raw = np.column_stack([models[i].oof_reg[:, j] for i in active_idx])
        X_te_raw = np.column_stack([models[i].test_reg[:, j] for i in active_idx])
        lo_b, hi_b = ASSAY_BOUNDS[col]

        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
            va_m = fold_ids == k
            tr_folds = fold_ids[tr_m]
            inner_folds = np.unique(tr_folds)

            # Inside-fold TL-1p calibration (HLM only, or all 4 bounded endpoints in `tl1p_all4`)
            apply_tl = (j == 0) or (mode == "errcov_tl1p_all4" and j in (0, 2, 3))
            if apply_tl:
                X_tr = np.zeros((int(tr_m.sum()), n_a), dtype=np.float64)
                X_va = np.zeros((int(va_m.sum()), n_a), dtype=np.float64)
                X_te_k = np.zeros((n_te, n_a), dtype=np.float64)
                b_hi = 25.0 if j == 3 else 2.5
                for mi in range(n_a):
                    res = minimize_scalar(
                        lambda b: float(np.mean(np.abs(y_nov[tr_m, j] - _tl1p_transform(X_nov_raw[tr_m, mi], b, lo_b, hi_b)))),
                        bounds=(0.05, b_hi), method="bounded",
                    )
                    bk = float(res.x)
                    X_tr[:, mi] = _tl1p_transform(X_nov_raw[tr_m, mi], bk, lo_b, hi_b)
                    X_va[:, mi] = _tl1p_transform(X_nov_raw[va_m, mi], bk, lo_b, hi_b)
                    X_te_k[:, mi] = _tl1p_transform(X_te_raw[:, mi], bk, lo_b, hi_b)
            else:
                X_tr = X_nov_raw[tr_m]
                X_va = X_nov_raw[va_m]
                X_te_k = X_te_raw

            y_tr = y_nov[tr_m, j]

            if mode in ("errcov", "errcov_tl1p_all4", "errcov_wmed", "errcov_hybrid_med", "errcov_router"):
                # Inner-CV selection of (competence_gap, errcov_lam) strictly on 6 inner folds!
                gap_grid = (0.035, 0.06, 1.0)
                lam_grid = (0.0, 0.02, 0.06, 0.15, 0.35, 0.80)
                best_cfg, best_sc = (1.0, 0.06), np.inf
                for gap in gap_grid:
                    for lam in lam_grid:
                        in_pred = np.zeros_like(y_tr)
                        for kf in inner_folds:
                            im_tr = tr_folds != kf
                            im_va = tr_folds == kf
                            maes = np.mean(np.abs(X_tr[im_tr] - y_tr[im_tr, None]), axis=0)
                            order = np.argsort(maes)
                            kp = np.sort(order[maes[order] <= maes[order[0]] * (1.0 + gap)])
                            if len(kp) < min(5, n_a):
                                kp = np.sort(order[: min(5, n_a)])
                            C_in = _residual_cov_matrix(X_tr[im_tr][:, kp], y_tr[im_tr])
                            w_in = _fit_reg_simplex(X_tr[im_tr][:, kp], y_tr[im_tr], div_lam=lam, R_pos=C_in)
                            if mode == "errcov_wmed":
                                in_pred[im_va] = _weighted_median_rows(X_tr[im_va][:, kp], w_in)
                            elif mode == "errcov_hybrid_med":
                                in_pred[im_va] = 0.7 * (X_tr[im_va][:, kp] @ w_in) + 0.3 * _weighted_median_rows(X_tr[im_va][:, kp], w_in)
                            else:
                                in_pred[im_va] = X_tr[im_va][:, kp] @ w_in
                        sc = float(np.mean(np.abs(y_tr - in_pred)))
                        if sc < best_sc:
                            best_sc, best_cfg = sc, (gap, lam)

                gap_k, lam_k = best_cfg
                maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                order_k = np.argsort(maes_k)
                kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_k)])
                if len(kp_k) < min(5, n_a):
                    kp_k = np.sort(order_k[: min(5, n_a)])
                C_k = _residual_cov_matrix(X_tr[:, kp_k], y_tr)
                w_k = _fit_reg_simplex(X_tr[:, kp_k], y_tr, div_lam=lam_k, R_pos=C_k)

                if mode == "errcov_wmed":
                    pred_va = _weighted_median_rows(X_va[:, kp_k], w_k)
                    pred_te = _weighted_median_rows(X_te_k[:, kp_k], w_k)
                elif mode == "errcov_hybrid_med":
                    pred_va = 0.7 * (X_va[:, kp_k] @ w_k) + 0.3 * _weighted_median_rows(X_va[:, kp_k], w_k)
                    pred_te = 0.7 * (X_te_k[:, kp_k] @ w_k) + 0.3 * _weighted_median_rows(X_te_k[:, kp_k], w_k)
                elif mode == "errcov_router":
                    assert traits is not None
                    Z_tr_raw = np.column_stack([traits["static_nov"][tr_m], traits["max_tc_nov"][tr_m], X_tr[:, kp_k].std(axis=1)])
                    Z_va_raw = np.column_stack([traits["static_nov"][va_m], traits["max_tc_nov"][va_m], X_va[:, kp_k].std(axis=1)])
                    Z_te_raw = np.column_stack([traits["static_te"], traits["max_tc_te"], X_te_k[:, kp_k].std(axis=1)])
                    z_mu, z_sd = Z_tr_raw.mean(0, keepdims=True), np.maximum(Z_tr_raw.std(0, keepdims=True), 1e-6)
                    Z_tr = np.clip((Z_tr_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_va = np.clip((Z_va_raw - z_mu) / z_sd, -3.0, 3.0)
                    Z_te = np.clip((Z_te_raw - z_mu) / z_sd, -3.0, 3.0)
                    best_g, best_gsc = float("inf"), np.inf
                    for g in (1.0, 4.0, 15.0, float("inf")):
                        in_p = np.zeros_like(y_tr)
                        for kf in inner_folds:
                            im_tr, im_va = tr_folds != kf, tr_folds == kf
                            C_in = _residual_cov_matrix(X_tr[im_tr][:, kp_k], y_tr[im_tr])
                            w_in = _fit_reg_simplex(X_tr[im_tr][:, kp_k], y_tr[im_tr], div_lam=lam_k, R_pos=C_in)
                            Th_in = _fit_reg_router(X_tr[im_tr][:, kp_k], Z_tr[im_tr], y_tr[im_tr], w_in, gamma=g)
                            in_p[im_va] = _apply_reg_router(X_tr[im_va][:, kp_k], Z_tr[im_va], w_in, Th_in)
                        sc = float(np.mean(np.abs(y_tr - in_p)))
                        if sc < best_gsc:
                            best_gsc, best_g = sc, g
                    Th_k = _fit_reg_router(X_tr[:, kp_k], Z_tr, y_tr, w_k, gamma=best_g)
                    pred_va = _apply_reg_router(X_va[:, kp_k], Z_va, w_k, Th_k)
                    pred_te = _apply_reg_router(X_te_k[:, kp_k], Z_te, w_k, Th_k)
                else:
                    pred_va = X_va[:, kp_k] @ w_k
                    pred_te = X_te_k[:, kp_k] @ w_k

            elif mode == "errcov_intercept":
                # Positive simplex weights (Residual-Covariance diversity) + tiny regularized additive shift (inner-CV)
                gap_grid = (0.04, 0.07, 1.0)
                lam_grid = (0.0, 0.02, 0.08, 0.25, 0.60)
                best_cfg, best_sc = (1.0, 0.08), np.inf
                for gap in gap_grid:
                    for lam in lam_grid:
                        in_pred = np.zeros_like(y_tr)
                        for kf in inner_folds:
                            im_tr, im_va = tr_folds != kf, tr_folds == kf
                            maes = np.mean(np.abs(X_tr[im_tr] - y_tr[im_tr, None]), axis=0)
                            order = np.argsort(maes)
                            kp = np.sort(order[maes[order] <= maes[order[0]] * (1.0 + gap)])
                            if len(kp) < min(5, n_a):
                                kp = np.sort(order[: min(5, n_a)])
                            C_in = _residual_cov_matrix(X_tr[im_tr][:, kp], y_tr[im_tr])
                            w_in = _fit_reg_simplex(X_tr[im_tr][:, kp], y_tr[im_tr], div_lam=lam, R_pos=C_in)
                            raw_tr = X_tr[im_tr][:, kp] @ w_in
                            shift = float(np.median(y_tr[im_tr] - raw_tr)) * 0.5  # shrunk median bias correction
                            in_pred[im_va] = X_tr[im_va][:, kp] @ w_in + shift
                        sc = float(np.mean(np.abs(y_tr - in_pred)))
                        if sc < best_sc:
                            best_sc, best_cfg = sc, (gap, lam)
                gap_k, lam_k = best_cfg
                maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                order_k = np.argsort(maes_k)
                kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_k)])
                if len(kp_k) < min(5, n_a):
                    kp_k = np.sort(order_k[: min(5, n_a)])
                C_k = _residual_cov_matrix(X_tr[:, kp_k], y_tr)
                w_k = _fit_reg_simplex(X_tr[:, kp_k], y_tr, div_lam=lam_k, R_pos=C_k)
                shift_k = float(np.median(y_tr - X_tr[:, kp_k] @ w_k)) * 0.5
                pred_va = X_va[:, kp_k] @ w_k + shift_k
                pred_te = X_te_k[:, kp_k] @ w_k + shift_k

            elif mode == "static_sparse":
                gap_grid = (0.04, 0.07, 1.0)
                l2_grid = (0.0, 0.01, 0.03, 0.08, 0.20)
                best_cfg, best_sc = (0.07, 0.03), np.inf
                for gap in gap_grid:
                    for l2 in l2_grid:
                        in_pred = np.zeros_like(y_tr)
                        for kf in inner_folds:
                            im_tr, im_va = tr_folds != kf, tr_folds == kf
                            maes = np.mean(np.abs(X_tr[im_tr] - y_tr[im_tr, None]), axis=0)
                            order = np.argsort(maes)
                            kp = np.sort(order[maes[order] <= maes[order[0]] * (1.0 + gap)])
                            if len(kp) < min(5, n_a):
                                kp = np.sort(order[: min(5, n_a)])
                            w_in = _fit_reg_simplex(X_tr[im_tr][:, kp], y_tr[im_tr], l2=l2)
                            in_pred[im_va] = X_tr[im_va][:, kp] @ w_in
                        sc = float(np.mean(np.abs(y_tr - in_pred)))
                        if sc < best_sc:
                            best_sc, best_cfg = sc, (gap, l2)
                gap_k, l2_k = best_cfg
                maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                order_k = np.argsort(maes_k)
                kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_k)])
                if len(kp_k) < min(5, n_a):
                    kp_k = np.sort(order_k[: min(5, n_a)])
                w_k = _fit_reg_simplex(X_tr[:, kp_k], y_tr, l2=l2_k)
                pred_va = X_va[:, kp_k] @ w_k
                pred_te = X_te_k[:, kp_k] @ w_k

            else:
                raise ValueError(mode)

            if j == 3:
                pred_va = np.clip(pred_va, 0.0, 99.0)
                pred_te = np.clip(pred_te, 0.0, 99.0)
            ens_oof[va_m, j] = pred_va
            ens_te[:, j] += pred_te / n_folds
            for pos_s, loc_i in enumerate(kp_k):
                weights_mat[active_idx[loc_i], j] += w_k[pos_s] / n_folds

    m = evaluate_novel_oof(ens_oof, data, n_boot=n_boot)
    fold_ma = []
    for k in range(n_folds):
        fm = fold_ids == k
        fold_ma.append(float(np.mean([official_rae(y_nov[fm, j], ens_oof[fm, j]) for j in range(4)])))
    return {
        "MA_RAE": m["MA_RAE"],
        "MA_RAE_se": m["MA_RAE_boot_se"],
        "HLM": m["HLM_CLint"],
        "MDCK": m["MDCK-MDR1_Papp"],
        "PPB": m["PPB_fu"],
        "RPTEC": m["RPTEC_Cytotoxicity"],
        "fold_ma": np.array(fold_ma),
        "ens_oof": ens_oof,
        "ens_te": ens_te,
        "weights": weights_mat,
    }


# ---------------------------------------------------------------------------
# Track-2 hERG Metamodel Suite (5w vs 7w, TempCal, LogPool, BrierCov, Ordinal)
# ---------------------------------------------------------------------------
def eval_herg_variant(
    models: list[MoEModel],
    data: dict,
    mode: str,
    traits: dict | None = None,
    temp_cal: bool = True,
    n_boot: int = 500,
) -> dict:
    """Evaluate one hERG MoE metamodel variant strictly nested inside 7 folds (zero outer peeking!)."""
    nov_idx = data["novel_idx"]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    all_models = list(models)
    bridge = build_nested_herg_bridge(all_models, data, strategy="diversity")
    all_models.append(bridge)
    active_idx = [i for i, m in enumerate(all_models) if m.mask_5[4] and m.oof_probs is not None]
    n_a = len(active_idx)
    raw_oof = [_norm_probs(all_models[i].oof_probs) for i in active_idx]
    raw_te = [_norm_probs(all_models[i].test_probs) for i in active_idx]

    probs_oof = np.zeros((n_nov, 3), dtype=np.float64)
    probs_te = np.zeros((n_te, 3), dtype=np.float64)
    is_7w = mode.startswith("7w_")
    weights_out = np.zeros((len(all_models), 3 if is_7w else 1), dtype=np.float64)

    for k in range(n_folds):
        tr_m = (fold_ids != k) & mh
        va_m = fold_ids == k
        y_tr = ht_nov[tr_m].astype(int)
        tr_folds = fold_ids[tr_m]
        inner_folds = np.unique(tr_folds)

        # Strictly inside-fold 1-parameter temperature calibration per model (optional)
        if temp_cal:
            p_tr_l, p_va_l, p_te_l = [], [], []
            for mi in range(n_a):
                Tm = _fit_model_temperature(raw_oof[mi][tr_m], y_tr)
                p_tr_l.append(_temp_scale_probs(raw_oof[mi][tr_m], Tm))
                p_va_l.append(_temp_scale_probs(raw_oof[mi][va_m], Tm))
                p_te_l.append(_temp_scale_probs(raw_te[mi], Tm))
        else:
            p_tr_l = [p[tr_m] for p in raw_oof]
            p_va_l = [p[va_m] for p in raw_oof]
            p_te_l = list(raw_te)

        # Choose penalty matrix type
        if mode in ("5w_lin_l2", "5w_logpool_l2"):
            pen_type = "l2"
            lam_grid = (0.0, 0.02, 0.06, 0.15, 0.35)
        elif "brier" in mode:
            pen_type = "brier"
            lam_grid = (0.0, 0.05, 0.15, 0.40, 1.0, 2.5)
        else:
            pen_type = "corr"
            lam_grid = (0.0, 0.02, 0.06, 0.15, 0.30, 0.60)

        def _pen(pl: list[np.ndarray], yy: np.ndarray) -> np.ndarray | None:
            if pen_type == "brier":
                return _brier_err_cov_matrix(pl, yy)
            if pen_type == "corr":
                return _prob_corr_penalty_matrix(pl)
            return None

        if mode in ("5w_lin_l2", "5w_lin_corr", "5w_lin_brier", "5w_lin_brier_router"):
            best_lam, best_ll = 0.0, np.inf
            for lam in lam_grid:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w_in = _fit_herg_5w_simplex(
                        pl_in, y_tr[im_tr],
                        l2=(lam if pen_type == "l2" else 0.0),
                        div_lam=(0.0 if pen_type == "l2" else lam),
                        R_pos=_pen(pl_in, y_tr[im_tr]),
                    )
                    in_p[im_va] = _norm_probs(sum(wi * pi[im_va] for wi, pi in zip(w_in, p_tr_l, strict=True)))
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w_k = _fit_herg_5w_simplex(
                p_tr_l, y_tr,
                l2=(best_lam if pen_type == "l2" else 0.0),
                div_lam=(0.0 if pen_type == "l2" else best_lam),
                R_pos=_pen(p_tr_l, y_tr),
            )
            if mode == "5w_lin_brier_router":
                assert traits is not None
                dis_tr = np.stack(p_tr_l, axis=0).std(0).mean(1)
                dis_va = np.stack(p_va_l, axis=0).std(0).mean(1)
                dis_te = np.stack(p_te_l, axis=0).std(0).mean(1)
                Z_tr_r = np.column_stack([traits["static_nov"][tr_m], traits["max_tc_nov"][tr_m], dis_tr])
                Z_va_r = np.column_stack([traits["static_nov"][va_m], traits["max_tc_nov"][va_m], dis_va])
                Z_te_r = np.column_stack([traits["static_te"], traits["max_tc_te"], dis_te])
                z_mu, z_sd = Z_tr_r.mean(0, keepdims=True), np.maximum(Z_tr_r.std(0, keepdims=True), 1e-6)
                Z_tr = np.clip((Z_tr_r - z_mu) / z_sd, -3.0, 3.0)
                Z_va = np.clip((Z_va_r - z_mu) / z_sd, -3.0, 3.0)
                Z_te = np.clip((Z_te_r - z_mu) / z_sd, -3.0, 3.0)
                best_g, best_gll = float("inf"), np.inf
                for g in (2.0, 8.0, 30.0, float("inf")):
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr, im_va = tr_folds != kf, tr_folds == kf
                        pl_in = [p[im_tr] for p in p_tr_l]
                        w_in = _fit_herg_5w_simplex(pl_in, y_tr[im_tr], div_lam=best_lam, R_pos=_pen(pl_in, y_tr[im_tr]))
                        Th_in = _fit_herg_5w_router(pl_in, Z_tr[im_tr], y_tr[im_tr], w_in, gamma=g)
                        in_p[im_va] = _apply_herg_5w_router([p[im_va] for p in p_tr_l], Z_tr[im_va], w_in, Th_in)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_gll:
                        best_gll, best_g = ll_c, g
                Th_k = _fit_herg_5w_router(p_tr_l, Z_tr, y_tr, w_k, gamma=best_g)
                probs_oof[va_m] = _apply_herg_5w_router(p_va_l, Z_va, w_k, Th_k)
                probs_te += _apply_herg_5w_router(p_te_l, Z_te, w_k, Th_k) / n_folds
            else:
                probs_oof[va_m] = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_va_l, strict=True)))
                probs_te += _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_te_l, strict=True))) / n_folds
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds

        elif mode in ("5w_logpool_l2", "5w_logpool_corr", "5w_logpool_brier"):
            best_lam, best_ll = 0.0, np.inf
            for lam in lam_grid:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w_in, it_in = _fit_logpool_5w(
                        pl_in, y_tr[im_tr],
                        l2=(lam if pen_type == "l2" else 0.0),
                        div_lam=(0.0 if pen_type == "l2" else lam),
                        Pen=_pen(pl_in, y_tr[im_tr]),
                    )
                    in_p[im_va] = _apply_logpool_5w([p[im_va] for p in p_tr_l], w_in, it_in)
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w_k, it_k = _fit_logpool_5w(
                p_tr_l, y_tr,
                l2=(best_lam if pen_type == "l2" else 0.0),
                div_lam=(0.0 if pen_type == "l2" else best_lam),
                Pen=_pen(p_tr_l, y_tr),
            )
            probs_oof[va_m] = _apply_logpool_5w(p_va_l, w_k, it_k)
            probs_te += _apply_logpool_5w(p_te_l, w_k, it_k) / n_folds
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds

        elif mode in ("7w_tied_lin_brier", "7w_tied_logpool_brier", "7w_untied_lin_brier"):
            use_lp = "logpool" in mode
            tie_grid = (0.0,) if "untied" in mode else (0.05, 0.25, 1.0, 5.0)
            best_cfg, best_ll = (0.15, tie_grid[0]), np.inf
            for lam in (0.05, 0.25, 0.80):
                for tie in tie_grid:
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr, im_va = tr_folds != kf, tr_folds == kf
                        pl_in = [p[im_tr] for p in p_tr_l]
                        W_in, it_in = _fit_herg_7w_tied(
                            pl_in, y_tr[im_tr], div_lam=lam, Pen=_brier_err_cov_matrix(pl_in, y_tr[im_tr]),
                            tie_lam=tie, use_logpool=use_lp,
                        )
                        in_p[im_va] = _apply_herg_7w_tied([p[im_va] for p in p_tr_l], W_in, it_in, use_logpool=use_lp)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_cfg = ll_c, (lam, tie)
            lam_k, tie_k = best_cfg
            W_k, it_k = _fit_herg_7w_tied(
                p_tr_l, y_tr, div_lam=lam_k, Pen=_brier_err_cov_matrix(p_tr_l, y_tr), tie_lam=tie_k, use_logpool=use_lp
            )
            probs_oof[va_m] = _apply_herg_7w_tied(p_va_l, W_k, it_k, use_logpool=use_lp)
            probs_te += _apply_herg_7w_tied(p_te_l, W_k, it_k, use_logpool=use_lp) / n_folds
            for c in range(3):
                for loc_i, glob_i in enumerate(active_idx):
                    weights_out[glob_i, c] += W_k[c, loc_i] / n_folds

        elif mode == "7w_ordinal_brier":
            best_lam, best_ll = 0.15, np.inf
            for lam in (0.0, 0.05, 0.20, 0.60, 1.50):
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w1_in, w2_in = _fit_herg_ordinal(pl_in, y_tr[im_tr], div_lam=lam, Pen=_brier_err_cov_matrix(pl_in, y_tr[im_tr]))
                    in_p[im_va] = _apply_herg_ordinal([p[im_va] for p in p_tr_l], w1_in, w2_in)
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w1_k, w2_k = _fit_herg_ordinal(p_tr_l, y_tr, div_lam=best_lam, Pen=_brier_err_cov_matrix(p_tr_l, y_tr))
            probs_oof[va_m] = _apply_herg_ordinal(p_va_l, w1_k, w2_k)
            probs_te += _apply_herg_ordinal(p_te_l, w1_k, w2_k) / n_folds
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w1_k[loc_i] / n_folds
                weights_out[glob_i, 1] += 0.5 * (w1_k[loc_i] + w2_k[loc_i]) / n_folds
                weights_out[glob_i, 2] += w2_k[loc_i] / n_folds
        else:
            raise ValueError(mode)

    probs_oof = _norm_probs(probs_oof)
    probs_te = _norm_probs(probs_te)
    sel_oof = bayes_expected_mcc_decode(probs_oof)
    sel_te = bayes_expected_mcc_decode(probs_te)
    arg_oof = probs_oof.argmax(axis=1)

    ev = evaluate_novel_oof(np.zeros((n_nov, 5)), data, herg_tier_pred=sel_oof, n_boot=n_boot)
    ll = float(log_loss(yt, probs_oof[mh], labels=[0, 1, 2]))
    Y_oh = np.eye(3, dtype=np.float64)[yt]
    brier = float(np.mean(np.sum((probs_oof[mh] - Y_oh) ** 2, axis=1)))
    f1 = float(f1_score(yt, sel_oof[mh], average="macro"))
    arg_mcc = float(matthews_corrcoef(yt, arg_oof[mh]))

    fold_ll, fold_mcc = [], []
    for k in range(n_folds):
        fm = (fold_ids == k) & mh
        fold_ll.append(float(log_loss(ht_nov[fm].astype(int), probs_oof[fm], labels=[0, 1, 2])))
        fold_mcc.append(float(matthews_corrcoef(ht_nov[fm].astype(int), sel_oof[fm])))

    return {
        "LL": ll,
        "Brier": brier,
        "MCC": ev["hERG_MCC"],
        "MCC_se": ev["hERG_MCC_boot_se"],
        "Argmax_MCC": arg_mcc,
        "MacroF1": f1,
        "fold_ll": np.array(fold_ll),
        "fold_mcc": np.array(fold_mcc),
        "probs_oof": probs_oof,
        "probs_te": probs_te,
        "sel_oof": sel_oof,
        "sel_te": sel_te,
        "weights": weights_out,
        "model_names": [m.name for m in all_models],
    }


def run_suite(pool_name: str, models: list[MoEModel], data: dict, traits: dict) -> None:
    print(f"\n{'=' * 108}")
    print(f"POOL: {pool_name} ({len(models)} FROZEN LEGS) — Strictly Nested 7-Fold Novel CV (Zero Outer Peeking)")
    print(f"{'=' * 108}")

    ctrl = evaluate_ckpt3_control(models, data, n_boot=500)
    c_sh, c_ll = ctrl["ckpt3_sparse_sh"], ctrl["ckpt3_full_ll"]

    print("\n--- TRACK 1: Regression MoE Metamodel Variants (4 targets: HLM, MDCK, PPB, RPTEC) ---")
    print(
        f"  {'Control: Ckpt3 Sparse_PerTarget':38s} | MA-RAE={c_sh['MA_RAE']:.4f} ± {c_sh['MA_RAE_se']:.4f} | "
        f"HLM={c_sh['HLM']:.4f} MDCK={c_sh['MDCK']:.4f} PPB={c_sh['PPB']:.4f} RPTEC={c_sh['RPTEC']:.4f}"
    )
    for mode, label in (
        ("static_sparse", "Static Simplex (inner-CV gap+L2)"),
        ("errcov", "Residual-Cov Diversity (w^T S_err w)"),
        ("errcov_intercept", "Residual-Cov Div + Shrunk Median Shift"),
        ("errcov_tl1p_all4", "Residual-Cov Div + TL-1p (HLM/PPB/RPTEC)"),
        ("errcov_wmed", "Residual-Cov Div + Weighted Median"),
        ("errcov_hybrid_med", "Residual-Cov Div + 70/30 Mean/Median"),
        ("errcov_router", "Residual-Cov Div + 5-Trait Router"),
    ):
        t0 = time.monotonic()
        r = eval_reg_variant(models, data, mode=mode, traits=traits, n_boot=500)
        print(
            f"  {label:38s} | MA-RAE={r['MA_RAE']:.4f} ± {r['MA_RAE_se']:.4f} ({r['MA_RAE'] - c_sh['MA_RAE']:+.4f}) | "
            f"HLM={r['HLM']:.4f} MDCK={r['MDCK']:.4f} PPB={r['PPB']:.4f} RPTEC={r['RPTEC']:.4f} | {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    print("\n--- TRACK 2: hERG MoE Metamodel Variants (5w vs 7w, TempCal, LogPool, BrierCov, Ordinal) ---")
    print(
        f"  {'Control: Ckpt3 SparseShrunkLL (5w)':38s} | LL={c_sh['LL']:.4f} | Brier=  —   | "
        f"BayesMCC={c_sh['MCC']:.4f} ± {c_sh['MCC_se']:.4f} | ArgMCC={c_sh['Argmax_MCC']:.4f} | F1={c_sh['MacroF1']:.4f}"
    )
    print(
        f"  {'Control: Ckpt3 Full LLBlend (5w)':38s} | LL={c_ll['LL']:.4f} | Brier=  —   | "
        f"BayesMCC={c_ll['MCC']:.4f} ± {c_ll['MCC_se']:.4f} | ArgMCC={c_ll['Argmax_MCC']:.4f} | F1={c_ll['MacroF1']:.4f}"
    )
    herg_variants = [
        ("5w_lin_l2", False, "5w Linear Pool Static (no TempCal)"),
        ("5w_lin_l2", True, "5w Linear Pool Static + TempCal"),
        ("5w_lin_corr", True, "5w Linear Pool Corr-Div + TempCal"),
        ("5w_lin_brier", False, "5w Linear Pool BrierCov (no TempCal)"),
        ("5w_lin_brier", True, "5w Linear Pool BrierCov + TempCal"),
        ("5w_lin_brier_router", True, "5w BrierCov + TempCal + 5-Trait Router"),
        ("5w_logpool_l2", False, "5w LogPool Static (no TempCal)"),
        ("5w_logpool_l2", True, "5w LogPool Static + TempCal"),
        ("5w_logpool_corr", True, "5w LogPool Corr-Div + TempCal"),
        ("5w_logpool_brier", True, "5w LogPool BrierCov + TempCal"),
        ("7w_untied_lin_brier", True, "7w Untied Joint BrierCov + TempCal"),
        ("7w_tied_lin_brier", True, "7w Tied->5w Joint BrierCov + TempCal"),
        ("7w_tied_logpool_brier", True, "7w Tied->5w LogPool BrierCov + TempCal"),
        ("7w_ordinal_brier", True, "7w Ordinal (P>=30%, P>=70%) + TempCal"),
    ]
    for mode, tc, label in herg_variants:
        t0 = time.monotonic()
        h = eval_herg_variant(models, data, mode=mode, traits=traits, temp_cal=tc, n_boot=500)
        print(
            f"  {label:38s} | LL={h['LL']:.4f} ({h['LL']-c_sh['LL']:+.4f}) | Brier={h['Brier']:.4f} | "
            f"BayesMCC={h['MCC']:.4f} ± {h['MCC_se']:.4f} ({h['MCC']-c_sh['MCC']:+.4f}) | "
            f"ArgMCC={h['Argmax_MCC']:.4f} | F1={h['MacroF1']:.4f} | {time.monotonic()-t0:.1f}s",
            flush=True,
        )


def main() -> None:
    data = load_canonical_data()
    traits = compute_molecule_traits(data)
    run_suite("Restored Checkpoint #3 (LB 0.66 / 0.44)", load_ckpt3_pool(), data, traits)
    run_suite("CO-ADD + ChEMBL-37 cf85 Option A", load_option_a_pool(), data, traits)


if __name__ == "__main__":
    main()
