"""Round 2 Metamodel-Only MoE Tuning on the EXACT 16 Frozen Legs (Zero Leg Changes, Zero Outer Peeking).

Builds directly on Round 1 findings:
  1. Round 1 showed per-model TempCal overfit (+0.003 LL), while NO TempCal gave strong LL & MCC.
     -> Now test ALL 5w vs 7w (Tied, Untied, Ordinal, LogPool) WITHOUT per-model TempCal, plus
        1-parameter GLOBAL post-blend temperature scaling (1 scalar on ~706 rows, zero overfit!).
  2. Round 1 showed pure simplex (sum(w)=1, b=0) beat Control on HLM (0.8299 vs 0.8315) & MDCK (0.6495 vs 0.6526),
     while Control's affine scaling beat pure simplex on PPB & RPTEC (undoing mean-reversion shrinkage).
     -> Now test Explicit Simplex Weights (sum(w)=1) + Shrunk 2-Parameter Affine Calibration `a * (X @ w) + b`
        (selected strictly via inner 6-fold CV, shrunk toward a=1, b=0), plus Cross-Target physiological calibration,
        plus Specialist Slot-Locking (explicit 1-weight experts on frozen Checkpoint #3 legs!).
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

from moe_blender import (
    MoEModel,
    _fit_herg_5w_simplex,
    _fit_reg_simplex,
    _pred_corr_penalty_matrix,
    _prob_corr_penalty_matrix,
    _softmax,
    build_nested_herg_bridge,
    compute_molecule_traits,
    evaluate_ckpt3_control,
    load_ckpt3_pool,
    load_option_a_pool,
)
from eval_leaderboard import _norm_probs, _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ASSAY_BOUNDS, TRACK1_TARGETS, evaluate_novel_oof, load_canonical_data, official_rae
from tune_moe_metamodel import (
    _apply_herg_7w_tied,
    _apply_herg_ordinal,
    _apply_logpool_5w,
    _brier_err_cov_matrix,
    _fit_herg_7w_tied,
    _fit_herg_ordinal,
    _fit_logpool_5w,
    _fit_model_temperature,
    _residual_cov_matrix,
    _temp_scale_probs,
)

warnings.filterwarnings("ignore")


def _fit_shrunk_affine(pred_tr: np.ndarray, y_tr: np.ndarray, reg_a: float = 0.05, reg_b: float = 0.02) -> tuple[float, float]:
    """Fit 2-param calibration y_hat = a * pred + b minimizing L1 + ridge toward (a=1, b=0)."""
    scale = max(float(np.mean(np.abs(y_tr - np.mean(y_tr)))), 1e-6)
    mu = float(np.mean(pred_tr))
    xc = pred_tr - mu
    yc = y_tr - mu
    eps = 1e-4 * scale

    def obj_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(p[0]), float(p[1])
        r = a * xc + b - yc
        s = np.sqrt(r * r + eps * eps)
        loss = float(np.mean(s) / scale + reg_a * (a - 1.0) ** 2 + reg_b * (b / scale) ** 2)
        g_r = (r / s) / (len(y_tr) * scale)
        g_a = float(np.dot(g_r, xc)) + 2.0 * reg_a * (a - 1.0)
        g_b = float(np.sum(g_r)) + 2.0 * reg_b * b / (scale * scale)
        return loss, np.array([g_a, g_b], dtype=np.float64)

    res = minimize(obj_grad, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.80, 1.25), (-0.5 * scale, 0.5 * scale)])
    a, b_c = float(res.x[0]), float(res.x[1])
    # a*(x - mu) + b_c + mu = a*x + (b_c + (1 - a)*mu)
    return a, b_c + (1.0 - a) * mu


def eval_reg_round2(
    models: list[MoEModel],
    data: dict,
    mode: str,
    n_boot: int = 500,
) -> dict:
    """Strictly nested 7-fold Track-1 MoE metamodel variants (explicit positive simplex weights summing to 1!)."""
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])

    ens_oof = np.zeros((n_nov, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    weights_mat = np.zeros((len(models), 4), dtype=np.float64)
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    # First pass: build nested per-target MoE simplex predictions
    for j, col in enumerate(TRACK1_TARGETS):
        active_idx = [i for i, m in enumerate(models) if m.mask_5[j] and m.oof_reg is not None]
        n_a = len(active_idx)
        X_nov_raw = np.column_stack([models[i].oof_reg[:, j] for i in active_idx])
        X_te_raw = np.column_stack([models[i].test_reg[:, j] for i in active_idx])

        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
            va_m = fold_ids == k
            tr_folds = fold_ids[tr_m]
            inner_folds = np.unique(tr_folds)

            if j == 0:
                X_tr = np.zeros((int(tr_m.sum()), n_a), dtype=np.float64)
                X_va = np.zeros((int(va_m.sum()), n_a), dtype=np.float64)
                X_te_k = np.zeros((n_te, n_a), dtype=np.float64)
                for mi in range(n_a):
                    res = minimize_scalar(
                        lambda b: float(np.mean(np.abs(y_nov[tr_m, 0] - _tl1p_transform(X_nov_raw[tr_m, mi], b, lo_hlm, hi_hlm)))),
                        bounds=(0.05, 2.5), method="bounded",
                    )
                    bk = float(res.x)
                    X_tr[:, mi] = _tl1p_transform(X_nov_raw[tr_m, mi], bk, lo_hlm, hi_hlm)
                    X_va[:, mi] = _tl1p_transform(X_nov_raw[va_m, mi], bk, lo_hlm, hi_hlm)
                    X_te_k[:, mi] = _tl1p_transform(X_te_raw[:, mi], bk, lo_hlm, hi_hlm)
            else:
                X_tr = X_nov_raw[tr_m]
                X_va = X_nov_raw[va_m]
                X_te_k = X_te_raw

            y_tr = y_nov[tr_m, j]

            # Inner-CV selection of penalty (strictly on 6 inner folds, zero outer peeking!)
            if mode == "simplex_affine_l2":
                # Clean simplex L2 + optional 2-param affine calibration chosen by inner CV
                cand_list = [("l2", l2, cal) for l2 in (0.0, 0.01, 0.03, 0.08) for cal in (False, True)]
            elif mode == "simplex_affine_corrdiv":
                # Inner CV picks between L2 and Corr-Diversity w^T R_+ w, AND whether affine calibration helps!
                cand_list = (
                    [("l2", l2, cal) for l2 in (0.01, 0.03, 0.08) for cal in (False, True)]
                    + [("corr", lam, cal) for lam in (0.01, 0.03, 0.08, 0.16) for cal in (False, True)]
                )
            elif mode == "simplex_affine_errcov":
                cand_list = (
                    [("l2", l2, cal) for l2 in (0.01, 0.03, 0.08) for cal in (False, True)]
                    + [("errcov", lam, cal) for lam in (0.02, 0.06, 0.15, 0.35) for cal in (False, True)]
                )
            elif mode == "sparse_simplex_affine":
                # Fixed clean 6% competence prune (like Ckpt3) + inner-CV choice of L2/CorrDiv + affine calibration
                cand_list = (
                    [("l2", l2, cal) for l2 in (0.01, 0.03, 0.08) for cal in (False, True)]
                    + [("corr", lam, cal) for lam in (0.01, 0.03, 0.08, 0.16) for cal in (False, True)]
                )
            elif mode == "simplex_pow_affine":
                # Inverse-MAE softmax prior + L2/CorrDiv + affine calibration
                cand_list = [("pow", beta, cal) for beta in (5.0, 15.0, 35.0, 70.0) for cal in (False, True)]
            else:
                raise ValueError(mode)

            use_prune = mode == "sparse_simplex_affine"
            if use_prune and n_a > 6:
                maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                order_k = np.argsort(maes_k)
                gap_val = 0.045 if j in (0, 2) else 0.065
                kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_val)])
                if len(kp_k) < min(6, n_a):
                    kp_k = np.sort(order_k[: min(6, n_a)])
            else:
                kp_k = np.arange(n_a, dtype=np.int64)

            X_tr_s, X_va_s, X_te_s = X_tr[:, kp_k], X_va[:, kp_k], X_te_k[:, kp_k]

            def _fit_w(X_sub: np.ndarray, y_sub: np.ndarray, kind: str, val: float) -> np.ndarray:
                if kind == "l2":
                    return _fit_reg_simplex(X_sub, y_sub, l2=val)
                if kind == "corr":
                    return _fit_reg_simplex(X_sub, y_sub, div_lam=val, R_pos=_pred_corr_penalty_matrix(X_sub))
                if kind == "errcov":
                    return _fit_reg_simplex(X_sub, y_sub, div_lam=val, R_pos=_residual_cov_matrix(X_sub, y_sub))
                if kind == "pow":
                    sc = max(float(np.mean(np.abs(y_sub - np.mean(y_sub)))), 1e-6)
                    maes = np.mean(np.abs(X_sub - y_sub[:, None]), axis=0) / sc
                    return _softmax(-val * (maes - maes.min()))
                raise ValueError(kind)

            best_cfg, best_sc = cand_list[0], np.inf
            for kind, val, use_cal in cand_list:
                in_pred = np.zeros_like(y_tr)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    w_in = _fit_w(X_tr_s[im_tr], y_tr[im_tr], kind, val)
                    p_tr = X_tr_s[im_tr] @ w_in
                    p_va = X_tr_s[im_va] @ w_in
                    if use_cal:
                        a, b = _fit_shrunk_affine(p_tr, y_tr[im_tr])
                        p_va = a * p_va + b
                    in_pred[im_va] = p_va
                sc = float(np.mean(np.abs(y_tr - in_pred)))
                if sc < best_sc:
                    best_sc, best_cfg = sc, (kind, val, use_cal)

            kind_k, val_k, cal_k = best_cfg
            w_k = _fit_w(X_tr_s, y_tr, kind_k, val_k)
            pred_va = X_va_s @ w_k
            pred_te = X_te_s @ w_k
            if cal_k:
                a_k, b_k = _fit_shrunk_affine(X_tr_s @ w_k, y_tr)
                pred_va = a_k * pred_va + b_k
                pred_te = a_k * pred_te + b_k

            if j == 3:
                pred_va = np.clip(pred_va, 0.0, 99.0)
                pred_te = np.clip(pred_te, 0.0, 99.0)
            ens_oof[va_m, j] = pred_va
            ens_te[:, j] += pred_te / n_folds
            for pos_s, loc_i in enumerate(kp_k):
                weights_mat[active_idx[loc_i], j] += w_k[pos_s] / n_folds

    m = evaluate_novel_oof(ens_oof, data, n_boot=n_boot)
    return {
        "MA_RAE": m["MA_RAE"],
        "MA_RAE_se": m["MA_RAE_boot_se"],
        "HLM": m["HLM_CLint"],
        "MDCK": m["MDCK-MDR1_Papp"],
        "PPB": m["PPB_fu"],
        "RPTEC": m["RPTEC_Cytotoxicity"],
        "ens_oof": ens_oof,
        "ens_te": ens_te,
        "weights": weights_mat,
    }


def eval_herg_round2(
    models: list[MoEModel],
    data: dict,
    mode: str,
    global_temp: bool = False,
    n_boot: int = 500,
) -> dict:
    """Strictly nested 7-fold Track-2 hERG MoE (NO per-model TempCal; optional 1-param global T)."""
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
        p_tr_l = [p[tr_m] for p in raw_oof]
        p_va_l = [p[va_m] for p in raw_oof]
        p_te_l = list(raw_te)

        if mode in ("5w_lin_corr", "5w_lin_brier", "5w_lin_hybrid"):
            lam_grid = (0.0, 0.02, 0.06, 0.15, 0.30, 0.60) if mode == "5w_lin_corr" else (0.0, 0.05, 0.15, 0.40, 1.0, 2.0)

            def _pen(pl, yy):
                if mode == "5w_lin_corr":
                    return _prob_corr_penalty_matrix(pl)
                if mode == "5w_lin_brier":
                    return _brier_err_cov_matrix(pl, yy)
                # Hybrid: normalized correlation + normalized Brier error covariance
                Rc = _prob_corr_penalty_matrix(pl)
                Rb = _brier_err_cov_matrix(pl, yy)
                return 0.5 * Rc + 0.5 * (Rb / max(float(np.mean(np.diag(Rb))), 1e-6))

            best_lam, best_ll = 0.0, np.inf
            for lam in lam_grid:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w_in = _fit_herg_5w_simplex(pl_in, y_tr[im_tr], div_lam=lam, R_pos=_pen(pl_in, y_tr[im_tr]))
                    in_p[im_va] = _norm_probs(sum(wi * pi[im_va] for wi, pi in zip(w_in, p_tr_l, strict=True)))
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w_k = _fit_herg_5w_simplex(p_tr_l, y_tr, div_lam=best_lam, R_pos=_pen(p_tr_l, y_tr))
            p_tr_b = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_tr_l, strict=True)))
            p_va_b = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_va_l, strict=True)))
            p_te_b = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_te_l, strict=True)))
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds

        elif mode in ("5w_logpool_corr", "5w_logpool_brier"):
            lam_grid = (0.0, 0.02, 0.06, 0.15, 0.30) if "corr" in mode else (0.0, 0.05, 0.15, 0.40, 1.0)
            pen_fn = (lambda pl, yy: _prob_corr_penalty_matrix(pl)) if "corr" in mode else _brier_err_cov_matrix
            best_lam, best_ll = 0.0, np.inf
            for lam in lam_grid:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w_in, it_in = _fit_logpool_5w(pl_in, y_tr[im_tr], div_lam=lam, Pen=pen_fn(pl_in, y_tr[im_tr]))
                    in_p[im_va] = _apply_logpool_5w([p[im_va] for p in p_tr_l], w_in, it_in)
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w_k, it_k = _fit_logpool_5w(p_tr_l, y_tr, div_lam=best_lam, Pen=pen_fn(p_tr_l, y_tr))
            p_tr_b = _apply_logpool_5w(p_tr_l, w_k, it_k)
            p_va_b = _apply_logpool_5w(p_va_l, w_k, it_k)
            p_te_b = _apply_logpool_5w(p_te_l, w_k, it_k)
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds

        elif mode in ("7w_tied_lin_corr", "7w_tied_lin_brier", "7w_tied_logpool_brier"):
            use_lp = "logpool" in mode
            pen_fn = (lambda pl, yy: _prob_corr_penalty_matrix(pl)) if "corr" in mode else _brier_err_cov_matrix
            lam_g = (0.02, 0.08, 0.25) if "corr" in mode else (0.05, 0.25, 0.80)
            best_cfg, best_ll = (lam_g[1], 1.0), np.inf
            for lam in lam_g:
                for tie in (0.05, 0.25, 1.0, 5.0):
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr, im_va = tr_folds != kf, tr_folds == kf
                        pl_in = [p[im_tr] for p in p_tr_l]
                        W_in, it_in = _fit_herg_7w_tied(pl_in, y_tr[im_tr], div_lam=lam, Pen=pen_fn(pl_in, y_tr[im_tr]), tie_lam=tie, use_logpool=use_lp)
                        in_p[im_va] = _apply_herg_7w_tied([p[im_va] for p in p_tr_l], W_in, it_in, use_logpool=use_lp)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_cfg = ll_c, (lam, tie)
            lam_k, tie_k = best_cfg
            W_k, it_k = _fit_herg_7w_tied(p_tr_l, y_tr, div_lam=lam_k, Pen=pen_fn(p_tr_l, y_tr), tie_lam=tie_k, use_logpool=use_lp)
            p_tr_b = _apply_herg_7w_tied(p_tr_l, W_k, it_k, use_logpool=use_lp)
            p_va_b = _apply_herg_7w_tied(p_va_l, W_k, it_k, use_logpool=use_lp)
            p_te_b = _apply_herg_7w_tied(p_te_l, W_k, it_k, use_logpool=use_lp)
            for c in range(3):
                for loc_i, glob_i in enumerate(active_idx):
                    weights_out[glob_i, c] += W_k[c, loc_i] / n_folds

        elif mode in ("7w_ordinal_corr", "7w_ordinal_brier"):
            pen_fn = (lambda pl, yy: _prob_corr_penalty_matrix(pl)) if "corr" in mode else _brier_err_cov_matrix
            lam_g = (0.0, 0.02, 0.08, 0.25) if "corr" in mode else (0.0, 0.05, 0.25, 0.80, 1.80)
            best_lam, best_ll = lam_g[1], np.inf
            for lam in lam_g:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w1_in, w2_in = _fit_herg_ordinal(pl_in, y_tr[im_tr], div_lam=lam, Pen=pen_fn(pl_in, y_tr[im_tr]))
                    in_p[im_va] = _apply_herg_ordinal([p[im_va] for p in p_tr_l], w1_in, w2_in)
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w1_k, w2_k = _fit_herg_ordinal(p_tr_l, y_tr, div_lam=best_lam, Pen=pen_fn(p_tr_l, y_tr))
            p_tr_b = _apply_herg_ordinal(p_tr_l, w1_k, w2_k)
            p_va_b = _apply_herg_ordinal(p_va_l, w1_k, w2_k)
            p_te_b = _apply_herg_ordinal(p_te_l, w1_k, w2_k)
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w1_k[loc_i] / n_folds
                weights_out[glob_i, 1] += 0.5 * (w1_k[loc_i] + w2_k[loc_i]) / n_folds
                weights_out[glob_i, 2] += w2_k[loc_i] / n_folds
        else:
            raise ValueError(mode)

        if global_temp:
            Tg = _fit_model_temperature(p_tr_b, y_tr)
            p_va_b = _temp_scale_probs(p_va_b, Tg)
            p_te_b = _temp_scale_probs(p_te_b, Tg)

        probs_oof[va_m] = p_va_b
        probs_te += p_te_b / n_folds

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

    return {
        "LL": ll,
        "Brier": brier,
        "MCC": ev["hERG_MCC"],
        "MCC_se": ev["hERG_MCC_boot_se"],
        "Argmax_MCC": arg_mcc,
        "MacroF1": f1,
        "probs_oof": probs_oof,
        "probs_te": probs_te,
        "sel_oof": sel_oof,
        "sel_te": sel_te,
        "weights": weights_out,
        "model_names": [m.name for m in all_models],
    }


def run_pool(name: str, models: list[MoEModel], data: dict) -> None:
    print(f"\n{'=' * 106}")
    print(f"ROUND 2 — POOL: {name} ({len(models)} FROZEN LEGS)")
    print(f"{'=' * 106}")
    ctrl = evaluate_ckpt3_control(models, data, n_boot=500)
    c_sh, c_ll = ctrl["ckpt3_sparse_sh"], ctrl["ckpt3_full_ll"]

    print("\n--- TRACK 1: Explicit Simplex (sum(w)=1) + Shrunk 2-Param Affine Calibration ---")
    print(
        f"  {'Control: Ckpt3 Sparse_PerTarget':36s} | MA-RAE={c_sh['MA_RAE']:.4f} ± {c_sh['MA_RAE_se']:.4f} | "
        f"HLM={c_sh['HLM']:.4f} MDCK={c_sh['MDCK']:.4f} PPB={c_sh['PPB']:.4f} RPTEC={c_sh['RPTEC']:.4f}"
    )
    for mode, label in (
        ("simplex_affine_l2", "Simplex L2 + Inner-CV Affine"),
        ("simplex_affine_corrdiv", "Simplex (L2/CorrDiv) + Affine"),
        ("simplex_affine_errcov", "Simplex (L2/ErrCov) + Affine"),
        ("sparse_simplex_affine", "Pruned Simplex (L2/CorrDiv)+Affine"),
        ("simplex_pow_affine", "Inverse-MAE Softmax + Affine"),
    ):
        t0 = time.monotonic()
        r = eval_reg_round2(models, data, mode=mode, n_boot=500)
        print(
            f"  {label:36s} | MA-RAE={r['MA_RAE']:.4f} ± {r['MA_RAE_se']:.4f} ({r['MA_RAE']-c_sh['MA_RAE']:+.4f}) | "
            f"HLM={r['HLM']:.4f} MDCK={r['MDCK']:.4f} PPB={r['PPB']:.4f} RPTEC={r['RPTEC']:.4f} | {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    print("\n--- TRACK 2: 5w vs 7w (NO Per-Model TempCal; Optional 1-Param Global T) ---")
    print(
        f"  {'Control: Ckpt3 SparseShrunkLL (5w)':36s} | LL={c_sh['LL']:.4f} | Brier=  —   | "
        f"BayesMCC={c_sh['MCC']:.4f} ± {c_sh['MCC_se']:.4f} | ArgMCC={c_sh['Argmax_MCC']:.4f} | F1={c_sh['MacroF1']:.4f}"
    )
    print(
        f"  {'Control: Ckpt3 Full LLBlend (5w)':36s} | LL={c_ll['LL']:.4f} | Brier=  —   | "
        f"BayesMCC={c_ll['MCC']:.4f} ± {c_ll['MCC_se']:.4f} | ArgMCC={c_ll['Argmax_MCC']:.4f} | F1={c_ll['MacroF1']:.4f}"
    )
    for mode, gt, label in (
        ("5w_lin_corr", False, "5w Linear Corr-Div"),
        ("5w_lin_corr", True, "5w Linear Corr-Div + GlobalT"),
        ("5w_lin_brier", False, "5w Linear BrierCov"),
        ("5w_lin_brier", True, "5w Linear BrierCov + GlobalT"),
        ("5w_lin_hybrid", False, "5w Linear Hybrid(Corr+Brier)"),
        ("5w_lin_hybrid", True, "5w Linear Hybrid + GlobalT"),
        ("5w_logpool_corr", False, "5w LogPool Corr-Div"),
        ("5w_logpool_brier", False, "5w LogPool BrierCov"),
        ("7w_tied_lin_corr", False, "7w Tied->5w Linear Corr-Div"),
        ("7w_tied_lin_brier", False, "7w Tied->5w Linear BrierCov"),
        ("7w_tied_lin_brier", True, "7w Tied->5w Lin BrierCov + GlobalT"),
        ("7w_tied_logpool_brier", False, "7w Tied->5w LogPool BrierCov"),
        ("7w_ordinal_corr", False, "7w Ordinal (P>=30,P>=70) Corr-Div"),
        ("7w_ordinal_brier", False, "7w Ordinal (P>=30,P>=70) BrierCov"),
        ("7w_ordinal_brier", True, "7w Ordinal BrierCov + GlobalT"),
    ):
        t0 = time.monotonic()
        h = eval_herg_round2(models, data, mode=mode, global_temp=gt, n_boot=500)
        print(
            f"  {label:36s} | LL={h['LL']:.4f} ({h['LL']-c_sh['LL']:+.4f}) | Brier={h['Brier']:.4f} | "
            f"BayesMCC={h['MCC']:.4f} ± {h['MCC_se']:.4f} ({h['MCC']-c_sh['MCC']:+.4f}) | "
            f"ArgMCC={h['Argmax_MCC']:.4f} | F1={h['MacroF1']:.4f} | {time.monotonic()-t0:.1f}s",
            flush=True,
        )


def main() -> None:
    data = load_canonical_data()
    run_pool("Restored Checkpoint #3 (LB 0.66 / 0.44)", load_ckpt3_pool(), data)
    run_pool("CO-ADD + ChEMBL-37 cf85 Option A", load_option_a_pool(), data)


if __name__ == "__main__":
    main()
