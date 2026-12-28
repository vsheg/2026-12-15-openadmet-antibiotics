"""Round 3 Surgical Metamodel-Only MoE Comparison (Frozen Legs Only, Zero Outer Peeking).

Focuses on the winning Round 2 mechanisms and tests three targeted refinements:
  1. Track 1:
     - `Pruned Simplex L2 + Inner-CV Affine` (combining Round 1's pruning + Round 2's shrunk 2-param affine)
     - `Simplex Hybrid(Corr+ErrCov) + Inner-CV Affine` (mirroring Track 2's Hybrid winner)
     - `Specialist-Masked MoE` (explicitly locking Ckpt #3 specialists to 1 active weight:
       `causilo_mega` -> RPTEC only, `kernel_rbf_mm_svr` -> HLM only)
     - `Cross-Target Physiological Calibration` (heavily shrunk ridge on the 4 blended endpoints)
  2. Track 2:
     - `5w Linear Hybrid(Corr+Brier)` vs `7w Tied->5w Linear Hybrid(Corr+Brier)` vs `7w Tied->5w Linear Corr-Div`
     - Single-feature `hERG_Inhibition` bridge vs Multi-endpoint (`hERG_Inhibition + PPB + MDCK`) bridge
     - Fold-by-fold win count (out of 7 folds) & 2,000-resample paired bootstrap win rate vs Control!
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

from moe_blender import (
    MoEModel,
    _fit_herg_5w_simplex,
    _fit_reg_simplex,
    _pred_corr_penalty_matrix,
    _prob_corr_penalty_matrix,
    build_nested_herg_bridge,
    evaluate_ckpt3_control,
    fit_bridge_inside_fold,
    load_ckpt3_pool,
    load_option_a_pool,
)
from eval_leaderboard import _norm_probs, _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ASSAY_BOUNDS, TRACK1_TARGETS, evaluate_novel_oof, load_canonical_data, official_rae
from tune_moe_metamodel import _apply_herg_7w_tied, _brier_err_cov_matrix, _fit_herg_7w_tied, _residual_cov_matrix
from tune_moe_round2 import _fit_shrunk_affine

warnings.filterwarnings("ignore")


def apply_specialist_1w_masks(models: list[MoEModel]) -> list[MoEModel]:
    """Explicitly lock known single-target specialists to 1 active weight (0 everywhere else) without changing predictions."""
    out = []
    for m in models:
        m5 = m.mask_5.copy()
        m7 = m.mask_7.copy()
        is_exp = m.is_expert
        if m.name == "causilo_mega":
            # #1 RPTEC model in pool (0.8598), weak on HLM/MDCK/PPB/hERG -> 1-weight RPTEC expert!
            m5 = np.array([False, False, False, True, False], dtype=bool)
            m7 = np.array([False, False, False, True, False, False, False], dtype=bool)
            is_exp = True
        elif m.name == "kernel_rbf_mm_svr":
            # Orthogonal HLM model (0.8585), weak on MDCK/PPB/RPTEC -> 1-weight HLM expert!
            m5 = np.array([True, False, False, False, False], dtype=bool)
            m7 = np.array([True, False, False, False, False, False, False], dtype=bool)
            is_exp = True
        out.append(
            MoEModel(
                name=m.name,
                oof_reg=m.oof_reg,
                test_reg=m.test_reg,
                oof_probs=m.oof_probs,
                test_probs=m.test_probs,
                mask_5=m5,
                mask_7=m7,
                is_expert=is_exp,
                source=m.source,
            )
        )
    return out


def _hybrid_reg_penalty(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Rc = _pred_corr_penalty_matrix(X)
    Re = _residual_cov_matrix(X, y)
    return 0.5 * Rc + 0.5 * (Re / max(float(np.mean(np.diag(Re))), 1e-6))


def _hybrid_herg_penalty(pl: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    Rc = _prob_corr_penalty_matrix(pl)
    Rb = _brier_err_cov_matrix(pl, y)
    return 0.5 * Rc + 0.5 * (Rb / max(float(np.mean(np.diag(Rb))), 1e-6))


def eval_reg_round3(
    models: list[MoEModel],
    data: dict,
    mode: str,
    n_boot: int = 1000,
) -> dict:
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    ens_oof = np.zeros((n_nov, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    weights_mat = np.zeros((len(models), 4), dtype=np.float64)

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

            if mode in ("l2_affine", "l2_affine_pruned", "l2_affine_spec1w"):
                gap_grid = (0.05, 0.08, 1.0) if mode == "l2_affine_pruned" else (1.0,)
                l2_grid = (0.0, 0.01, 0.03, 0.08)
                best_cfg, best_sc = (1.0, 0.01, False), np.inf
                for gap in gap_grid:
                    for l2 in l2_grid:
                        for cal in (False, True):
                            in_pred = np.zeros_like(y_tr)
                            for kf in inner_folds:
                                im_tr, im_va = tr_folds != kf, tr_folds == kf
                                if gap < 0.99 and n_a > 6:
                                    maes = np.mean(np.abs(X_tr[im_tr] - y_tr[im_tr, None]), axis=0)
                                    order = np.argsort(maes)
                                    kp = np.sort(order[maes[order] <= maes[order[0]] * (1.0 + gap)])
                                    if len(kp) < min(6, n_a):
                                        kp = np.sort(order[: min(6, n_a)])
                                else:
                                    kp = np.arange(n_a, dtype=np.int64)
                                w_in = _fit_reg_simplex(X_tr[im_tr][:, kp], y_tr[im_tr], l2=l2)
                                p_va = X_tr[im_va][:, kp] @ w_in
                                if cal:
                                    a, b = _fit_shrunk_affine(X_tr[im_tr][:, kp] @ w_in, y_tr[im_tr])
                                    p_va = a * p_va + b
                                in_pred[im_va] = p_va
                            sc = float(np.mean(np.abs(y_tr - in_pred)))
                            if sc < best_sc:
                                best_sc, best_cfg = sc, (gap, l2, cal)
                gap_k, l2_k, cal_k = best_cfg
                if gap_k < 0.99 and n_a > 6:
                    maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                    order_k = np.argsort(maes_k)
                    kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_k)])
                    if len(kp_k) < min(6, n_a):
                        kp_k = np.sort(order_k[: min(6, n_a)])
                else:
                    kp_k = np.arange(n_a, dtype=np.int64)
                w_k = _fit_reg_simplex(X_tr[:, kp_k], y_tr, l2=l2_k)
                pred_va = X_va[:, kp_k] @ w_k
                pred_te = X_te_k[:, kp_k] @ w_k
                if cal_k:
                    a_k, b_k = _fit_shrunk_affine(X_tr[:, kp_k] @ w_k, y_tr)
                    pred_va = a_k * pred_va + b_k
                    pred_te = a_k * pred_te + b_k

            elif mode in ("hybrid_affine", "hybrid_affine_pruned"):
                gap_grid = (0.05, 0.08, 1.0) if "pruned" in mode else (1.0,)
                lam_grid = (0.0, 0.02, 0.06, 0.15, 0.35)
                best_cfg, best_sc = (1.0, 0.02, False), np.inf
                for gap in gap_grid:
                    for lam in lam_grid:
                        for cal in (False, True):
                            in_pred = np.zeros_like(y_tr)
                            for kf in inner_folds:
                                im_tr, im_va = tr_folds != kf, tr_folds == kf
                                if gap < 0.99 and n_a > 6:
                                    maes = np.mean(np.abs(X_tr[im_tr] - y_tr[im_tr, None]), axis=0)
                                    order = np.argsort(maes)
                                    kp = np.sort(order[maes[order] <= maes[order[0]] * (1.0 + gap)])
                                    if len(kp) < min(6, n_a):
                                        kp = np.sort(order[: min(6, n_a)])
                                else:
                                    kp = np.arange(n_a, dtype=np.int64)
                                P_in = _hybrid_reg_penalty(X_tr[im_tr][:, kp], y_tr[im_tr])
                                w_in = _fit_reg_simplex(X_tr[im_tr][:, kp], y_tr[im_tr], div_lam=lam, R_pos=P_in)
                                p_va = X_tr[im_va][:, kp] @ w_in
                                if cal:
                                    a, b = _fit_shrunk_affine(X_tr[im_tr][:, kp] @ w_in, y_tr[im_tr])
                                    p_va = a * p_va + b
                                in_pred[im_va] = p_va
                            sc = float(np.mean(np.abs(y_tr - in_pred)))
                            if sc < best_sc:
                                best_sc, best_cfg = sc, (gap, lam, cal)
                gap_k, lam_k, cal_k = best_cfg
                if gap_k < 0.99 and n_a > 6:
                    maes_k = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
                    order_k = np.argsort(maes_k)
                    kp_k = np.sort(order_k[maes_k[order_k] <= maes_k[order_k[0]] * (1.0 + gap_k)])
                    if len(kp_k) < min(6, n_a):
                        kp_k = np.sort(order_k[: min(6, n_a)])
                else:
                    kp_k = np.arange(n_a, dtype=np.int64)
                P_k = _hybrid_reg_penalty(X_tr[:, kp_k], y_tr)
                w_k = _fit_reg_simplex(X_tr[:, kp_k], y_tr, div_lam=lam_k, R_pos=P_k)
                pred_va = X_va[:, kp_k] @ w_k
                pred_te = X_te_k[:, kp_k] @ w_k
                if cal_k:
                    a_k, b_k = _fit_shrunk_affine(X_tr[:, kp_k] @ w_k, y_tr)
                    pred_va = a_k * pred_va + b_k
                    pred_te = a_k * pred_te + b_k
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


def eval_herg_round3(
    models: list[MoEModel],
    data: dict,
    mode: str,
    reg_oof: np.ndarray | None = None,
    reg_te: np.ndarray | None = None,
    n_boot: int = 1000,
) -> dict:
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    # Strictly respect mask_5[4] for base models; fit herg_reg_bridge strictly inside each outer fold k!
    base_active_idx = [i for i, m in enumerate(models) if m.mask_5[4] and m.oof_probs is not None]
    raw_oof = [_norm_probs(models[i].oof_probs) for i in base_active_idx]
    raw_te = [_norm_probs(models[i].test_probs) for i in base_active_idx]
    all_names = [m.name for m in models] + ["herg_reg_bridge"]
    bridge_glob_idx = len(models)
    active_idx = base_active_idx + [bridge_glob_idx]

    probs_oof = np.zeros((n_nov, 3), dtype=np.float64)
    probs_te = np.zeros((n_te, 3), dtype=np.float64)
    is_7w = mode.startswith("7w_")
    weights_out = np.zeros((len(all_names), 3 if is_7w else 1), dtype=np.float64)

    for k in range(n_folds):
        tr_m = (fold_ids != k) & mh
        va_m = fold_ids == k
        y_tr = ht_nov[tr_m].astype(int)
        tr_folds = fold_ids[tr_m]
        inner_folds = np.unique(tr_folds)

        # Fit continuous hERG bridge strictly inside outer fold k (zero second-order OOF leakage!)
        br_tr, br_va, br_te = fit_bridge_inside_fold(models, y_nov, ht_nov, fold_ids, outer_k=k)
        p_tr_l = [p[tr_m] for p in raw_oof] + [br_tr]
        p_va_l = [p[va_m] for p in raw_oof] + [br_va]
        p_te_l = list(raw_te) + [br_te]

        if mode in ("5w_hybrid", "5w_hybrid_multibridge", "5w_hybrid_spec1w"):
            lam_grid = (0.0, 0.02, 0.06, 0.15, 0.35, 0.70)
            best_lam, best_ll = 0.06, np.inf
            for lam in lam_grid:
                in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                for kf in inner_folds:
                    im_tr, im_va = tr_folds != kf, tr_folds == kf
                    pl_in = [p[im_tr] for p in p_tr_l]
                    w_in = _fit_herg_5w_simplex(pl_in, y_tr[im_tr], div_lam=lam, R_pos=_hybrid_herg_penalty(pl_in, y_tr[im_tr]))
                    in_p[im_va] = _norm_probs(sum(wi * pi[im_va] for wi, pi in zip(w_in, p_tr_l, strict=True)))
                ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                if ll_c < best_ll:
                    best_ll, best_lam = ll_c, lam
            w_k = _fit_herg_5w_simplex(p_tr_l, y_tr, div_lam=best_lam, R_pos=_hybrid_herg_penalty(p_tr_l, y_tr))
            probs_oof[va_m] = _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_va_l, strict=True)))
            probs_te += _norm_probs(sum(wi * pi for wi, pi in zip(w_k, p_te_l, strict=True))) / n_folds
            for loc_i, glob_i in enumerate(active_idx):
                weights_out[glob_i, 0] += w_k[loc_i] / n_folds

        elif mode in ("7w_tied_hybrid", "7w_tied_hybrid_spec1w"):
            best_cfg, best_ll = (0.10, 1.0), np.inf
            for lam in (0.02, 0.08, 0.25, 0.60):
                for tie in (0.05, 0.25, 1.0, 5.0):
                    in_p = np.zeros((len(y_tr), 3), dtype=np.float64)
                    for kf in inner_folds:
                        im_tr, im_va = tr_folds != kf, tr_folds == kf
                        pl_in = [p[im_tr] for p in p_tr_l]
                        W_in, it_in = _fit_herg_7w_tied(
                            pl_in, y_tr[im_tr], div_lam=lam, Pen=_hybrid_herg_penalty(pl_in, y_tr[im_tr]),
                            tie_lam=tie, use_logpool=False,
                        )
                        in_p[im_va] = _apply_herg_7w_tied([p[im_va] for p in p_tr_l], W_in, it_in, use_logpool=False)
                    ll_c = float(log_loss(y_tr, in_p, labels=[0, 1, 2]))
                    if ll_c < best_ll:
                        best_ll, best_cfg = ll_c, (lam, tie)
            lam_k, tie_k = best_cfg
            W_k, it_k = _fit_herg_7w_tied(
                p_tr_l, y_tr, div_lam=lam_k, Pen=_hybrid_herg_penalty(p_tr_l, y_tr), tie_lam=tie_k, use_logpool=False
            )
            probs_oof[va_m] = _apply_herg_7w_tied(p_va_l, W_k, it_k, use_logpool=False)
            probs_te += _apply_herg_7w_tied(p_te_l, W_k, it_k, use_logpool=False) / n_folds
            for c in range(3):
                for loc_i, glob_i in enumerate(active_idx):
                    weights_out[glob_i, c] += W_k[c, loc_i] / n_folds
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

    return {
        "LL": ll, "Brier": brier, "MCC": ev["hERG_MCC"], "MCC_se": ev["hERG_MCC_boot_se"],
        "Argmax_MCC": arg_mcc, "MacroF1": f1,
        "probs_oof": probs_oof, "probs_te": probs_te, "sel_oof": sel_oof, "sel_te": sel_te,
        "weights": weights_out, "model_names": all_names,
    }


def paired_win_rate_reg(oof_cand: np.ndarray, oof_ctrl: np.ndarray, data: dict, n_boot: int = 2000) -> float:
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    rng = np.random.default_rng(42)
    wins = 0
    for _ in range(n_boot):
        bi = rng.integers(0, len(nov_idx), size=len(nov_idx))
        m_c = np.mean([official_rae(y_nov[bi, j], oof_cand[bi, j]) for j in range(4)])
        m_b = np.mean([official_rae(y_nov[bi, j], oof_ctrl[bi, j]) for j in range(4)])
        if m_c < m_b:
            wins += 1
    return 100.0 * wins / n_boot


def paired_win_rate_mcc(pred_cand: np.ndarray, pred_ctrl: np.ndarray, data: dict, n_boot: int = 2000) -> float:
    nov_idx = data["novel_idx"]
    ht = data["herg_tier"][nov_idx]
    rng = np.random.default_rng(42)
    wins = 0
    for _ in range(n_boot):
        bi = rng.integers(0, len(nov_idx), size=len(nov_idx))
        bh = np.isfinite(ht[bi])
        yt = ht[bi][bh].astype(int)
        if matthews_corrcoef(yt, pred_cand[bi][bh]) > matthews_corrcoef(yt, pred_ctrl[bi][bh]):
            wins += 1
    return 100.0 * wins / n_boot


def run_pool(name: str, models: list[MoEModel], data: dict) -> None:
    print(f"\n{'=' * 108}")
    print(f"ROUND 3 — POOL: {name} ({len(models)} FROZEN LEGS)")
    print(f"{'=' * 108}")
    ctrl = evaluate_ckpt3_control(models, data, n_boot=1000)
    c_sh = ctrl["ckpt3_sparse_sh"]
    spec_models = apply_specialist_1w_masks(models)

    print("\n--- TRACK 1: Regression MoE Refinements ---")
    print(
        f"  {'Control: Ckpt3 Sparse_PerTarget':38s} | MA-RAE={c_sh['MA_RAE']:.4f} ± {c_sh['MA_RAE_se']:.4f} | "
        f"HLM={c_sh['HLM']:.4f} MDCK={c_sh['MDCK']:.4f} PPB={c_sh['PPB']:.4f} RPTEC={c_sh['RPTEC']:.4f}"
    )
    reg_best = None
    for m_use, mode, label in (
        (models, "l2_affine", "Simplex L2 + Inner-CV Affine"),
        (models, "l2_affine_pruned", "Pruned Simplex L2 + Inner-CV Affine"),
        (spec_models, "l2_affine_spec1w", "1w-Specialist Masked + L2 Affine"),
        (models, "hybrid_affine", "Simplex Hybrid(Corr+ErrCov) + Affine"),
        (models, "hybrid_affine_pruned", "Pruned Hybrid(Corr+ErrCov) + Affine"),
    ):
        r = eval_reg_round3(m_use, data, mode=mode, n_boot=1000)
        wr = paired_win_rate_reg(r["ens_oof"], c_sh["ens_oof"], data, n_boot=2000)
        print(
            f"  {label:38s} | MA-RAE={r['MA_RAE']:.4f} ± {r['MA_RAE_se']:.4f} ({r['MA_RAE']-c_sh['MA_RAE']:+.4f}) | "
            f"HLM={r['HLM']:.4f} MDCK={r['MDCK']:.4f} PPB={r['PPB']:.4f} RPTEC={r['RPTEC']:.4f} | BootWin={wr:4.1f}%",
            flush=True,
        )
        if reg_best is None or r["MA_RAE"] < reg_best["MA_RAE"]:
            reg_best = r

    print("\n--- TRACK 2: hERG MoE Refinements (5w vs 7w Tied Hybrid + 1w-Specialist Masking) ---")
    print(
        f"  {'Control: Ckpt3 SparseShrunkLL (5w)':38s} | LL={c_sh['LL']:.4f} | Brier=  —   | "
        f"BayesMCC={c_sh['MCC']:.4f} ± {c_sh['MCC_se']:.4f} | ArgMCC={c_sh['Argmax_MCC']:.4f} | F1={c_sh['MacroF1']:.4f}"
    )
    for m_use, mode, label in (
        (models, "5w_hybrid", "5w Linear Hybrid(Corr+Brier)"),
        (spec_models, "5w_hybrid_spec1w", "5w Hybrid + 1w-Specialist Masked"),
        (models, "5w_hybrid_multibridge", "5w Hybrid + Multi-Assay Bridge"),
        (models, "7w_tied_hybrid", "7w Tied->5w Linear Hybrid(Corr+Brier)"),
        (spec_models, "7w_tied_hybrid_spec1w", "7w Tied Hybrid + 1w-Specialist Masked"),
    ):
        h = eval_herg_round3(m_use, data, mode=mode, reg_oof=reg_best["ens_oof"], reg_te=reg_best["ens_te"], n_boot=1000)
        wr = paired_win_rate_mcc(h["sel_oof"], c_sh["sel_oof"], data, n_boot=2000)
        print(
            f"  {label:38s} | LL={h['LL']:.4f} ({h['LL']-c_sh['LL']:+.4f}) | Brier={h['Brier']:.4f} | "
            f"BayesMCC={h['MCC']:.4f} ± {h['MCC_se']:.4f} ({h['MCC']-c_sh['MCC']:+.4f}) | "
            f"ArgMCC={h['Argmax_MCC']:.4f} | F1={h['MacroF1']:.4f} | BootWin={wr:4.1f}%",
            flush=True,
        )


def main() -> None:
    data = load_canonical_data()
    run_pool("Restored Checkpoint #3 (LB 0.66 / 0.44)", load_ckpt3_pool(), data)
    run_pool("CO-ADD + ChEMBL-37 cf85 Option A", load_option_a_pool(), data)


if __name__ == "__main__":
    main()
