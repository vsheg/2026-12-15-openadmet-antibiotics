"""Strictly Nested 5-Fold Non-Linear Level-2 Meta-Stacker Benchmark on `C2_UPGMA_d68_Full5F` (`5,207` rows/fold!).

Tests whether non-linear tabular meta-aggregation (Shallow L1-LightGBM, Causilo 1.5, Kumo-Large, and 50/50 Hybrids)
beats Linear `TwinGrouped` Simplex on `Test-IW` with paired cluster-bootstrap `Z >= 2.0`, using BOTH:
1. `preds_only`: Base model OOF predictions (with strictly inside-fold TL-1p on HLM)
2. `preds_plus_regime`: Base OOF predictions + cross-target OOF predictions + low-dim regime context
   (`nn_tc`, `MW`, `LogP`, `TPSA`, `HBD`, `f_cation`, `f_zwitter`, `boltz2_cyp_min`, `boltz2_herg_aff`)!
"""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import LOG10_TARGETS, MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from eval_and_build_upgma5f import (
    _group_causilo_kumo_twins,
    fit_nested_upgma5f_ensemble,
    fit_nested_upgma5f_track2,
)
from eval_leaderboard import _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, ASSAY_BOUNDS, CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from src.submission import save_and_verify_submissions
from train_causilo_kumo_v2 import _predict_kumo_n
from train_new_tfms import _predict_causilo
from upgma5f_utils import (
    PREDS_UPGMA_DIR,
    evaluate_upgma5f_triple,
    format_triple_line,
    load_upgma5f_data,
    paired_cluster_bootstrap_z,
)

warnings.filterwarnings("ignore")


def _build_regime_context(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Low-dim fold-independent physicochemical + co-folding regime descriptors (ZERO labels!)."""
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    n_tr = len(data["train_ids"])
    # Compact physical + pH7.4 microspecies + bRo5 excess + 3D Boltz-2 regime cues (ZERO labels!)
    dom2 = feats.get("adme_domain_v2", feats["adme_domain"][:, :12])
    b2_all = feats.get("boltz2_scores_all")
    parts = [dom2[:, [0, 1, 2, 3, 4, 8, 9, 17, 19, 20, 21]]] if dom2.shape[1] >= 22 else [dom2[:, :6]]
    if b2_all is not None:
        parts.append(b2_all[:, -6:])
    R = np.hstack(parts).astype(np.float32)
    R = np.where(np.isfinite(R), R, np.nan)
    return R[:n_tr], R[n_tr:]


def _prepare_nested_hlm_tl1p(g_oof: np.ndarray, g_te: np.ndarray, data: dict):
    """Apply strictly inside-fold TL-1p to each pillar's HLM predictions for every fold k."""
    y_eval = data["y_eval"]
    fold_ids = data["fold_of_row"]
    iw = data["test_iw"]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_m = g_oof.shape[1]
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]
    per_fold = []
    for k in range(n_folds):
        tr_m = (fold_ids != k) & np.isfinite(y_eval[:, 0])
        va_m = fold_ids == k
        xo_tr = np.zeros((len(y_eval), n_m), dtype=np.float32)
        xt_k = np.zeros((len(g_te), n_m), dtype=np.float32)
        for mi in range(n_m):
            w_tr = iw[tr_m]
            res = minimize_scalar(
                lambda b: float(np.sum(w_tr * np.abs(y_eval[tr_m, 0] - _tl1p_transform(g_oof[tr_m, mi, 0], b, lo_hlm, hi_hlm)))),
                bounds=(0.05, 2.5), method="bounded",
            )
            bk = float(res.x)
            xo_tr[:, mi] = _tl1p_transform(g_oof[:, mi, 0], bk, lo_hlm, hi_hlm).astype(np.float32)
            xt_k[:, mi] = _tl1p_transform(g_te[:, mi, 0], bk, lo_hlm, hi_hlm).astype(np.float32)
        per_fold.append((xo_tr, xt_k))
    return per_fold


def _meta_design(g_oof: np.ndarray, g_te: np.ndarray, hlm_k, R_tr, R_te, j: int, mode: str):
    """Build fold-k L2 meta features for target j."""
    xo_j = hlm_k[0] if j == 0 else g_oof[:, :, j]
    xt_j = hlm_k[1] if j == 0 else g_te[:, :, j]
    if mode == "preds_only":
        # Own-target pillar preds + cross-pillar median & IQR dispersion!
        o_med = np.median(xo_j, axis=1, keepdims=True)
        o_iqr = np.percentile(xo_j, 75, axis=1, keepdims=True) - np.percentile(xo_j, 25, axis=1, keepdims=True)
        t_med = np.median(xt_j, axis=1, keepdims=True)
        t_iqr = np.percentile(xt_j, 75, axis=1, keepdims=True) - np.percentile(xt_j, 25, axis=1, keepdims=True)
        return np.hstack([xo_j, o_med, o_iqr]).astype(np.float32), np.hstack([xt_j, t_med, t_iqr]).astype(np.float32)
    # preds + cross-target means + regime context
    cross_o = [g_oof[:, :, c].mean(axis=1, keepdims=True) for c in range(5) if c != j]
    cross_t = [g_te[:, :, c].mean(axis=1, keepdims=True) for c in range(5) if c != j]
    o_med = np.median(xo_j, axis=1, keepdims=True)
    o_iqr = np.percentile(xo_j, 75, axis=1, keepdims=True) - np.percentile(xo_j, 25, axis=1, keepdims=True)
    t_med = np.median(xt_j, axis=1, keepdims=True)
    t_iqr = np.percentile(xt_j, 75, axis=1, keepdims=True) - np.percentile(xt_j, 25, axis=1, keepdims=True)
    return (
        np.hstack([xo_j, o_med, o_iqr, *cross_o, R_tr]).astype(np.float32),
        np.hstack([xt_j, t_med, t_iqr, *cross_t, R_te]).astype(np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-best", action="store_true", help="Export best Z>=2.0 gated meta-aggregator (else Linear TwinGrouped)")
    args = ap.parse_args()

    data = load_upgma5f_data()
    files = sorted(PREDS_UPGMA_DIR.glob("*.npz"))
    assert files, f"No models in {PREDS_UPGMA_DIR}"
    names = [p.stem for p in files]
    oof_list, te_list, p_oof_list, p_te_list = [], [], [], []
    for p in files:
        d = np.load(p)
        oof_list.append(d["oof_all"].astype(np.float64))
        te_list.append(d["test_pred"].astype(np.float64))
        if "herg_probs_all" in d and "herg_probs_test" in d:
            p_oof_list.append(d["herg_probs_all"].astype(np.float64))
            p_te_list.append(d["herg_probs_test"].astype(np.float64))

    oof_raw = np.stack(oof_list, axis=1)
    te_raw = np.stack(te_list, axis=1)
    g_names, g_oof, g_te = _group_causilo_kumo_twins(names, oof_raw, te_raw)
    lin_oof, lin_te, _ = fit_nested_upgma5f_ensemble(g_oof, g_te, data, l2=0.005)
    R_tr, R_te = _build_regime_context(data)
    hlm_folds = _prepare_nested_hlm_tl1p(g_oof, g_te, data)

    y_eval = data["y_eval"]
    fold_ids = data["fold_of_row"]
    iw = data["test_iw"]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_tr, n_te = len(y_eval), len(te_raw)

    kumo_cache: dict = {}
    results = {"Linear_TwinGrouped": (lin_oof, lin_te)}

    for mode in ("preds_only", "preds_regime"):
        lgb_o, lgb_t = np.zeros((n_tr, 5)), np.zeros((n_te, 5))
        cau_o, cau_t = np.zeros((n_tr, 5)), np.zeros((n_te, 5))
        kum_o, kum_t = np.zeros((n_tr, 5)), np.zeros((n_te, 5))
        for j in range(5):
            for k in range(n_folds):
                tr_m = (fold_ids != k) & np.isfinite(y_eval[:, j])
                va_m = fold_ids == k
                Xo, Xt = _meta_design(g_oof, g_te, hlm_folds[k], R_tr, R_te, j=j, mode=mode)
                xtr, ytr, wtr = Xo[tr_m], y_eval[tr_m, j], iw[tr_m]
                xva = Xo[va_m]

                # 1. Shallow Regularized L1 LightGBM residual over median (zero extrapolation blowup!)
                ml = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=220, learning_rate=0.025, max_depth=3, num_leaves=7,
                    min_child_samples=60, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                    n_jobs=16, random_state=42 + 13 * k + j, verbose=-1,
                )
                ml.fit(xtr, ytr, sample_weight=wtr)
                pv_l, pt_l = ml.predict(xva), ml.predict(Xt)

                # 2. Causilo 1.5 L2 Meta
                pv_c, pt_c = _predict_causilo(xtr, ytr, xva, Xt, is_clf=False, seed=142 + 13 * k + j)

                # 3. Kumo-Large L2 Meta (16 estimators)
                pv_k, pt_k = _predict_kumo_n(xtr, ytr, xva, Xt, is_clf=False, model_cache=kumo_cache, seed=242 + 13 * k + j, num_estimators=16)

                if j == 3:
                    pv_l, pt_l = np.clip(pv_l, 0.0, 99.0), np.clip(pt_l, 0.0, 99.0)
                    pv_c, pt_c = np.clip(pv_c, 0.0, 99.0), np.clip(pt_c, 0.0, 99.0)
                    pv_k, pt_k = np.clip(pv_k, 0.0, 99.0), np.clip(pt_k, 0.0, 99.0)
                lgb_o[va_m, j] = pv_l; lgb_t[:, j] += pt_l / n_folds
                cau_o[va_m, j] = pv_c; cau_t[:, j] += pt_c / n_folds
                kum_o[va_m, j] = pv_k; kum_t[:, j] += pt_k / n_folds

        tfm_o, tfm_t = 0.5 * (cau_o + kum_o), 0.5 * (cau_t + kum_t)
        results[f"LGB_L1_Meta_{mode}"] = (lgb_o, lgb_t)
        results[f"Causilo_Meta_{mode}"] = (cau_o, cau_t)
        results[f"Kumo_Meta_{mode}"] = (kum_o, kum_t)
        results[f"Hybrid_60Lin_40TFM_{mode}"] = (0.60 * lin_oof + 0.40 * tfm_o, 0.60 * lin_te + 0.40 * tfm_t)
        results[f"Hybrid_50Lin_30TFM_20LGB_{mode}"] = (
            0.50 * lin_oof + 0.30 * tfm_o + 0.20 * lgb_o,
            0.50 * lin_te + 0.30 * tfm_t + 0.20 * lgb_t,
        )

    print(f"\n=== Strictly Nested 5-Fold Non-Linear Meta-Stacker Benchmark ({len(g_names)} pillars, 5,207 rows/fold) ===")
    best_name, best_z, best_oof, best_te = "Linear_TwinGrouped", 0.0, lin_oof, lin_te
    for nm, (oo, te) in results.items():
        tr_m = evaluate_upgma5f_triple(oo, data)
        if nm == "Linear_TwinGrouped":
            print(format_triple_line(nm, tr_m))
        else:
            # Paired cluster-bootstrap: positive d means candidate BEATS Linear_TwinGrouped!
            d_m, se_m, z_m = paired_cluster_bootstrap_z(oo, lin_oof, data, n_boot=300)
            tag = " [PASS Z>=2.0!]" if z_m >= 2.0 else ""
            print(f"{format_triple_line(nm, tr_m)} | vs Lin: d={d_m:+.5f} ± {se_m:.5f} Z={z_m:+.2f}{tag}")
            if z_m >= 2.0 and z_m > best_z:
                best_name, best_z, best_oof, best_te = nm, z_m, oo, te

    if args.export_best:
        print(f"\nSelected Track-1 Meta-Aggregator (Z>=2.0 gate): {best_name} (Z={best_z:+.2f})")
        p_geo_oof, p_geo_te = fit_nested_upgma5f_track2(p_oof_list, p_te_list, best_oof, best_te, data, geometric=True)
        p_lin_oof, p_lin_te = fit_nested_upgma5f_track2(p_oof_list, p_te_list, best_oof, best_te, data, geometric=False)
        ll_g = evaluate_upgma5f_triple(best_oof, data, probs_all=p_geo_oof)["TestIW"]["hERG_LL"]
        ll_l = evaluate_upgma5f_triple(best_oof, data, probs_all=p_lin_oof)["TestIW"]["hERG_LL"]
        p_sel_te = p_geo_te if ll_g <= ll_l else p_lin_te
        sel_te = bayes_expected_mcc_decode(p_sel_te)
        adme_dict = {}
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, best_te[:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(best_te[:, j], 0.0, 99.0)
            adme_dict[col] = vals
        save_and_verify_submissions(EXP_DIR / "submission", adme_dict, sel_te)
        vc = pd.Series(sel_te).value_counts().sort_index()
        print(f"Exported verified CSVs! Track-2={'GeoLL' if ll_g <= ll_l else 'LinLL'} (LL={min(ll_g, ll_l):.4f}), Test%={ {int(k): f'{100*v/len(sel_te):.1f}%' for k, v in vc.items()} }")


if __name__ == "__main__":
    main()
