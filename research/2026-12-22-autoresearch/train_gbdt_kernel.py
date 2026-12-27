"""Diverse GBDT, Kernel (RBF Embedding SVR + Tanimoto SVR), and Smooth hERG_Tier Classifier Zoo on 7-fold pure-novel Butina.

ZERO outer validation peeking: every scaler, SVD, feature selector, and model hyperparameter uses strictly tr_idx_k.
Saves standardized predictions for both Track 1 (5 reg targets) and Track 2 (3-class hERG probabilities) under preds/.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from sklearn.svm import SVR

from eval_utils import (
    ALL_REG_TARGETS,
    CACHE_DIR,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks


def _build_tabular_fold(feats: dict, c6a_k: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    """Compact high-signal tabular view for GBDTs & smooth hERG classifiers (strictly fit on tr_idx)."""
    raw_parts = [
        feats["rdkit_2d"],
        feats["oa_chemeleon_preds"],
        feats["oa_fp_mlp_preds"],
        *( [feats["oa_molformer_preds"]] if "oa_molformer_preds" in feats else [] ),
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
        feats["fp_maccs"],
        c6a_k,
    ]
    X_dense = np.hstack(raw_parts).astype(np.float32)
    X_dense = np.where(np.isfinite(X_dense), X_dense, np.nan)

    svd_tr, svd_va, svd_te = [], [], []
    for bname, nc in (
        ("chemeleon", 64),
        ("oa_chemeleon_emb", 64),
        ("u2_vac_mean_boltz", 64),
        ("u2_dock_all15_cnn", 64),
        ("moljepa_top4", 64),
        ("oa_fp_mlp_emb", 48),
        *( [("oa_molformer_emb", 48)] if "oa_molformer_emb" in feats else [] ),
        ("prolif_res_csr", 64),
    ):
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        src = feats[bname]
        svd_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        svd_va.append(svd.transform(src[va_idx]).astype(np.float32))
        svd_te.append(svd.transform(src[te_idx]).astype(np.float32))

    return (
        np.hstack([X_dense[tr_idx], *svd_tr]),
        np.hstack([X_dense[va_idx], *svd_va]),
        np.hstack([X_dense[te_idx], *svd_te]),
    )


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _build_kernel_emb_fold(feats: dict, c6a_k: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    """Balanced L2-normalized multi-modal kernel representation (each block weighted equally in Euclidean/RBF distance!)."""
    tr_parts, va_parts, te_parts = [], [], []
    emb_blocks = [
        ("chemeleon", 1.1),
        ("oa_chemeleon_emb", 1.2),
        ("oa_fp_mlp_emb", 0.9),
        *( [("oa_molformer_emb", 0.9)] if "oa_molformer_emb" in feats else [] ),
        ("u2_vac_mean_boltz", 1.1),
        ("u2_dock_all15_cnn", 1.0),
        ("moljepa_top4", 1.1),
        ("moljepa_next4", 0.7),
    ]
    for bname, w in emb_blocks:
        sc = RobustScaler()
        x = np.nan_to_num(feats[bname].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xtr = _l2_norm(np.clip(sc.fit_transform(x[tr_idx]), -8.0, 8.0)) * w
        xva = _l2_norm(np.clip(sc.transform(x[va_idx]), -8.0, 8.0)) * w
        xte = _l2_norm(np.clip(sc.transform(x[te_idx]), -8.0, 8.0)) * w
        tr_parts.append(xtr)
        va_parts.append(xva)
        te_parts.append(xte)

    for bname, w in (("rdkit_2d", 1.0), ("oa_preds_all", 1.2), ("dock_phys_all", 0.9), ("c6a", 0.6)):
        x = c6a_k if bname == "c6a" else feats[bname]
        x64 = x.astype(np.float64)
        med = np.nanmedian(x64[tr_idx], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        tr64 = np.where(np.isfinite(x64[tr_idx]), x64[tr_idx], med)
        va64 = np.where(np.isfinite(x64[va_idx]), x64[va_idx], med)
        te64 = np.where(np.isfinite(x64[te_idx]), x64[te_idx], med)
        keep = np.ptp(tr64, axis=0) > 1e-12
        qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
        tr_parts.append(_l2_norm(np.clip(qt.fit_transform(tr64[:, keep]), -5.0, 5.0).astype(np.float32)) * w)
        va_parts.append(_l2_norm(np.clip(qt.transform(va64[:, keep]), -5.0, 5.0).astype(np.float32)) * w)
        te_parts.append(_l2_norm(np.clip(qt.transform(te64[:, keep]), -5.0, 5.0).astype(np.float32)) * w)

    # Fold-fit ProLIF SVD
    svd = TruncatedSVD(n_components=128, random_state=seed)
    tr_s = svd.fit_transform(feats["prolif_res_csr"][tr_idx]).astype(np.float32)
    va_s = svd.transform(feats["prolif_res_csr"][va_idx]).astype(np.float32)
    te_s = svd.transform(feats["prolif_res_csr"][te_idx]).astype(np.float32)
    sc = RobustScaler()
    tr_parts.append(_l2_norm(np.clip(sc.fit_transform(tr_s), -8.0, 8.0)) * 0.7)
    va_parts.append(_l2_norm(np.clip(sc.transform(va_s), -8.0, 8.0)) * 0.7)
    te_parts.append(_l2_norm(np.clip(sc.transform(te_s), -8.0, 8.0)) * 0.7)

    return np.hstack(tr_parts).astype(np.float32), np.hstack(va_parts).astype(np.float32), np.hstack(te_parts).astype(np.float32)


def _tanimoto_gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact generalized Tanimoto (Ruzicka/MinMax or binary Jaccard) kernel between non-negative matrices."""
    dot = A @ B.T
    na = np.sum(A * A, axis=1, keepdims=True)
    nb = np.sum(B * B, axis=1, keepdims=True).T
    return (dot / np.maximum(na + nb - dot, 1e-8)).astype(np.float64)


def _rbf_gram(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """Exact BLAS-accelerated RBF Gram matrix exp(-gamma * ||a - b||^2)."""
    na = np.sum(A * A, axis=1, keepdims=True)
    nb = np.sum(B * B, axis=1, keepdims=True).T
    d2 = np.maximum(na + nb - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * d2).astype(np.float64)


def run_gbdt_and_kernels(data: dict, feats: dict, c6a_fold: np.ndarray, models: list[str]) -> None:
    n_tr = len(data["train_ids"])
    n_te = len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]
    herg_tier = data["herg_tier"]

    rows = []

    # 1. Multi-Modal RBF Kernel SVR (exact BLAS-precomputed RBF Gram matrix — 30x faster!)
    if "kernel_rbf_mm_svr" in models:
        t0 = time.monotonic()
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte = _build_kernel_emb_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
            # Match sklearn gamma='scale' = 1 / (n_features * X.var())
            gamma = float(1.0 / max(xtr.shape[1] * float(xtr.var()), 1e-8))
            K_tr_all = _rbf_gram(xtr, xtr, gamma)
            K_va_all = _rbf_gram(xva, xtr, gamma)
            K_te_all = _rbf_gram(xte, xtr, gamma)
            for j in range(5):
                y_j = y_eval[tr_idx, j]
                m = np.isfinite(y_j)
                med = float(np.median(y_j[m]))
                sc = max(float(np.mean(np.abs(y_j[m] - np.mean(y_j[m])))), 1e-4)
                yz = (y_j[m] - med) / sc
                svr = SVR(kernel="precomputed", C=2.5, epsilon=0.05, cache_size=1000)
                svr.fit(K_tr_all[np.ix_(m, m)], yz)
                oof[va_idx, j] = svr.predict(K_va_all[:, m]) * sc + med
                te_p[:, j] += (svr.predict(K_te_all[:, m]) * sc + med) / n_folds
        m = evaluate_novel_oof(oof[nov_idx], data)
        dt = time.monotonic() - t0
        print(format_metrics_line("kernel_rbf_mm_svr", m, sec=dt), flush=True)
        save_model_preds("kernel_rbf_mm_svr", oof[nov_idx], te_p.astype(np.float32))
        rows.append({"model": "kernel_rbf_mm_svr", **m, "sec": round(dt, 1)})

    # 2. Tanimoto Kernel SVR (pure 2D structural kernel diversity!)
    if "kernel_tanimoto_svr" in models:
        t0 = time.monotonic()
        fp_all = np.hstack([
            (feats["fp_ecfp4"] > 0).astype(np.float32),
            (feats["fp_atompair"] > 0).astype(np.float32),
            feats["fp_maccs"].astype(np.float32),
        ])
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            K_tr_all = _tanimoto_gram(fp_all[tr_idx], fp_all[tr_idx])
            K_va_all = _tanimoto_gram(fp_all[va_idx], fp_all[tr_idx])
            K_te_all = _tanimoto_gram(fp_all[te_idx], fp_all[tr_idx])
            for j in range(5):
                y_j = y_eval[tr_idx, j]
                m = np.isfinite(y_j)
                med = float(np.median(y_j[m]))
                sc = max(float(np.mean(np.abs(y_j[m] - np.mean(y_j[m])))), 1e-4)
                yz = (y_j[m] - med) / sc
                svr = SVR(kernel="precomputed", C=2.0, epsilon=0.05, cache_size=1000)
                svr.fit(K_tr_all[np.ix_(m, m)], yz)
                oof[va_idx, j] = svr.predict(K_va_all[:, m]) * sc + med
                te_p[:, j] += (svr.predict(K_te_all[:, m]) * sc + med) / n_folds
        m = evaluate_novel_oof(oof[nov_idx], data)
        dt = time.monotonic() - t0
        print(format_metrics_line("kernel_tanimoto_svr", m, sec=dt), flush=True)
        save_model_preds("kernel_tanimoto_svr", oof[nov_idx], te_p.astype(np.float32))
        rows.append({"model": "kernel_tanimoto_svr", **m, "sec": round(dt, 1)})

    # Pre-build tabular fold matrices once for all GBDTs & classifiers
    gbdt_models = [x for x in models if x in ("lgbm_l1", "lgbm_xt_l1", "catboost_l1", "xgb_l1")]
    if gbdt_models:
        print("Building 7 fold-pure tabular matrices for GBDTs & smooth hERG classifiers ...", flush=True)
        fold_tabs = []
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            fold_tabs.append(_build_tabular_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k))

        for mname in gbdt_models:
            t0 = time.monotonic()
            oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
            te_p = np.zeros((n_te, 5), dtype=np.float64)
            oof_probs = np.full((n_tr, 3), np.nan, dtype=np.float32)
            te_probs = np.zeros((n_te, 3), dtype=np.float64)

            for k in range(n_folds):
                tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
                va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
                xtr, xva, xte = fold_tabs[k]

                for j in range(5):
                    y_j = y_eval[tr_idx, j]
                    m = np.isfinite(y_j)
                    if mname == "lgbm_l1":
                        reg = lgb.LGBMRegressor(
                            objective="regression_l1", n_estimators=1200, learning_rate=0.025,
                            num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.35, reg_alpha=1.5, reg_lambda=5.0,
                            n_jobs=16, random_state=42 + k, verbose=-1,
                        )
                    elif mname == "lgbm_xt_l1":
                        reg = lgb.LGBMRegressor(
                            objective="regression_l1", extra_trees=True, n_estimators=1400, learning_rate=0.025,
                            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
                            n_jobs=16, random_state=142 + k, verbose=-1,
                        )
                    elif mname == "catboost_l1":
                        reg = CatBoostRegressor(
                            loss_function="MAE", iterations=1800, learning_rate=0.03, depth=6,
                            l2_leaf_reg=8.0, rsm=0.35, subsample=0.8,
                            random_seed=42 + k, thread_count=16, verbose=0,
                        )
                    elif mname == "xgb_l1":
                        reg = xgb.XGBRegressor(
                            objective="reg:absoluteerror", n_estimators=1200, learning_rate=0.025,
                            max_depth=5, min_child_weight=15, subsample=0.8, colsample_bytree=0.3,
                            reg_alpha=1.5, reg_lambda=6.0, tree_method="hist", device="cuda",
                            random_state=42 + k, verbosity=0,
                        )
                    reg.fit(xtr[m], y_j[m])
                    oof[va_idx, j] = reg.predict(xva)
                    te_p[:, j] += reg.predict(xte) / n_folds

                # Smooth log_loss 3-class hERG_Tier classifier!
                mh = np.isfinite(herg_tier[tr_idx])
                yh = herg_tier[tr_idx][mh].astype(np.int64)
                if mname in ("lgbm_l1", "lgbm_xt_l1"):
                    clf = lgb.LGBMClassifier(
                        objective="multiclass", num_class=3, n_estimators=900, learning_rate=0.025,
                        num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.35, reg_alpha=1.5, reg_lambda=5.0,
                        extra_trees=(mname == "lgbm_xt_l1"),
                        n_jobs=16, random_state=42 + k, verbose=-1,
                    )
                elif mname == "catboost_l1":
                    clf = CatBoostClassifier(
                        loss_function="MultiClass", iterations=1400, learning_rate=0.03, depth=6,
                        l2_leaf_reg=8.0, rsm=0.35, random_seed=42 + k, thread_count=16, verbose=0,
                    )
                elif mname == "xgb_l1":
                    clf = xgb.XGBClassifier(
                        objective="multi:softprob", num_class=3, n_estimators=900, learning_rate=0.025,
                        max_depth=5, min_child_weight=15, subsample=0.8, colsample_bytree=0.3,
                        reg_alpha=1.5, reg_lambda=6.0, tree_method="hist", device="cuda",
                        random_state=42 + k, verbosity=0,
                    )
                clf.fit(xtr[mh], yh)
                oof_probs[va_idx] = clf.predict_proba(xva).astype(np.float32)
                te_probs += clf.predict_proba(xte) / n_folds

            m = evaluate_novel_oof(oof[nov_idx], data)
            ht_nov = herg_tier[nov_idx]
            mh_nov = np.isfinite(ht_nov)
            ll = float(log_loss(ht_nov[mh_nov].astype(int), np.clip(oof_probs[nov_idx][mh_nov], 1e-6, 1.0)))
            mcc_clf = float(matthews_corrcoef(ht_nov[mh_nov].astype(int), oof_probs[nov_idx][mh_nov].argmax(1)))
            dt = time.monotonic() - t0
            print(format_metrics_line(mname, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcc_clf:.4f}", flush=True)
            save_model_preds(
                mname, oof[nov_idx], te_p.astype(np.float32),
                herg_probs_novel=oof_probs[nov_idx], herg_probs_test=te_probs.astype(np.float32),
            )
            rows.append({"model": mname, **m, "clf_logloss": ll, "clf_mcc_argmax": mcc_clf, "sec": round(dt, 1)})

    if rows:
        df = pd.DataFrame(rows).sort_values("MA_RAE")
        df.to_csv(EXP_DIR / "metrics_gbdt_kernel.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="kernel_rbf_mm_svr,kernel_tanimoto_svr,lgbm_l1,lgbm_xt_l1,catboost_l1,xgb_l1")
    args = ap.parse_args()

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]

    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_parts = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_parts.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_parts).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    run_gbdt_and_kernels(data, feats, c6a_fold, models)


if __name__ == "__main__":
    main()
