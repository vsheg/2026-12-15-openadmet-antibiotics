"""Offline GPU Tabular Foundation Models (TabPFN-3, TabPFN-2.6, TabICLv2, RealMLP) on 7-fold pure-novel Butina.

ZERO outer validation peeking:
- Uses strictly inside-fold LightGBM-gain Top-250 feature selection (TabPFN/TabICL shine on <=300 clean dense features!)
- Passes strictly an inner cluster-disjoint tuning split from tr_idx_k (NEVER outer va_idx_k!).
- Trains both Track-1 regression (5 targets) and smooth log_loss 3-class hERG_Tier classifiers!
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import tempfile
import time
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from autogluon.tabular.configs.hyperparameter_configs import hyperparameter_config_dict
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef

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
from src.config import MODELS_DIR

warnings.filterwarnings("ignore")
os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(MODELS_DIR / "external" / "tabpfn_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")


def _cluster_inner_val_mask(tr_idx: np.ndarray, cluster_ids: np.ndarray, frac: float = 0.12, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, r in enumerate(tr_idx):
        by_cl[int(cluster_ids[r])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    rng.shuffle(groups)
    target_n = int(len(tr_idx) * frac)
    val_m = np.zeros(len(tr_idx), dtype=bool)
    cnt = 0
    for g in groups:
        if cnt >= target_n:
            break
        val_m[g] = True
        cnt += len(g)
    return val_m


def _build_compact_fold(feats: dict, c6a_k: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray, seed: int):
    parts = [
        feats["rdkit_2d"],
        feats["oa_chemeleon_preds"],
        feats["oa_fp_mlp_preds"],
        *( [feats["oa_molformer_preds"]] if "oa_molformer_preds" in feats else [] ),
        *( [feats["oa_mega_preds"]] if "oa_mega_preds" in feats else [] ),
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
        c6a_k,
    ]
    X_dense = np.hstack(parts).astype(np.float32)
    X_dense = np.where(np.isfinite(X_dense), X_dense, np.nan)

    s_tr, s_va, s_te = [], [], []
    for bname, nc in (
        ("chemeleon", 48),
        ("oa_chemeleon_emb", 48),
        *( [("oa_mega_emb", 64)] if "oa_mega_emb" in feats else [] ),
        ("u2_vac_mean_boltz", 48),
        ("u2_dock_all15_cnn", 48),
        ("moljepa_top4", 48),
        ("oa_fp_mlp_emb", 32),
        *( [("oa_molformer_emb", 32)] if "oa_molformer_emb" in feats else [] ),
        ("prolif_res_csr", 48),
    ):
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        src = feats[bname]
        s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        s_va.append(svd.transform(src[va_idx]).astype(np.float32))
        s_te.append(svd.transform(src[te_idx]).astype(np.float32))
    return (
        np.hstack([X_dense[tr_idx], *s_tr]),
        np.hstack([X_dense[va_idx], *s_va]),
        np.hstack([X_dense[te_idx], *s_te]),
    )


def _select_top_k(x_tr: np.ndarray, y_tr: np.ndarray, k_feat: int, is_clf: bool, seed: int) -> np.ndarray:
    if is_clf:
        m = lgb.LGBMClassifier(n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr.astype(int))
    else:
        m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr)
    imp = m.booster_.feature_importance(importance_type="gain")
    return np.sort(np.argsort(-imp)[: min(k_feat, x_tr.shape[1])])


def _fit_ag_one_fold(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray, tr_idx_obs: np.ndarray, cluster_ids: np.ndarray, ag_key: str, ag_params: dict, is_clf: bool, seed: int):
    cols = [f"f{i}" for i in range(x_tr.shape[1])]
    # Zero-shot TFMs (TABPFN-3, TABPFN-2.6, TABICL) use 100% of tr_idx; RealMLP uses strictly inner cluster-disjoint tuning_data!
    use_inner_tune = ag_key in ("REALMLP", "TABM")
    df_va = pd.DataFrame(x_va, columns=cols)
    df_te = pd.DataFrame(x_te, columns=cols)

    tmp = Path(tempfile.mkdtemp(prefix=f"ag_{ag_key.lower()}_", dir="/tmp"))
    try:
        pred = TabularPredictor(
            label="__y__",
            problem_type="multiclass" if is_clf else "regression",
            eval_metric="log_loss" if is_clf else "mean_absolute_error",
            path=str(tmp),
            verbosity=0,
        )
        if use_inner_tune:
            ival = _cluster_inner_val_mask(tr_idx_obs, cluster_ids, frac=0.12, seed=seed)
            df_tr = pd.DataFrame(x_tr[~ival], columns=cols)
            df_tr["__y__"] = y_tr[~ival].astype(int) if is_clf else y_tr[~ival].astype(np.float32)
            df_tu = pd.DataFrame(x_tr[ival], columns=cols)
            df_tu["__y__"] = y_tr[ival].astype(int) if is_clf else y_tr[ival].astype(np.float32)
            pred.fit(
                train_data=df_tr, tuning_data=df_tu, use_bag_holdout=False,
                hyperparameters={ag_key: [dict(ag_params)]}, num_bag_folds=0, num_stack_levels=0,
                fit_weighted_ensemble=False, time_limit=240, ag_args_fit={"num_gpus": 1, "num_cpus": 8}, feature_generator=None,
            )
        else:
            df_tr = pd.DataFrame(x_tr, columns=cols)
            df_tr["__y__"] = y_tr.astype(int) if is_clf else y_tr.astype(np.float32)
            pred.fit(
                train_data=df_tr, hyperparameters={ag_key: [dict(ag_params)]}, num_bag_folds=0, num_stack_levels=0,
                fit_weighted_ensemble=False, time_limit=240, ag_args_fit={"num_gpus": 1, "num_cpus": 8}, feature_generator=None,
            )
        if is_clf:
            pv = pred.predict_proba(df_va, as_pandas=True)
            pt = pred.predict_proba(df_te, as_pandas=True)
            return (
                np.column_stack([pv[c].to_numpy() for c in [0, 1, 2]]).astype(np.float32),
                np.column_stack([pt[c].to_numpy() for c in [0, 1, 2]]).astype(np.float32),
            )
        return pred.predict(df_va).to_numpy(dtype=np.float32), pred.predict(df_te).to_numpy(dtype=np.float32)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="tfm_tabpfn3,tfm_tabpfn26,tfm_tabiclv2,tfm_realmlp")
    ap.add_argument("--k-feat", type=int, default=250)
    args = ap.parse_args()
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    p_mega = CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz"
    if p_mega.exists():
        dm = np.load(p_mega)
        feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
        feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    comm_2026 = hyperparameter_config_dict["commercial_2026_08_05"]
    realmlp_r9 = dict(comm_2026["REALMLP"][0])
    realmlp_r9.pop("ag.min_rows", None)

    specs = {
        "tfm_tabpfn3": ("TABPFN-3", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        "tfm_tabpfn26": ("TABPFN-2.6", {"ag.max_gpu_memory_usage_ratio": 20.0}),
        "tfm_tabiclv2": ("TABICL", {"batch_size": 1, "ag.max_gpu_memory_usage_ratio": 20.0}),
        "tfm_realmlp": ("REALMLP", realmlp_r9),
    }

    # Build fold-pure tabular matrices & inside-fold Top-K column indices once
    print(f"Building 7 fold-pure compact tabular matrices + inside-fold Top-{args.k_feat} selectors ...", flush=True)
    fold_tabs = []
    fold_top_reg = [[None] * 5 for _ in range(n_folds)]
    fold_top_clf = [None] * n_folds
    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        xtr, xva, xte = _build_compact_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        fold_tabs.append((xtr, xva, xte))
        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            fold_top_reg[k][j] = _select_top_k(xtr[mj], y_eval[tr_idx, j][mj], args.k_feat, is_clf=False, seed=42 + k + j)
        mh = np.isfinite(herg_tier[tr_idx])
        fold_top_clf[k] = _select_top_k(xtr[mh], herg_tier[tr_idx][mh], args.k_feat, is_clf=True, seed=142 + k)

    rows = []
    for mname in wanted:
        ag_key, ag_p = specs[mname]
        t0 = time.monotonic()
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
        te_pr = np.zeros((n_te, 3), dtype=np.float64)

        try:
            for k in range(n_folds):
                tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
                va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
                xtr, xva, xte = fold_tabs[k]
                for j in range(5):
                    mj = np.isfinite(y_eval[tr_idx, j])
                    cols_j = fold_top_reg[k][j]
                    yj = y_eval[tr_idx, j][mj]
                    if j == 3:
                        yj = np.log1p(np.clip(yj, 0.0, None))
                    pv, pt = _fit_ag_one_fold(
                        xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j],
                        tr_idx[mj], cluster_ids, ag_key, ag_p, is_clf=False, seed=42 + 10 * k + j,
                    )
                    if j == 3:
                        pv = np.expm1(np.clip(pv, -1.0, 5.0))
                        pt = np.expm1(np.clip(pt, -1.0, 5.0))
                    oof[va_idx, j] = pv
                    te_p[:, j] += pt / n_folds

                mh = np.isfinite(herg_tier[tr_idx])
                cols_c = fold_top_clf[k]
                pv, pt = _fit_ag_one_fold(
                    xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c],
                    tr_idx[mh], cluster_ids, ag_key, ag_p, is_clf=True, seed=142 + 10 * k,
                )
                oof_pr[va_idx] = pv
                te_pr += pt / n_folds

            m = evaluate_novel_oof(oof[nov_idx], data)
            ht_n = herg_tier[nov_idx]
            mhn = np.isfinite(ht_n)
            ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
            mcc_a = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
            dt = time.monotonic() - t0
            print(format_metrics_line(mname, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcc_a:.4f}", flush=True)
            save_model_preds(mname, oof[nov_idx], te_p.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
            rows.append({"model": mname, **m, "clf_logloss": ll, "clf_mcc_argmax": mcc_a, "sec": round(dt, 1)})
        except Exception as exc:
            print(f"  [ERROR {mname}] {type(exc).__name__}: {exc}", flush=True)

    if rows:
        pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_tfm_zoo.csv", index=False)


if __name__ == "__main__":
    main()
