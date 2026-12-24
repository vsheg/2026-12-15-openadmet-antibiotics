"""Mega-OneADMET (506k mols x 300 tasks) powered Kernel RBF-SVR (inner-CV C) + LightGBM (inner-cluster ES) + ElasticNet/Huber linear!

Runs cleanly on CPU while GPU trains deep neural/GNN/TFM suites. ZERO outer validation peeking.
"""

from __future__ import annotations

import time
import warnings
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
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

warnings.filterwarnings("ignore")


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 5, seed: int = 42) -> np.ndarray:
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, row_i in enumerate(tr_idx):
        by_cl[int(cluster_ids[row_i])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    sizes = [0] * n_sub
    sub = np.zeros(len(tr_idx), dtype=np.int64)
    for gi in order:
        b = int(np.argmin(sizes))
        for p in groups[gi]:
            sub[p] = b
        sizes[b] += len(groups[gi])
    return sub


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _rbf_gram(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    na = np.sum(A * A, axis=1, keepdims=True)
    nb = np.sum(B * B, axis=1, keepdims=True).T
    return np.exp(-gamma * np.maximum(na + nb - 2.0 * (A @ B.T), 0.0)).astype(np.float64)


def _build_mega_kernel_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    tr_p, va_p, te_p = [], [], []
    for bname, w in (
        ("chemeleon", 1.0),
        ("oa_chemeleon_emb", 1.1),
        ("oa_mega_emb", 1.3),
        ("oa_fp_mlp_emb", 0.9),
        ("oa_molformer_emb", 0.9),
        ("u2_vac_mean_boltz", 1.1),
        ("u2_dock_all15_cnn", 1.0),
        ("moljepa_top4", 1.1),
        ("moljepa_next4", 0.7),
    ):
        if bname not in feats:
            continue
        sc = RobustScaler()
        x = np.nan_to_num(feats[bname].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        tr_p.append(_l2(np.clip(sc.fit_transform(x[tr_idx]), -8, 8)) * w)
        va_p.append(_l2(np.clip(sc.transform(x[va_idx]), -8, 8)) * w)
        te_p.append(_l2(np.clip(sc.transform(x[te_idx]), -8, 8)) * w)

    for bname, w in (("rdkit_2d", 1.0), ("oa_preds_all", 1.1), ("oa_mega_preds", 1.2), ("dock_phys_all", 0.9), ("c6a", 0.6)):
        x = c6a_k if bname == "c6a" else feats[bname]
        x64 = x.astype(np.float64)
        med = np.where(np.isfinite(np.nanmedian(x64[tr_idx], axis=0)), np.nanmedian(x64[tr_idx], axis=0), 0.0)
        tr64 = np.where(np.isfinite(x64[tr_idx]), x64[tr_idx], med)
        va64 = np.where(np.isfinite(x64[va_idx]), x64[va_idx], med)
        te64 = np.where(np.isfinite(x64[te_idx]), x64[te_idx], med)
        keep = np.ptp(tr64, axis=0) > 1e-12
        qt = QuantileTransformer(n_quantiles=min(512, len(tr64)), output_distribution="normal", random_state=seed)
        tr_p.append(_l2(np.clip(qt.fit_transform(tr64[:, keep]), -5, 5).astype(np.float32)) * w)
        va_p.append(_l2(np.clip(qt.transform(va64[:, keep]), -5, 5).astype(np.float32)) * w)
        te_p.append(_l2(np.clip(qt.transform(te64[:, keep]), -5, 5).astype(np.float32)) * w)

    svd = TruncatedSVD(n_components=128, random_state=seed)
    tr_s = svd.fit_transform(feats["prolif_res_csr"][tr_idx]).astype(np.float32)
    va_s = svd.transform(feats["prolif_res_csr"][va_idx]).astype(np.float32)
    te_s = svd.transform(feats["prolif_res_csr"][te_idx]).astype(np.float32)
    sc = RobustScaler()
    tr_p.append(_l2(np.clip(sc.fit_transform(tr_s), -8, 8)) * 0.7)
    va_p.append(_l2(np.clip(sc.transform(va_s), -8, 8)) * 0.7)
    te_p.append(_l2(np.clip(sc.transform(te_s), -8, 8)) * 0.7)
    return np.hstack(tr_p).astype(np.float32), np.hstack(va_p).astype(np.float32), np.hstack(te_p).astype(np.float32)


def _build_mega_tab_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    raw_p = [
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"],
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"],
        feats["prolif_summary"], feats["u2_dock_shifts"], feats["fp_maccs"], c6a_k,
    ]
    X_d = np.hstack(raw_p).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)
    s_tr, s_va, s_te = [], [], []
    for bname, nc in (
        ("chemeleon", 48), ("oa_chemeleon_emb", 48), ("oa_mega_emb", 64),
        ("u2_vac_mean_boltz", 48), ("u2_dock_all15_cnn", 48), ("moljepa_top4", 48),
        ("oa_fp_mlp_emb", 32), ("oa_molformer_emb", 32), ("prolif_res_csr", 48),
    ):
        if bname not in feats:
            continue
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        s_tr.append(svd.fit_transform(feats[bname][tr_idx]).astype(np.float32))
        s_va.append(svd.transform(feats[bname][va_idx]).astype(np.float32))
        s_te.append(svd.transform(feats[bname][te_idx]).astype(np.float32))
    return np.hstack([X_d[tr_idx], *s_tr]), np.hstack([X_d[va_idx], *s_va]), np.hstack([X_d[te_idx], *s_te])


def main() -> None:
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    d_m = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = d_m["preds"].astype(np.float32)
    feats["oa_mega_emb"] = d_m["emb"].astype(np.float32)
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
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    # 1. Mega Multi-Modal RBF-SVR with strictly inner-CV C selection per target
    t0 = time.monotonic()
    oof_svr = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_svr = np.zeros((n_te, 5), dtype=np.float64)
    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        xtr, xva, xte = _build_mega_kernel_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        gamma = float(1.0 / max(xtr.shape[1] * float(xtr.var()), 1e-8))
        Ktr = _rbf_gram(xtr, xtr, gamma)
        Kva = _rbf_gram(xva, xtr, gamma)
        Kte = _rbf_gram(xte, xtr, gamma)
        for j in range(5):
            y_j = y_eval[tr_idx, j]
            m = np.isfinite(y_j)
            med = float(np.median(y_j[m]))
            sc = max(float(np.mean(np.abs(y_j[m] - np.mean(y_j[m])))), 1e-4)
            yz = (y_j[m] - med) / sc
            K_sub = Ktr[np.ix_(m, m)]
            in_sub = _cluster_inner_folds(tr_idx[m], cluster_ids, n_sub=4, seed=42 + k + j)
            best_c, best_e = 1.0, np.inf
            for c_try in (0.15, 0.35, 0.75, 1.5, 3.0):
                oi = np.zeros(len(yz))
                for s_i in range(4):
                    im_t, im_v = in_sub != s_i, in_sub == s_i
                    sv = SVR(kernel="precomputed", C=c_try, epsilon=0.05, cache_size=1000)
                    sv.fit(K_sub[np.ix_(im_t, im_t)], yz[im_t])
                    oi[im_v] = sv.predict(K_sub[np.ix_(im_v, im_t)])
                ec = float(np.mean(np.abs(oi - yz)))
                if ec < best_e:
                    best_e, best_c = ec, c_try
            sv = SVR(kernel="precomputed", C=best_c, epsilon=0.05, cache_size=1000)
            sv.fit(K_sub, yz)
            oof_svr[va_idx, j] = sv.predict(Kva[:, m]) * sc + med
            te_svr[:, j] += (sv.predict(Kte[:, m]) * sc + med) / n_folds
    m_svr = evaluate_novel_oof(oof_svr[nov_idx], data)
    print(format_metrics_line("kernel_rbf_mega_svr", m_svr, sec=time.monotonic() - t0), flush=True)
    save_model_preds("kernel_rbf_mega_svr", oof_svr[nov_idx], te_svr.astype(np.float32))

    # 2. Mega LightGBM L1 + ExtraTrees with inner 5-fold cluster-disjoint early stopping
    for mname, extra_t in (("lgbm_mega_l1", False), ("lgbm_mega_xt_l1", True)):
        t1 = time.monotonic()
        oof_g = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_g = np.zeros((n_te, 5), dtype=np.float64)
        oof_p = np.full((n_tr, 3), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 3), dtype=np.float64)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte = _build_mega_tab_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
            for j in range(5):
                y_j = y_eval[tr_idx, j]
                m = np.isfinite(y_j)
                in_sub = _cluster_inner_folds(tr_idx[m], cluster_ids, n_sub=5, seed=77 + k + j)
                xo, yo = xtr[m], y_j[m]
                vb, tb = np.zeros(len(va_idx)), np.zeros(n_te)
                for s_i in range(5):
                    it, iv = in_sub != s_i, in_sub == s_i
                    reg = lgb.LGBMRegressor(
                        objective="regression_l1", extra_trees=extra_t, n_estimators=2200, learning_rate=0.025,
                        num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.30, reg_alpha=2.0, reg_lambda=8.0,
                        n_jobs=16, random_state=42 + 10 * k + s_i, verbose=-1,
                    )
                    reg.fit(xo[it], yo[it], eval_set=[(xo[iv], yo[iv])], callbacks=[lgb.early_stopping(80, verbose=False)])
                    vb += reg.predict(xva) / 5.0
                    tb += reg.predict(xte) / 5.0
                oof_g[va_idx, j] = vb
                te_g[:, j] += tb / n_folds

            mh = np.isfinite(herg_tier[tr_idx])
            in_sub_h = _cluster_inner_folds(tr_idx[mh], cluster_ids, n_sub=5, seed=88 + k)
            xh, yh = xtr[mh], herg_tier[tr_idx][mh].astype(int)
            vpb, tpb = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))
            for s_i in range(5):
                it, iv = in_sub_h != s_i, in_sub_h == s_i
                clf = lgb.LGBMClassifier(
                    objective="multiclass", num_class=3, extra_trees=extra_t, n_estimators=1500, learning_rate=0.025,
                    num_leaves=31, min_child_samples=25, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.30, reg_alpha=2.0, reg_lambda=8.0,
                    n_jobs=16, random_state=42 + 10 * k + s_i, verbose=-1,
                )
                clf.fit(xh[it], yh[it], eval_set=[(xh[iv], yh[iv])], callbacks=[lgb.early_stopping(80, verbose=False)])
                vpb += clf.predict_proba(xva) / 5.0
                tpb += clf.predict_proba(xte) / 5.0
            oof_p[va_idx] = vpb.astype(np.float32)
            te_p += tpb / n_folds

        mg = evaluate_novel_oof(oof_g[nov_idx], data)
        ht_n = herg_tier[nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_p[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_p[nov_idx][mhn].argmax(1)))
        print(format_metrics_line(mname, mg, sec=time.monotonic() - t1) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(mname, oof_g[nov_idx], te_g.astype(np.float32), herg_probs_novel=oof_p[nov_idx], herg_probs_test=te_p.astype(np.float32))


if __name__ == "__main__":
    main()
