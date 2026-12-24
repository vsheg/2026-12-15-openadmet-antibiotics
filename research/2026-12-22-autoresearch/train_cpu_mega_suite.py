"""CPU-parallel high-diversity Mega & Pocket suite: Hybrid Multi-Kernel SVR, XGBoost-L1, CatBoost-L1, Pocket CatBoost.

ZERO GPU contention (runs on CPU while RTX 4090 trains TFMs / GNNs / Foundation Models).
ZERO outer validation peeking:
- All SVDs, scalers, inner-CV regularization, and early stopping strictly inside tr_idx_k.
- RPTEC_Cytotoxicity trained in log1p(clip(y, 0)) space -> expm1 back-transform!
- Outputs both 5-target regression and smooth 3-class hERG_Tier probabilities!
"""

from __future__ import annotations

import time
from collections import defaultdict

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
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices


def _cluster_inner_folds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 4, seed: int = 42) -> np.ndarray:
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


def _rbf_gram(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * d2)


def _tanimoto_gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ab = A @ B.T
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return ab / np.maximum(a2 + b2 - ab, 1e-8)


def _build_mega_tree_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    parts = [
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"],
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"],
        feats["prolif_summary"], feats["u2_dock_shifts"], c6a_k,
    ]
    X_d = np.hstack(parts).astype(np.float32)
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


def _build_pocket_tree_fold(tgt: str, ps: dict, feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    u2_key = TARGET_U2_DOCK[tgt]
    mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
    pocket_phys = np.hstack([
        feats["gnina_scores"][:, ps["gnina"]],
        feats["prolif_summary"][:, ps["prolif_sum"]],
        feats["drugclip_sims"][:, ps["dclip"]],
        feats["sand_sims"][:, ps["sand"]],
        feats["u2_dock_shifts"][:, ps["shifts"]],
    ]).astype(np.float32)
    pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
    nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
    pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
    X_d = np.hstack([
        pocket_phys, pr_act[:, : min(180, pr_act.shape[1])],
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k,
    ]).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)
    s_tr, s_va, s_te = [], [], []
    for src, nc in (
        (feats["chemeleon"], 48), (feats["oa_mega_emb"], 64), (feats["u2_vac_mean_boltz"], 48),
        (feats[u2_key], 64), (mj_mat, 48), (pr_csr, 48),
    ):
        svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=seed)
        s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        s_va.append(svd.transform(src[va_idx]).astype(np.float32))
        s_te.append(svd.transform(src[te_idx]).astype(np.float32))
    return np.hstack([X_d[tr_idx], *s_tr]), np.hstack([X_d[va_idx], *s_va]), np.hstack([X_d[te_idx], *s_te])


def run_hybrid_kernel_svr(feats: dict, c6a_fold: np.ndarray, data: dict) -> dict:
    """Multi-Kernel SVR combining RBF(Mega embeddings + QT tabular) + Tanimoto(ECFP/FCFP/MACCS) + Cosine(ProLIF) with inner-CV C."""
    t0 = time.monotonic()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]

    # Binary fingerprint matrix for Tanimoto kernel (ECFP4 + FCFP4 + MACCS)
    fp_parts = [feats[k].astype(np.float32) for k in ("fp_ecfp4", "fp_fcfp4", "fp_maccs") if k in feats]
    X_fp = np.hstack(fp_parts).astype(np.float32) if fp_parts else feats["rdkit_2d"].astype(np.float32)
    # Row-normalized ProLIF contacts for cosine kernel
    P_csr = feats["prolif_res_csr"].astype(np.float32)
    p_norms = np.sqrt(np.asarray(P_csr.multiply(P_csr).sum(axis=1)).ravel())
    p_norms = np.maximum(p_norms, 1e-8)

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_p = np.zeros((n_te, 5), dtype=np.float64)

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Build fold-pure standardized continuous+SVD matrix
        tr_c, va_c, te_c = [], [], []
        for bname, nc in (
            ("chemeleon", 160), ("oa_chemeleon_emb", 160), ("oa_mega_emb", 192),
            ("oa_fp_mlp_emb", 128), ("oa_molformer_emb", 96), ("u2_vac_mean_boltz", 160),
            ("u2_dock_all15_cnn", 160), ("moljepa_top4", 160),
        ):
            if bname not in feats:
                continue
            svd = TruncatedSVD(n_components=nc, random_state=42 + k)
            a = svd.fit_transform(feats[bname][tr_idx]).astype(np.float32)
            b = svd.transform(feats[bname][va_idx]).astype(np.float32)
            c = svd.transform(feats[bname][te_idx]).astype(np.float32)
            sc = RobustScaler()
            tr_c.append(np.clip(sc.fit_transform(a), -8.0, 8.0))
            va_c.append(np.clip(sc.transform(b), -8.0, 8.0))
            te_c.append(np.clip(sc.transform(c), -8.0, 8.0))
        for mat in (feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], feats["dock_phys_all"], c6a_fold[k]):
            m64 = mat.astype(np.float64)
            med = np.nanmedian(m64[tr_idx], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            a = np.where(np.isfinite(m64[tr_idx]), m64[tr_idx], med)
            b = np.where(np.isfinite(m64[va_idx]), m64[va_idx], med)
            c = np.where(np.isfinite(m64[te_idx]), m64[te_idx], med)
            keep = np.ptp(a, axis=0) > 1e-12
            qt = QuantileTransformer(n_quantiles=min(512, len(a)), output_distribution="normal", random_state=42 + k)
            tr_c.append(np.clip(qt.fit_transform(a[:, keep]), -5.0, 5.0).astype(np.float32))
            va_c.append(np.clip(qt.transform(b[:, keep]), -5.0, 5.0).astype(np.float32))
            te_c.append(np.clip(qt.transform(c[:, keep]), -5.0, 5.0).astype(np.float32))

        Xtr, Xva, Xte = np.hstack(tr_c).astype(np.float32), np.hstack(va_c).astype(np.float32), np.hstack(te_c).astype(np.float32)
        gamma = 1.0 / Xtr.shape[1]

        # Precompute 3 kernel components once per fold
        K_rbf_tt = _rbf_gram(Xtr, Xtr, gamma)
        K_rbf_vt = _rbf_gram(Xva, Xtr, gamma)
        K_rbf_et = _rbf_gram(Xte, Xtr, gamma)

        K_tan_tt = _tanimoto_gram(X_fp[tr_idx], X_fp[tr_idx])
        K_tan_vt = _tanimoto_gram(X_fp[va_idx], X_fp[tr_idx])
        K_tan_et = _tanimoto_gram(X_fp[te_idx], X_fp[tr_idx])

        P_tr = P_csr[tr_idx].multiply(1.0 / p_norms[tr_idx][:, None])
        P_va = P_csr[va_idx].multiply(1.0 / p_norms[va_idx][:, None])
        P_te = P_csr[te_idx].multiply(1.0 / p_norms[te_idx][:, None])
        K_pro_tt = (P_tr @ P_tr.T).toarray().astype(np.float32)
        K_pro_vt = (P_va @ P_tr.T).toarray().astype(np.float32)
        K_pro_et = (P_te @ P_tr.T).toarray().astype(np.float32)

        K_tt = 0.72 * K_rbf_tt + 0.18 * K_tan_tt + 0.10 * K_pro_tt
        K_vt = 0.72 * K_rbf_vt + 0.18 * K_tan_vt + 0.10 * K_pro_vt
        K_et = 0.72 * K_rbf_et + 0.18 * K_tan_et + 0.10 * K_pro_et

        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=4, seed=42 + k)
        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            idx_j = np.flatnonzero(mj)
            yj_orig = y_eval[tr_idx, j][mj].astype(np.float64)
            yj = np.log1p(np.clip(yj_orig, 0.0, None)) if j == 3 else yj_orig
            med = float(np.median(yj))
            sc = max(float(np.mean(np.abs(yj - np.mean(yj)))), 1e-4)
            yz = (yj - med) / sc

            K_jj = K_tt[np.ix_(idx_j, idx_j)]
            sub_j = sub[idx_j]
            best_c, best_mae = 1.0, np.inf
            for C_val in (0.25, 0.6, 1.5, 3.0):
                iv_pred = np.zeros(len(idx_j), dtype=np.float64)
                for s in range(4):
                    itr = np.flatnonzero(sub_j != s)
                    iva = np.flatnonzero(sub_j == s)
                    svr = SVR(kernel="precomputed", C=C_val, epsilon=0.04)
                    svr.fit(K_jj[np.ix_(itr, itr)], yz[itr])
                    pr = svr.predict(K_jj[np.ix_(iva, itr)]) * sc + med
                    if j == 3:
                        pr = np.expm1(np.clip(pr, -1.0, 5.0))
                    iv_pred[iva] = pr
                mae = float(np.mean(np.abs(iv_pred - yj_orig)))
                if mae < best_mae:
                    best_mae, best_c = mae, C_val

            svr = SVR(kernel="precomputed", C=best_c, epsilon=0.04)
            svr.fit(K_jj, yz)
            pv = svr.predict(K_vt[:, idx_j]) * sc + med
            pt = svr.predict(K_et[:, idx_j]) * sc + med
            if j == 3:
                pv = np.expm1(np.clip(pv, -1.0, 5.0))
                pt = np.expm1(np.clip(pt, -1.0, 5.0))
            oof[va_idx, j] = pv.astype(np.float32)
            te_p[:, j] += pt / n_folds

    m = evaluate_novel_oof(oof[nov_idx], data)
    dt = time.monotonic() - t0
    print(format_metrics_line("kernel_hybrid_mega_svr", m, sec=dt), flush=True)
    save_model_preds("kernel_hybrid_mega_svr", oof[nov_idx], te_p.astype(np.float32))
    return {"model": "kernel_hybrid_mega_svr", **m, "sec": round(dt, 1)}


def run_xgb_mega(fold_tabs: list, data: dict) -> dict:
    """XGBoost Hist L1 (with log1p RPTEC + inner cluster-disjoint early stopping + 3-class hERG_Tier)."""
    t0 = time.monotonic()
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_p = np.zeros((n_te, 5), dtype=np.float64)
    oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        xtr, xva, xte = fold_tabs[k]
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=4, seed=200 + k)

        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            x_j = xtr[mj]
            y_j = y_eval[tr_idx, j][mj]
            if j == 3:
                y_j = np.log1p(np.clip(y_j, 0.0, None))
            sub_j = sub[mj]
            va_bag, te_bag = np.zeros(len(va_idx)), np.zeros(n_te)
            for s in range(2):
                itr = sub_j != s
                iva = sub_j == s
                reg = xgb.XGBRegressor(
                    objective="reg:absoluteerror",
                    eval_metric="mae",
                    n_estimators=2200,
                    learning_rate=0.025,
                    max_depth=6,
                    min_child_weight=12,
                    subsample=0.75,
                    colsample_bytree=0.25,
                    colsample_bylevel=0.5,
                    reg_alpha=1.5,
                    reg_lambda=6.0,
                    tree_method="hist",
                    n_jobs=20,
                    random_state=42 + 100 * k + 10 * j + s,
                    early_stopping_rounds=100,
                )
                reg.fit(x_j[itr], y_j[itr], eval_set=[(x_j[iva], y_j[iva])], verbose=False)
                pv = reg.predict(xva)
                pt = reg.predict(xte)
                if j == 3:
                    pv = np.expm1(np.clip(pv, -1.0, 5.0))
                    pt = np.expm1(np.clip(pt, -1.0, 5.0))
                va_bag += pv / 2.0
                te_bag += pt / 2.0
            oof[va_idx, j] = va_bag.astype(np.float32)
            te_p[:, j] += te_bag / n_folds

        mh = np.isfinite(herg_tier[tr_idx])
        x_h, y_h, sub_h = xtr[mh], herg_tier[tr_idx][mh].astype(int), sub[mh]
        vp_bag, tp_bag = np.zeros((len(va_idx), 3)), np.zeros((n_te, 3))
        for s in range(2):
            itr, iva = sub_h != s, sub_h == s
            clf = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                n_estimators=1800,
                learning_rate=0.025,
                max_depth=5,
                min_child_weight=10,
                subsample=0.75,
                colsample_bytree=0.25,
                reg_alpha=1.5,
                reg_lambda=6.0,
                tree_method="hist",
                n_jobs=20,
                random_state=142 + 100 * k + s,
                early_stopping_rounds=100,
            )
            clf.fit(x_h[itr], y_h[itr], eval_set=[(x_h[iva], y_h[iva])], verbose=False)
            vp_bag += clf.predict_proba(xva) / 2.0
            tp_bag += clf.predict_proba(xte) / 2.0
        oof_pr[va_idx] = vp_bag.astype(np.float32)
        te_pr += tp_bag / n_folds

    m = evaluate_novel_oof(oof[nov_idx], data)
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
    mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
    dt = time.monotonic() - t0
    print(format_metrics_line("xgb_mega_l1", m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
    save_model_preds("xgb_mega_l1", oof[nov_idx], te_p.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
    return {"model": "xgb_mega_l1", **m, "clf_logloss": ll, "clf_mcc_argmax": mcca, "sec": round(dt, 1)}


def run_catboost_suite(fold_tabs: list, feats: dict, c6a_fold: np.ndarray, data: dict) -> list[dict]:
    """Run both catboost_mega_l1 and ts_pocket_catboost (oblivious trees, MAE loss, log1p RPTEC)."""
    out = []
    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]
    pslices = _build_pocket_slices()

    for mname, use_pocket in (("catboost_mega_l1", False), ("ts_pocket_catboost", True)):
        t0 = time.monotonic()
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
        te_pr = np.zeros((n_te, 3), dtype=np.float64)

        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=4, seed=300 + k)

            for j, tgt in enumerate(ALL_REG_TARGETS):
                if use_pocket:
                    xtr, xva, xte = _build_pocket_tree_fold(tgt, pslices[tgt], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
                else:
                    xtr, xva, xte = fold_tabs[k]
                mj = np.isfinite(y_eval[tr_idx, j])
                x_j = xtr[mj]
                y_j = y_eval[tr_idx, j][mj]
                if j == 3:
                    y_j = np.log1p(np.clip(y_j, 0.0, None))
                sub_j = sub[mj]
                itr, iva = sub_j != 0, sub_j == 0
                cb = CatBoostRegressor(
                    loss_function="MAE",
                    eval_metric="MAE",
                    iterations=2800,
                    learning_rate=0.03,
                    depth=6,
                    l2_leaf_reg=6.0,
                    rsm=0.30,
                    random_seed=42 + 100 * k + j,
                    thread_count=20,
                    verbose=0,
                )
                cb.fit(x_j[itr], y_j[itr], eval_set=(x_j[iva], y_j[iva]), early_stopping_rounds=150, verbose=False)
                pv = cb.predict(xva)
                pt = cb.predict(xte)
                if j == 3:
                    pv = np.expm1(np.clip(pv, -1.0, 5.0))
                    pt = np.expm1(np.clip(pt, -1.0, 5.0))
                oof[va_idx, j] = pv.astype(np.float32)
                te_p[:, j] += pt / n_folds

            # Smooth 3-class hERG_Tier
            if use_pocket:
                xtr, xva, xte = _build_pocket_tree_fold("hERG_Inhibition", pslices["hERG_Inhibition"], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
            else:
                xtr, xva, xte = fold_tabs[k]
            mh = np.isfinite(herg_tier[tr_idx])
            x_h, y_h, sub_h = xtr[mh], herg_tier[tr_idx][mh].astype(int), sub[mh]
            itr, iva = sub_h != 0, sub_h == 0
            cbc = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=2400,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=6.0,
                rsm=0.30,
                random_seed=142 + 100 * k,
                thread_count=20,
                verbose=0,
            )
            cbc.fit(x_h[itr], y_h[itr], eval_set=(x_h[iva], y_h[iva]), early_stopping_rounds=150, verbose=False)
            oof_pr[va_idx] = cbc.predict_proba(xva).astype(np.float32)
            te_pr += cbc.predict_proba(xte) / n_folds

        m = evaluate_novel_oof(oof[nov_idx], data)
        ht_n = herg_tier[nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
        dt = time.monotonic() - t0
        print(format_metrics_line(mname, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(mname, oof[nov_idx], te_p.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
        out.append({"model": mname, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca, "sec": round(dt, 1)})
    return out


def main() -> None:
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"]
    ]).astype(np.float32)

    rows = [run_hybrid_kernel_svr(feats, c6a_fold, data)]

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    splits = data["splits"]
    fold_tabs = []
    for k in range(splits["meta"]["n_folds"]):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        fold_tabs.append(_build_mega_tree_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k))

    rows.append(run_xgb_mega(fold_tabs, data))
    rows.extend(run_catboost_suite(fold_tabs, feats, c6a_fold, data))
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_cpu_mega_suite.csv", index=False)


if __name__ == "__main__":
    main()
