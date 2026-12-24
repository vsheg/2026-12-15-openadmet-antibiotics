"""Pure Inside-Fold Quantile-Gaussian Target Scaling + Cross-Endpoint Chaining + Mechanistic Zero-Bloat TFMs!

Clean ablation isolating `QuantileTransformer(output_distribution="normal")` target scaling + inside-fold
cross-endpoint regressor chaining (`PPB + RPTEC + HLM + hERG -> MDCK`, etc.) WITHOUT Tobit-EM censoring bias
(which shifted HLM/MDCK/PPB/RPTEC medians into the censored tail when evaluated on uncensored `nov_824` rows,
while on uncensored `hERG` `QuantileTransformer(normal)` set a NEW single-model record: RAE=0.5065, LL=0.6096,
BayesMCC=0.5159!).

Outputs (`qt_chain_causilo`, `qt_chain_kumo`):
- Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer-val peeking).
- Inside-fold outlier winsorization (`MDCK [-1.6, 1.85]`, `RPTEC [0, 99]`, `hERG [-10, 105]`).
- Inside-fold `QuantileTransformer(output_distribution="normal")` clipped to `[-3.8, 3.8]` for uniform 999-Q resolution.
- Exact median equivariance `g^{-1}(med(g(Y)|X)) = med(Y|X)` and exact `(z_30, z_70)` 999-quantile `hERG_Tier` posteriors!
- 15/15 Boltz-2 + Chai-1 `CYP3A4` + 3D `Ext-UniMol2` + zero-bloat mechanistically curated transfer slices (`k=160` RPTEC)!
"""

from __future__ import annotations

import os
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer

from eval_leaderboard import bayes_expected_mcc_decode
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
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_mech_target_specialists import _load_mechanistic_slices
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from train_tobit_multifidelity_tfm import _fit_inner_cross_endpoint_preds

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    pslices = _build_pocket_slices()

    mech_slices = _load_mechanistic_slices()
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"]]
    if "boltz2_scores_all" in feats:
        phys_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        phys_list.append(feats["chai1_scores_all"])
    phys_extra = np.hstack(phys_list).astype(np.float32)

    chain_parts = [phys_extra, feats["rdkit_2d"], feats["gnina_scores"], feats["prolif_summary"]]
    for kp in ("ext_adme_ch_preds", "ext_adme_mf_preds", "ext_herg_ch_preds", "ext_adme_gps_preds", "ext_adme_u2_preds"):
        if kp in feats:
            chain_parts.append(feats[kp])
    X_chain_all = np.where(np.isfinite(np.hstack(chain_parts)), np.hstack(chain_parts), np.nan).astype(np.float32)
    print(f"Pure Quantile-Gaussian + Cross-Chain TFMs: Boltz2_pks={len(b2_emb_keys)} Chai1_pks={len(c1_emb_keys)} chain_dim={X_chain_all.shape[1]}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    k_budget = (250, 280, 280, 160, 280)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        c_tr, c_va, c_te = _fit_inner_cross_endpoint_preds(
            X_chain_all[tr_idx], X_chain_all[va_idx], X_chain_all[te_idx], y_eval[tr_idx], cluster_ids, tr_idx, seed=3200 + k
        )
        b2_pgp_p = feats["boltz2_scores_Pgp_ABCB1"][:, 1:2] if "boltz2_scores_Pgp_ABCB1" in feats else np.zeros((n_tr + n_te, 1), dtype=np.float32)

        def _chain_block(c_mat: np.ndarray, idx: np.ndarray) -> np.ndarray:
            ppb_x_pgp = (c_mat[:, 2:3] * b2_pgp_p[idx]).astype(np.float32)
            ppb_x_rptec = (c_mat[:, 2:3] * c_mat[:, 3:4] / 100.0).astype(np.float32)
            return np.hstack([c_mat, ppb_x_pgp, ppb_x_rptec]).astype(np.float32)

        ch_tr, ch_va, ch_te = _chain_block(c_tr, tr_idx), _chain_block(c_va, va_idx), _chain_block(c_te, te_idx)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            pocket_phys = np.hstack([
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([phys_extra, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], mech_slices[tgt], c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40),
                (mj_mat, 40),
            ]
            for ek in ("ext_adme_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_adme_u2_emb"):
                if ek in feats:
                    svd_specs.append((feats[ek], 32))
            if j == 4:
                for ek in ("ext_herg_ch_emb", "ext_herg_gps_emb"):
                    if ek in feats:
                        svd_specs.append((feats[ek], 32))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=3342 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=3542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=3642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(48, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=3742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([ch_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([ch_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([ch_te, X_d[te_idx], *s_te]).astype(np.float32)

            # Pure uncensored training rows (NO Tobit-EM censoring bias!) + inside-fold outlier winsorization
            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit = y_eval[tr_idx, j][mj].astype(np.float32)
            if j == 1:
                y_fit = np.clip(y_fit, -1.6, 1.85)
            elif j == 3:
                y_fit = np.clip(y_fit, 0.0, 99.0)
            elif j == 4:
                y_fit = np.clip(y_fit, -10.0, 105.0)

            # Pure Inside-Fold Quantile-Gaussian Target Scaling!
            qt_y = QuantileTransformer(n_quantiles=min(512, len(y_fit)), output_distribution="normal", random_state=3942 + k + j)
            y_fit_q = np.clip(qt_y.fit_transform(y_fit.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=3942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_q)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            n_ch = ch_tr.shape[1]
            cols = np.sort(np.concatenate([np.arange(n_ch, dtype=np.int64), n_ch + np.argsort(-imp[n_ch:])[: min(k_budget[j] - n_ch, xtr.shape[1] - n_ch)]]))

            if j == 4:
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vq, pc_tq, qcv, qct = _predict_causilo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], seed=3942 + k, lo_cut=z_lo, hi_cut=z_hi
                )
                pk_vq, pk_tq, qkv, qkt = _predict_kumo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=3942 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi
                )
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_vq, pc_tq = _predict_causilo(xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], is_clf=False, seed=3942 + k)
                pk_vq, pk_tq = _predict_kumo_n(xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=3942 + k, num_estimators=16)

            pc_v = qt_y.inverse_transform(pc_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pc_t = qt_y.inverse_transform(pc_tq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_v = qt_y.inverse_transform(pk_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_t = qt_y.inverse_transform(pk_tq.reshape(-1, 1)).ravel().astype(np.float32)
            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)

            oof_c[va_idx, j] = pc_v
            te_c[:, j] += pc_t / n_folds
            oof_k[va_idx, j] = pk_v
            te_k[:, j] += pk_t / n_folds

        print(f"  QT-Chain fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("qt_chain_causilo", oof_c, te_c, pr_c_oof, pr_c_te),
        ("qt_chain_kumo", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(po[nov_idx][mhn])))
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q-QT LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_qt_chain_tfm.csv", index=False)


if __name__ == "__main__":
    main()
