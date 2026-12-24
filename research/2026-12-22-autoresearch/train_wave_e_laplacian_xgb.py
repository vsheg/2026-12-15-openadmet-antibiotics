"""Wave-E Additional Orthogonal Non-TFM CPU Families on `C2_UPGMA_d68_Full5F`:
1. `wave_e_xgb_l1`: 2-seed bagged XGBoost `reg:absoluteerror` (exact L1 split geometry) + calibrated `multi:softprob` + inner-OOF bridge!
2. `wave_e_laplacian_tan_svr`: Multi-Kernel **Laplacian L1 (`exp(-g * ||x-y||_1)`) + Exact ECFP4/AtomPair Tanimoto + Bioisostere Cosine** SVR
   (Laplacian kernel is the canonical QSAR kernel for sharp SAR activity cliffs, complementary to smooth Gaussian RBF!)

100% strictly `sym50` de-memorized (`--demem`, zero legacy memorized external caches), capped at `n_jobs=8` so GPU pipeline runs uncontended.
"""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from train_wave_e_cpu_families import _invert_y, _tanimoto_kernel, _transform_y, load_fixed_curated_slices
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

warnings.filterwarnings("ignore")


def _cosine_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return np.clip(An @ Bn.T, 0.0, 1.0).astype(np.float64)


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma5f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    for k_e, k_p, fn in (
        ("oa_mega_emb", "oa_chemeleon_preds", "oneadmet_chemeleon_demem_feats.npz"),
        ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_demem_feats.npz"),
        ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_demem_feats.npz"),
        ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_demem_feats.npz"),
        ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_demem_feats.npz"),
        ("ext_adme_gps_emb", "ext_adme_gps_preds", "ext_adme_graphgps_demem_feats.npz"),
    ):
        pf = CACHE_DIR / fn
        assert pf.exists(), f"Missing strictly de-memorized {pf}"
        d_ = np.load(pf)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)

    c6a_fold = np.load(CACHE_DIR / "c6a_upgma5f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_upgma5f.npz")["local_sar_fold"]
    pslices = _build_pocket_slices()
    curated = load_fixed_curated_slices(use_demem=True)

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"]]
    if "boltz2_scores_all" in feats:
        phys_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        phys_list.append(feats["chai1_scores_all"])
    phys_extra = np.hstack(phys_list).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    fp_ecfp4 = feats["fp_ecfp4"].astype(np.float32)
    fp_ap = feats["fp_atompair"].astype(np.float32)
    fp_comb = np.hstack([fp_ecfp4, fp_ap * 0.5]).astype(np.float32)
    ch_mat = feats["chemeleon"].astype(np.float32)

    oof_xgb, te_xgb = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_xgb_oof, pr_xgb_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    oof_lap, te_lap = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_lap_oof, pr_lap_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        K_tan_tr = _tanimoto_kernel(fp_comb[tr_idx], fp_comb[tr_idx])
        K_tan_va = _tanimoto_kernel(fp_comb[va_idx], fp_comb[tr_idx])
        K_tan_te = _tanimoto_kernel(fp_comb[te_idx], fp_comb[tr_idx])

        # Fold-pure standardized CheMeleon cosine kernel (bioisosteric similarity!)
        ch_mu = ch_mat[tr_idx].mean(axis=0, keepdims=True)
        ch_sd = np.maximum(ch_mat[tr_idx].std(axis=0, keepdims=True), 1e-4)
        Z_ch = (ch_mat - ch_mu) / ch_sd
        K_bio_tr = _cosine_kernel(Z_ch[tr_idx], Z_ch[tr_idx])
        K_bio_va = _cosine_kernel(Z_ch[va_idx], Z_ch[tr_idx])
        K_bio_te = _cosine_kernel(Z_ch[te_idx], Z_ch[tr_idx])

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

            X_d = np.hstack([phys_extra, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], curated[tgt], c6a_fold[k], lsar_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats["chemeleon"], 40), (feats["oa_mega_emb"], 48), (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40), (mj_mat, 40), (fp_ecfp4, 40),
                (feats["ext_adme_ch_emb"], 32), (feats["ext_adme_mf_emb"], 32), (feats["ext_adme_gps_emb"], 32),
            ]
            if j == 4:
                svd_specs.append((feats["ext_herg_ch_emb"], 32))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=9142 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=9542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=9642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(48, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=9742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_t, tfm = _transform_y(y_eval[tr_idx, j][mj], j=j, seed=9842 + k + j)

            # Fast inside-fold L1 gain selector (n_jobs=8)
            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=23,
                min_child_samples=30, subsample=0.8, colsample_bytree=0.4, n_jobs=8, random_state=9842 + k + j, verbose=-1,
            )
            m_sel.fit(xtr[mj], y_t)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(320 if j != 3 else 240, xtr.shape[1])])

            # 1. 2-Seed Bagged XGBoost L1 (hist, exact MAE objective!)
            pv_x, pt_x = np.zeros(len(va_idx)), np.zeros(n_te)
            for si in range(2):
                mx = xgb.XGBRegressor(
                    objective="reg:absoluteerror", tree_method="hist", n_estimators=950, learning_rate=0.025,
                    max_depth=6, min_child_weight=20, subsample=0.8, colsample_bytree=0.35,
                    reg_alpha=1.0, reg_lambda=4.0, n_jobs=8, random_state=9942 + 73 * si + k + j, verbosity=0,
                )
                mx.fit(xtr[mj][:, cols], y_t)
                pv_x += _invert_y(mx.predict(xva[:, cols]), tfm, j) / 2.0
                pt_x += _invert_y(mx.predict(xte[:, cols]), tfm, j) / 2.0
            oof_xgb[va_idx, j] = pv_x
            te_xgb[:, j] += pt_x / n_folds

            # 2. Multi-Kernel Laplacian L1 + Exact Tanimoto + Bioisostere Cosine SVR!
            med = np.nanmedian(xtr[mj][:, cols].astype(np.float64), axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            xs_tr = np.where(np.isfinite(xtr[mj][:, cols]), xtr[mj][:, cols], med)
            xs_va = np.where(np.isfinite(xva[:, cols]), xva[:, cols], med)
            xs_te = np.where(np.isfinite(xte[:, cols]), xte[:, cols], med)
            ss = StandardScaler().fit(xs_tr)
            z_tr = np.clip(ss.transform(xs_tr), -5.0, 5.0)
            z_va = np.clip(ss.transform(xs_va), -5.0, 5.0)
            z_te = np.clip(ss.transform(xs_te), -5.0, 5.0)
            # Median heuristic for Laplacian L1 kernel bandwidth
            d1_tr = manhattan_distances(z_tr, z_tr)
            gam_l1 = 1.0 / max(float(np.median(d1_tr[d1_tr > 0])), 1.0)
            K_lap_tr = np.exp(-gam_l1 * d1_tr)
            K_lap_va = np.exp(-gam_l1 * manhattan_distances(z_va, z_tr))
            K_lap_te = np.exp(-gam_l1 * manhattan_distances(z_te, z_tr))

            # Blend: 55% Laplacian L1 (multimodal continuous) + 25% Exact Tanimoto (2D analog) + 20% Bioisostere Cosine!
            K_tr = 0.55 * K_lap_tr + 0.25 * K_tan_tr[np.ix_(mj, mj)] + 0.20 * K_bio_tr[np.ix_(mj, mj)]
            K_va = 0.55 * K_lap_va + 0.25 * K_tan_va[:, mj] + 0.20 * K_bio_va[:, mj]
            K_te = 0.55 * K_lap_te + 0.25 * K_tan_te[:, mj] + 0.20 * K_bio_te[:, mj]
            c_svr = 2.2 if j != 3 else 1.4
            svr = SVR(kernel="precomputed", C=c_svr, epsilon=0.05 if j != 2 else 0.03)
            svr.fit(K_tr, y_t)
            oof_lap[va_idx, j] = _invert_y(svr.predict(K_va), tfm, j)
            te_lap[:, j] += _invert_y(svr.predict(K_te), tfm, j) / n_folds

            if j == 4:
                mt = np.isfinite(herg_tier[tr_idx])
                yt_c = herg_tier[tr_idx][mt].astype(int)
                mxc = xgb.XGBClassifier(
                    objective="multi:softprob", num_class=3, tree_method="hist", n_estimators=650, learning_rate=0.025,
                    max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.35, reg_lambda=4.0,
                    n_jobs=8, random_state=9992 + k, verbosity=0,
                )
                mxc.fit(xtr[mt][:, cols], yt_c)

                kf_h = KFold(n_splits=4, shuffle=True, random_state=9992 + k)
                xgb_in = np.zeros(int(mt.sum()), dtype=np.float64)
                lap_in = np.zeros(int(mt.sum()), dtype=np.float64)
                for tr_i, va_i in kf_h.split(xtr[mt][:, cols]):
                    mx_i = xgb.XGBRegressor(
                        objective="reg:absoluteerror", tree_method="hist", n_estimators=450, learning_rate=0.03,
                        max_depth=5, min_child_weight=20, subsample=0.8, colsample_bytree=0.35, reg_lambda=4.0,
                        n_jobs=8, random_state=9992 + k, verbosity=0,
                    )
                    mx_i.fit(xtr[mt][:, cols][tr_i], y_t[tr_i])
                    xgb_in[va_i] = _invert_y(mx_i.predict(xtr[mt][:, cols][va_i]), tfm, 4)
                    s_i = SVR(kernel="precomputed", C=2.2, epsilon=0.05).fit(K_tr[np.ix_(tr_i, tr_i)], y_t[tr_i])
                    lap_in[va_i] = _invert_y(s_i.predict(K_tr[np.ix_(va_i, tr_i)]), tfm, 4)

                br_x = LogisticRegression(C=0.5, max_iter=500).fit(xgb_in.reshape(-1, 1), yt_c)
                pr_xgb_oof[va_idx] = 0.50 * br_x.predict_proba(oof_xgb[va_idx, 4:5]) + 0.50 * mxc.predict_proba(xva[:, cols])
                pr_xgb_te += (0.50 * br_x.predict_proba(pt_x.reshape(-1, 1)) + 0.50 * mxc.predict_proba(xte[:, cols])) / n_folds

                br_l = LogisticRegression(C=0.5, max_iter=500).fit(lap_in.reshape(-1, 1), yt_c)
                pr_lap_oof[va_idx] = br_l.predict_proba(oof_lap[va_idx, 4:5]).astype(np.float32)
                pr_lap_te += br_l.predict_proba(_invert_y(svr.predict(K_te), tfm, 4).reshape(-1, 1)).astype(np.float32) / n_folds

        print(f"  Wave-E XGB+Laplacian fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    for nm, oo, te, po, pt in (
        ("wave_e_xgb_l1", oof_xgb, te_xgb, pr_xgb_oof, pr_xgb_te),
        ("wave_e_laplacian_tan_svr", oof_lap, te_lap, pr_lap_oof, pr_lap_te),
    ):
        tr_m = evaluate_upgma5f_triple(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po))
        print(format_triple_line(nm, tr_m, sec=dt), flush=True)
        save_upgma5f_preds(nm, oo, te.astype(np.float32), herg_probs_all=po, herg_probs_test=pt.astype(np.float32))


if __name__ == "__main__":
    main()
