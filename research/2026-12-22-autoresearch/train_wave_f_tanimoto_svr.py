"""Wave-F Pillar 5: Unified 7-Fold CPU Exact ECFP4+AtomPair Tanimoto + Multimodal RBF Kernel SVR (`wave_f_tanimoto_mm_svr`).

Clean minimal non-TFM kernel pillar (DROPS negative-LOO LightGBM & CatBoost; DROPS proven-negative `gnina_scores`/`prolif_summary`):
- Hybrid `65% Multimodal RBF + 35% Exact ECFP4+AtomPair Tanimoto` kernel SVR across `cf85` + 15/15 Boltz-2 + 5/5 Chai-1
  + 7-fold LOCO local-SAR + `c6a_upgma7f`.
- Uses `wave_f_transform_y` (RAW LINEAR `hERG`!) + calibrated inner-OOF LogisticRegression `hERG_Tier` probability bridge.
"""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_finetune_gnn import _cluster_inner_folds
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from train_wave_e_cpu_families import _rbf_kernel, _tanimoto_kernel
from wave_f_utils import (
    evaluate_upgma7f_quad,
    format_quad_line,
    load_cf85_curated_slices,
    load_upgma7f_data,
    save_wave_f_preds,
    wave_f_invert_y,
    wave_f_transform_y,
)

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    for k_e, k_p, fn in (
        ("oa_mega_emb", "oa_mega_preds", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_cf85_feats.npz"),
        ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_cf85_feats.npz"),
        ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_cf85_feats.npz"),
        ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_cf85_feats.npz"),
    ):
        d_ = np.load(CACHE_DIR / fn)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)

    c6a_fold = np.load(CACHE_DIR / "c6a_upgma7f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_7f.npz")["local_sar_fold"]
    pslices = _build_pocket_slices()
    curated = load_cf85_curated_slices()

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"]]
    for k_sc in ("boltz2_scores_all", "chai1_scores_all"):
        if k_sc in feats:
            phys_list.append(feats[k_sc])
    phys_extra = np.hstack(phys_list).astype(np.float32)
    print(f"[Wave-F Pillar 5 SVR] Boltz2={len(b2_emb_keys)} Chai1={len(c1_emb_keys)} phys={phys_extra.shape[1]}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    fp_ecfp4 = feats["fp_ecfp4"].astype(np.float32)
    fp_ap = feats["fp_atompair"].astype(np.float32)
    fp_comb = np.hstack([fp_ecfp4, fp_ap * 0.5]).astype(np.float32)

    oof_svr, te_svr = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_svr_oof, pr_svr_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        K_tan_tr = _tanimoto_kernel(fp_comb[tr_idx], fp_comb[tr_idx])
        K_tan_va = _tanimoto_kernel(fp_comb[va_idx], fp_comb[tr_idx])
        K_tan_te = _tanimoto_kernel(fp_comb[te_idx], fp_comb[tr_idx])

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            pocket_phys = np.hstack([
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([
                phys_extra, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])],
                feats["rdkit_2d"], curated[tgt], c6a_fold[k], lsar_fold[k],
            ]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats["chemeleon"], 40),
                (feats["oa_mega_emb"], 48),
                (feats["ext_adme_ch_emb"], 36),
                (feats["ext_adme_mf_emb"], 32),
                (feats["oa_fp_mlp_emb"], 24),
                (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40),
                (mj_mat, 40),
                (fp_ecfp4, 40),
            ]
            if j == 4:
                svd_specs.append((feats["ext_herg_ch_emb"], 36))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=7142 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=7542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=7642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                all_c1 = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
                a, b, c = _svd_std_block(all_c1, tr_idx, va_idx, te_idx, nc=min(64, all_c1.shape[1] - 1), seed=7742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=7842 + k + j)

            # Fast 2-seed gain feature selector for top-320 high-SNR dims
            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for si in (0, 1):
                ml = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=7942 + 41 * si + k + j, verbose=-1,
                )
                ml.fit(xtr[mj], y_t)
                imp += ml.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(320 if j != 3 else 240, xtr.shape[1])])

            med = np.nanmedian(xtr[mj][:, cols].astype(np.float64), axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            xs_tr = np.where(np.isfinite(xtr[mj][:, cols]), xtr[mj][:, cols], med)
            xs_va = np.where(np.isfinite(xva[:, cols]), xva[:, cols], med)
            xs_te = np.where(np.isfinite(xte[:, cols]), xte[:, cols], med)
            ss = StandardScaler().fit(xs_tr)
            z_tr = np.clip(ss.transform(xs_tr), -5.0, 5.0)
            z_va = np.clip(ss.transform(xs_va), -5.0, 5.0)
            z_te = np.clip(ss.transform(xs_te), -5.0, 5.0)
            gam = 1.0 / (z_tr.shape[1] * 1.2)
            K_tr = 0.65 * _rbf_kernel(z_tr, z_tr, gam) + 0.35 * K_tan_tr[np.ix_(mj, mj)]
            K_va = 0.65 * _rbf_kernel(z_va, z_tr, gam) + 0.35 * K_tan_va[:, mj]
            K_te = 0.65 * _rbf_kernel(z_te, z_tr, gam) + 0.35 * K_tan_te[:, mj]

            if j == 4:
                # Raw linear hERG scale (~0-100): rescale C & epsilon cleanly to match linear % units!
                svr = SVR(kernel="precomputed", C=25.0, epsilon=1.5)
            else:
                svr = SVR(kernel="precomputed", C=2.0 if j != 3 else 1.2, epsilon=0.05 if j != 2 else 0.03)
            svr.fit(K_tr, y_t)
            pv = wave_f_invert_y(svr.predict(K_va), tfm, j)
            pt = wave_f_invert_y(svr.predict(K_te), tfm, j)
            oof_svr[va_idx, j] = pv
            te_svr[:, j] += pt / n_folds

            if j == 4:
                mt = np.isfinite(herg_tier[tr_idx])
                yt_c = herg_tier[tr_idx][mt].astype(int)
                # Cluster-disjoint 4-fold inner-OOF calibrated LogisticRegression bridge (ZERO same-cluster analog leak!)
                sub_h = _cluster_inner_folds(tr_idx[mt], cluster_ids, n_sub=4, seed=8242 + k)
                svr_in = np.zeros(int(mt.sum()), dtype=np.float64)
                y_mt = np.clip(y_eval[tr_idx, 4][mt], -10.0, 105.0)
                if np.array_equal(mt, mj):
                    K_mt = K_tr
                else:
                    xs_m = np.where(np.isfinite(xtr[mt][:, cols]), xtr[mt][:, cols], med)
                    z_m = np.clip(ss.transform(xs_m), -5.0, 5.0)
                    K_mt = 0.65 * _rbf_kernel(z_m, z_m, gam) + 0.35 * K_tan_tr[np.ix_(mt, mt)]
                for s in range(4):
                    tr_i, va_i = np.flatnonzero(sub_h != s), np.flatnonzero(sub_h == s)
                    s_in = SVR(kernel="precomputed", C=25.0, epsilon=1.5).fit(K_mt[np.ix_(tr_i, tr_i)], y_mt[tr_i])
                    svr_in[va_i] = s_in.predict(K_mt[np.ix_(va_i, tr_i)])
                br = LogisticRegression(C=0.5, max_iter=500).fit(svr_in.reshape(-1, 1), yt_c)
                pr_svr_oof[va_idx] = br.predict_proba(pv.reshape(-1, 1)).astype(np.float32)
                pr_svr_te += br.predict_proba(pt.reshape(-1, 1)).astype(np.float32) / n_folds

        print(f"  [Wave-F Pillar 5 SVR] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    q = evaluate_upgma7f_quad(oof_svr, data, probs_all=pr_svr_oof, tier_pred=bayes_expected_mcc_decode(pr_svr_oof))
    print(format_quad_line("wave_f_tanimoto_mm_svr", q, sec=time.monotonic() - t0), flush=True)
    save_wave_f_preds("wave_f_tanimoto_mm_svr", oof_svr, te_svr.astype(np.float32), herg_probs_all=pr_svr_oof, herg_probs_test=pr_svr_te.astype(np.float32))
    pd.DataFrame([{"model": "wave_f_tanimoto_mm_svr", **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "HiIW_LL": q["HiIW"]["hERG_LL"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"], "Nov824_MCC": q["Nov824"]["hERG_MCC"]}]).to_csv(EXP_DIR / "metrics_wave_f_pillar5.csv", index=False)


if __name__ == "__main__":
    main()
