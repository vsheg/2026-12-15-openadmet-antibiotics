"""Wave-F Pillar 1: Unified 7-Fold `cf85` Full-Scale Multimodal TFMs (`wave_f_cf85_causilo`, `wave_f_cf85_kumo`).

Clean Wave-F upgrades over Wave-E:
1. Unified 7-fold Full-6,509 UPGMA d=0.68 (`85.7%` train/fold, ZERO IK14 leaks, ZERO two-split blending).
2. Exact-clone-free `cf85` external corpora (`0` IK14 & `Tc < 0.85` vs train_6509): restores 503,867 Mega-OneADMET
   proteome + 75,900 Ext-ADME/Tox21/ToxCast + 281,008 hERG-Central + 109,136 OneADMET FP-MLP + 75,900 MoLFormer-XL!
3. ALL 15/15 Boltz-2 + ALL 5/5 Chai-1 (`CYP3A4`, `hERG_KCNH2`, `MATE1_SLC47A1`, `Pgp_ABCB1`, `HSA_ALB_Site1`) + 84 3D phys
   + 7-fold LOCO local-SAR (`local_sar_7f.npz`), DROPPING proven-negative `gnina_scores`/`prolif_summary` scalar blocks!
4. Track-2 ROOT-CAUSE FIX: RAW LINEAR `hERG_Inhibition` 999-Q (`lo=30, hi=70`) + direct 3-class `hERG_Tier` (ZERO `QT(normal)` on hERG!).
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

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
import torch
from scipy.optimize import minimize_scalar

from eval_leaderboard import _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, ASSAY_BOUNDS, CACHE_DIR, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l1_joint_l2_openadmet import _featurize_chunk as _compute_fp_d2_chunk
from train_l1_joint_l2_openadmet import _fit_joint_l1_inner
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_pocket_residual_experts import _inner_oof_multitask_tabm
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _load_u2_vac_cls
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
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
    dev = torch.device("cuda")
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)

    for k_e, k_p, fn in (
        ("oa_mega_emb", "oa_mega_preds", "oneadmet_mega_chemeleon_cf85_feats.npz"),
        ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_cf85_feats.npz"),
        ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_cf85_feats.npz"),
        ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_cf85_feats.npz"),
        ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_cf85_feats.npz"),
    ):
        pf = CACHE_DIR / fn
        assert pf.exists(), f"Missing {pf} — run pretrain_ext_cf85.py first!"
        d_ = np.load(pf)
        feats[k_e] = d_["emb"].astype(np.float32)
        feats[k_p] = d_["preds"].astype(np.float32)
        print(f"[Wave-F Pillar 1] Loaded cf85 cache: {fn} preds={feats[k_p].shape} emb={feats[k_e].shape}", flush=True)
    feats["oa_chemeleon_emb"] = feats["ext_adme_ch_emb"]
    feats["oa_molformer_emb"] = feats["ext_adme_mf_emb"]
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)

    c6a_fold = np.load(CACHE_DIR / "c6a_upgma7f.npz")["c6a_fold"]
    lsar_fold = np.load(CACHE_DIR / "local_sar_7f.npz")["local_sar_fold"]
    pslices = _build_pocket_slices()

    # Omit oa_mega_preds here since _build_mega_tabm_fold already appends feats["oa_mega_preds"]!
    feats["oa_preds_all"] = np.hstack([
        feats["oa_fp_mlp_preds"], feats["ext_adme_ch_preds"],
        feats["ext_herg_ch_preds"], feats["ext_adme_mf_preds"],
    ]).astype(np.float32)

    adme_dom = feats["adme_domain"].astype(np.float32)
    for k_sc in ("boltz2_scores_all", "chai1_scores_all"):
        if k_sc in feats:
            adme_dom = np.hstack([adme_dom, feats[k_sc]]).astype(np.float32)

    curated_slices = load_cf85_curated_slices()
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    print(f"[Wave-F Pillar 1] Boltz2={len(b2_emb_keys)} | Chai1={len(c1_emb_keys)} | adme_dom+cofold={adme_dom.shape[1]}", flush=True)

    oa_pq = CACHE_DIR / "oneadmet_clean_cf85.parquet"
    oa_df = pd.read_parquet(oa_pq)
    oa_tasks = [c for c in oa_df.columns if c not in ("ik14", "SMILES")]
    oa_y_raw = oa_df[oa_tasks].to_numpy(dtype=np.float32)
    oa_med = np.nanmedian(oa_y_raw, axis=0).astype(np.float32)
    oa_sc = np.maximum(np.nanmean(np.abs(oa_y_raw - oa_med[None, :]), axis=0).astype(np.float32), 1e-3)
    oa_obs = np.isfinite(oa_y_raw)
    oa_yz = np.clip(np.where(oa_obs, (oa_y_raw - oa_med[None, :]) / oa_sc[None, :], 0.0), -10.0, 10.0).astype(np.float32)
    oa_tw = np.clip((3000.0 / np.maximum(oa_obs.sum(0), 100.0)) ** 0.35, 0.5, 2.5).astype(np.float32)
    for j, c in enumerate(oa_tasks):
        if any(k in c.lower() for k in ("ppb_human", "mdck", "microsome", "herg", "kcnh2", "cyp3a4", "cyp2d6", "cyp2c9", "cp3a4", "cp2d6", "cp2c9", "aofa", "aofb", "hyes", "mdr1", "abcg2", "caco", "pampa", "logd74", "cell-prolif", "pgi50", "renal")):
            oa_tw[j] *= 1.8
    oa_tw_t = torch.from_numpy(oa_tw).to(dev)

    oa_smis = oa_df["SMILES"].astype(str).tolist()
    pb_smis = data["train_df"]["SMILES"].astype(str).tolist() + data["test_df"]["SMILES"].astype(str).tolist()
    all_need = oa_smis + pb_smis
    chks = [all_need[i : i + 2048] for i in range(0, len(all_need), 2048)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(_compute_fp_d2_chunk, chks))
    all_fp = np.vstack([r[0] for r in res])
    all_d2 = np.vstack([r[1] for r in res])
    oa_fps, pb_fps = all_fp[: len(oa_smis)], all_fp[len(oa_smis) :]
    oa_d2, pb_d2 = all_d2[: len(oa_smis)], all_d2[len(oa_smis) :]

    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(arr)
        out = np.full_like(arr, np.nan, dtype=np.float32)
        out[fin] = (np.sign(arr[fin]) * np.log1p(np.abs(arr[fin]))).astype(np.float32)
        return out

    def _norm_d2(arr: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
        x_log = _signed_log1p(arr)
        x_imp = np.where(np.isfinite(x_log), x_log, med[None, :])
        return np.clip((x_imp - med[None, :]) / iqr[None, :], -6.0, 6.0).astype(np.float32)

    d2_log_oa = _signed_log1p(oa_d2)
    d2_med = np.where(np.isfinite(np.nanmedian(d2_log_oa, axis=0)), np.nanmedian(d2_log_oa, axis=0), 0.0).astype(np.float32)
    d2_imp = np.where(np.isfinite(d2_log_oa), d2_log_oa, d2_med[None, :])
    d2_iqr = np.maximum(np.nanpercentile(d2_imp, 75, axis=0) - np.nanpercentile(d2_imp, 25, axis=0), 1e-2).astype(np.float32)
    X_oa_t = torch.from_numpy(np.hstack([oa_fps.astype(np.float32), _norm_d2(oa_d2, d2_med, d2_iqr)]))
    X_pb_t = torch.from_numpy(np.hstack([pb_fps.astype(np.float32), _norm_d2(pb_d2, d2_med, d2_iqr)]))
    y_oa_t = torch.from_numpy(oa_yz)
    m_oa_t = torch.from_numpy(oa_obs.astype(np.float32))
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa, d2_imp, all_fp, all_d2, oa_df
    gc.collect()

    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    # Drop proven-negative `gnina_scores` and `prolif_summary` scalar blocks!
    feats["dock_phys_all"] = np.hstack([
        feats["drugclip_sims"], feats["sand_sims"], feats["u2_dock_shifts"], adme_dom,
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    k_budget = (260, 290, 340, 240, 300)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_c_oof, clf_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_k_oof, clf_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=20, seed=7142 + k
        )
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=7142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=4, epochs=40, seed=7142 + k)
        del xm_tr, xm_va, xm_te

        m_hlm = np.isfinite(y_eval[tr_idx, 0])
        res_tl = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_eval[tr_idx, 0][m_hlm] - _tl1p_transform(anc_tr[m_hlm, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5), method="bounded",
        )
        b_hlm_k = float(res_tl.x)
        for a in (anc_tr, anc_va, anc_te):
            a[:, 0] = _tl1p_transform(a[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
            a[:, 3] = np.clip(a[:, 3], 0.0, 99.0)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            mj_mat = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA[tgt]]).astype(np.float32)
            # Clean pocket physics WITHOUT proven-negative `gnina_scores` and `prolif_summary` scalars!
            pocket_phys = np.hstack([
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            X_d = np.hstack([
                adme_dom, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])],
                feats["rdkit_2d"], curated_slices[tgt], c6a_fold[k], lsar_fold[k],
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
                (feats["fp_ecfp4"], 40),
            ]
            if j == 4:
                svd_specs.append((feats["ext_herg_ch_emb"], 36))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=7342 + 13 * si + k + j)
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

            if j == 3:
                xtr = np.hstack([X_d[tr_idx], *s_tr, anc_tr, l1_tr[:, :8]]).astype(np.float32)
                xva = np.hstack([X_d[va_idx], *s_va, anc_va, l1_va[:, :8]]).astype(np.float32)
                xte = np.hstack([X_d[te_idx], *s_te, anc_te, l1_te[:, :8]]).astype(np.float32)
                n_pin = 0
            else:
                xtr = np.hstack([anc_tr, l1_tr[:, :8], l1_tr[:, 8:], X_d[tr_idx], *s_tr]).astype(np.float32)
                xva = np.hstack([anc_va, l1_va[:, :8], l1_va[:, 8:], X_d[va_idx], *s_va]).astype(np.float32)
                xte = np.hstack([anc_te, l1_te[:, :8], l1_te[:, 8:], X_d[te_idx], *s_te]).astype(np.float32)
                n_pin = 13

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=7942 + k + j)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=7942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_t)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            if n_pin > 0:
                cols = np.sort(np.concatenate([np.arange(n_pin, dtype=np.int64), n_pin + np.argsort(-imp[n_pin:])[: min(k_budget[j] - n_pin, xtr.shape[1] - n_pin)]]))
            else:
                cols = np.sort(np.argsort(-imp)[: min(k_budget[j], xtr.shape[1])])

            if j == 4:
                # TRACK-2 FIX: RAW LINEAR 999-Q (lo=30.0, hi=70.0) + direct 3-class hERG_Tier (ZERO QT distortion!)
                pc_vt, pc_tt, qcv, qct = _predict_causilo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], seed=7942 + k, lo_cut=30.0, hi_cut=70.0
                )
                pk_vt, pk_tt, qkv, qkt = _predict_kumo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=7942 + k, num_estimators=16, lo_cut=30.0, hi_cut=70.0
                )
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds

                mt_h = np.isfinite(herg_tier[tr_idx])
                yh_cls = herg_tier[tr_idx][mt_h].astype(int)
                ccv, cct = _predict_causilo(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, seed=7942 + k)
                ckv, ckt = _predict_kumo_n(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, model_cache=kumo_cache, seed=7942 + k, num_estimators=16)
                clf_c_oof[va_idx] = ccv
                clf_c_te += cct / n_folds
                clf_k_oof[va_idx] = ckv
                clf_k_te += ckt / n_folds
            else:
                pc_vt, pc_tt = _predict_causilo(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, seed=7942 + k)
                pk_vt, pk_tt = _predict_kumo_n(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=7942 + k, num_estimators=16)

            oof_c[va_idx, j] = wave_f_invert_y(pc_vt, tfm, j)
            te_c[:, j] += wave_f_invert_y(pc_tt, tfm, j) / n_folds
            oof_k[va_idx, j] = wave_f_invert_y(pk_vt, tfm, j)
            te_k[:, j] += wave_f_invert_y(pk_tt, tfm, j) / n_folds

        print(f"  [Wave-F Pillar 1] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    rows = []
    for nm, oo, te, po, pt, co, ct in (
        ("wave_f_cf85_causilo", oof_c, te_c, pr_c_oof, pr_c_te, clf_c_oof, clf_c_te),
        ("wave_f_cf85_kumo", oof_k, te_k, pr_k_oof, pr_k_te, clf_k_oof, clf_k_te),
    ):
        q = evaluate_upgma7f_quad(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po))
        print(format_quad_line(nm + " [999Q]", q, sec=dt), flush=True)
        qc = evaluate_upgma7f_quad(oo, data, probs_all=co, tier_pred=bayes_expected_mcc_decode(co))
        print(format_quad_line(nm + " [CLF ]", qc), flush=True)
        save_wave_f_preds(nm, oo, te.astype(np.float32), herg_probs_all=po, herg_probs_test=pt.astype(np.float32), herg_probs_clf_all=co, herg_probs_clf_test=ct.astype(np.float32))
        rows.append({"model": nm, **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "HiIW_LL": q["HiIW"]["hERG_LL"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"], "Nov824_MCC": q["Nov824"]["hERG_MCC"]})
    pd.DataFrame(rows).to_csv(EXP_DIR / "metrics_wave_f_pillar1.csv", index=False)


if __name__ == "__main__":
    main()
