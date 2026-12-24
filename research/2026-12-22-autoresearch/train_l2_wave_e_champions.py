"""Wave-E Bug-Fixed Per-Target-Transform Curated L2 Champions (`wave_e_l2_causilo`, `wave_e_l2_kumo`).

Fixes ALL FOUR smoking-gun bugs uncovered by Wave-E forensics + DeepInvestigator:
1. **Fixes `n_anc = 97` Budget Hijack Bug -> `n_anc = 13`!** Only `5 TabM + 5 L1_PB + 3 L1_tier` are kept pinned;
   the 84 OneADMET L1 columns compete fairly in L1 gain selection instead of locking 60.6% of RPTEC's budget!
2. **Per-Endpoint Optimal Target Transforms:**
   - `HLM`, `MDCK`, `hERG`: inside-fold `QuantileTransformer(output_distribution="normal")` clipped `[-3.8, 3.8]` +
     exact `(z_30, z_70)` 999-quantile `hERG_Tier` posteriors!
   - `PPB`: **raw `log10(fu)` (`k = 340`)** — cures `QT(normal)`'s `29.5x` Q1 Jacobian distortion!
   - `RPTEC`: **ZERO FORCED ANCHORS + `log1p(clip(y, 0, 99))` -> `expm1` (`k = 240`)** — restores the exact `causilo_mega 0.8489`
     recipe (`-0.0175` RAE over linear) upgraded with 15/15 Boltz-2 + 3/5 Chai-1 (`CYP3A4`, `hERG_KCNH2`, `MATE1_SLC47A1`)
     + `adme_domain_v2` + restored `fang_PPB`/`exp_MGMB`/`oneadmet_*` + restored `chemeleon`/`oa_mega_emb`/`fp_ecfp4`/`prolif_res_csr` SVDs!
3. **De-Memorized External Transfer Features (`--demem`):** Uses `*_demem_feats.npz` and `oneadmet_clean_demem.parquet`
   (0 IK14 & `max_tr_tc < 0.50` against ALL 6,509 train mols, deduplicated `maom_hlm_stab`) so Boltz-2, Chai-1, 3D geometry,
   and `adme_domain_v2` receive honest out-of-sample feature weight (curing the `0.85` HLM/hERG calibration slope)!
4. Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer-val peeking).
"""

from __future__ import annotations

import argparse
import gc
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
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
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
from train_l1_joint_l2_openadmet import _fit_joint_l1_inner, _load_or_build_joint_feats
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier, _predict_tabfm
from train_pocket_residual_experts import _inner_oof_multitask_tabm
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _load_u2_vac_cls
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from train_wave_e_cpu_families import _invert_y, _transform_y, load_fixed_curated_slices
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

warnings.filterwarnings("ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demem", action="store_true", help="Use de-memorized external transfer features & oneadmet_clean_sym50.parquet")
    ap.add_argument("--upgma5f", action="store_true", help="Train on canonical C2_UPGMA_d68_Full5F 5-fold full-6509 split")
    ap.add_argument("--with-tabfm", action="store_true", help="Also train Google TabFM 1.0 as a 3rd independent TFM architecture")
    args = ap.parse_args()
    tag = "wave_e_demem" if args.demem else "wave_e_l2"

    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_upgma5f_data() if args.upgma5f else load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=not args.demem)
    if args.demem:
        for k_e, k_p, fn in (
            ("oa_mega_emb", "oa_chemeleon_preds", "oneadmet_chemeleon_demem_feats.npz"),
            ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_demem_feats.npz"),
            ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_demem_feats.npz"),
            ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_demem_feats.npz"),
            ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_demem_feats.npz"),
            ("ext_adme_gps_emb", "ext_adme_gps_preds", "ext_adme_graphgps_demem_feats.npz"),
        ):
            pf = CACHE_DIR / fn
            assert pf.exists(), f"--demem requires {pf} — run pretrain_ext_demem.py first!"
            d_ = np.load(pf)
            feats[k_e] = d_["emb"].astype(np.float32)
            feats[k_p] = d_["preds"].astype(np.float32)
            print(f"[{tag}] Loaded strictly sym50 de-memorized cache: {fn}", flush=True)
        feats["oa_mega_preds"] = feats["oa_chemeleon_preds"]
        feats["oa_chemeleon_emb"] = feats["oa_mega_emb"]
        if "ext_adme_mf_emb" in feats:
            feats["oa_molformer_emb"] = feats["ext_adme_mf_emb"]
    else:
        dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
        feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
        feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
        p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
        if p_mmf.exists():
            feats["oa_mega_mf_emb"] = np.load(p_mmf)["emb"].astype(np.float32)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / ("c6a_upgma5f.npz" if args.upgma5f else "c6a_per_fold.npz"))["c6a_fold"]
    p_lsar = CACHE_DIR / "local_sar_upgma5f.npz"
    lsar_fold = np.load(p_lsar)["local_sar_fold"] if (args.upgma5f and p_lsar.exists()) else None
    pslices = _build_pocket_slices()

    oa_base_list = [feats[k] for k in ("oa_chemeleon_preds", "oa_fp_mlp_preds", "oa_molformer_preds", "ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds", "ext_adme_gps_preds", "ext_herg_gps_preds", "ext_adme_u2_preds") if k in feats]
    feats["oa_preds_all"] = np.hstack(oa_base_list).astype(np.float32)

    adme_dom = feats["adme_domain"].astype(np.float32)
    if "boltz2_scores_all" in feats:
        adme_dom = np.hstack([adme_dom, feats["boltz2_scores_all"]]).astype(np.float32)
    if "chai1_scores_all" in feats:
        adme_dom = np.hstack([adme_dom, feats["chai1_scores_all"]]).astype(np.float32)

    curated_slices = load_fixed_curated_slices(use_demem=args.demem)
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    print(f"[{tag}] Boltz2={len(b2_emb_keys)} | Chai1={len(c1_emb_keys)} | adme_dom+cofold={adme_dom.shape[1]}", flush=True)

    if args.demem:
        oa_pq = CACHE_DIR / "oneadmet_clean_sym50.parquet"
        assert oa_pq.exists(), f"--demem requires {oa_pq}"
    else:
        oa_pq = CACHE_DIR / "oneadmet_clean.parquet"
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
    # Reuse cached joint feats when sizes match, else compute cleanly in memory
    if len(oa_smis) == 111031:
        oa_fps, oa_d2, pb_fps, pb_d2 = _load_or_build_joint_feats(oa_smis, pb_smis)
    else:
        from train_l1_joint_l2_openadmet import _featurize_chunk as _compute_fp_d2_chunk
        from concurrent.futures import ProcessPoolExecutor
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
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa, d2_imp
    gc.collect()

    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"], adme_dom,
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    # Crisp per-target budgets: PPB k=340 (raw log10), RPTEC k=240 (ZERO forced anchors + log1p!), HLM/MDCK/hERG QT(normal)
    k_budget = (260, 290, 340, 240, 300)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_t, te_t = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_t_oof, pr_t_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}
    tabfm_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=20, seed=6142 + k
        )
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=6142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=4, epochs=40, seed=6142 + k)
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
            pocket_phys = np.hstack([
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            xd_parts = [adme_dom, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], curated_slices[tgt], c6a_fold[k]]
            if lsar_fold is not None:
                xd_parts.append(lsar_fold[k])
            X_d = np.hstack(xd_parts).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            # Restored chemeleon, oa_mega_emb, oa_mega_mf_emb, fp_ecfp4, prolif_res_csr + all Wave-D/E SVDs!
            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats["chemeleon"], 40),
                (feats["oa_mega_emb"], 48),
                (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40),
                (mj_mat, 40),
                (feats["fp_ecfp4"], 40),
            ]
            for ek in ("oa_mega_mf_emb", "ext_adme_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_adme_u2_emb"):
                if ek in feats:
                    svd_specs.append((feats[ek], 32))
            if j == 4:
                for ek in ("ext_herg_ch_emb", "ext_herg_gps_emb"):
                    if ek in feats:
                        svd_specs.append((feats[ek], 32))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=6342 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=6542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=6642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(64, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=6742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            # BUG FIX #1: On RPTEC (j=3), ZERO forced anchors (pure direct recipe like causilo_mega 0.8489!);
            # on HLM/MDCK/PPB/hERG, pin ONLY the 13 PhareBio anchors (5 TabM + 5 L1_PB + 3 L1_tier), NEVER 97!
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
            y_fit_t, tfm = _transform_y(y_eval[tr_idx, j][mj], j=j, seed=6942 + k + j)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=6942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_t)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            if n_pin > 0:
                cols = np.sort(np.concatenate([np.arange(n_pin, dtype=np.int64), n_pin + np.argsort(-imp[n_pin:])[: min(k_budget[j] - n_pin, xtr.shape[1] - n_pin)]]))
            else:
                cols = np.sort(np.argsort(-imp)[: min(k_budget[j], xtr.shape[1])])

            if j == 4:
                qt_y = tfm[1]
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vt, pc_tt, qcv, qct = _predict_causilo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], seed=6942 + k, lo_cut=z_lo, hi_cut=z_hi
                )
                pk_vt, pk_tt, qkv, qkt = _predict_kumo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=6942 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi
                )
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_vt, pc_tt = _predict_causilo(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, seed=6942 + k)
                pk_vt, pk_tt = _predict_kumo_n(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=6942 + k, num_estimators=16)

            oof_c[va_idx, j] = _invert_y(pc_vt, tfm, j)
            te_c[:, j] += _invert_y(pc_tt, tfm, j) / n_folds
            oof_k[va_idx, j] = _invert_y(pk_vt, tfm, j)
            te_k[:, j] += _invert_y(pk_tt, tfm, j) / n_folds

            if args.with_tabfm:
                pt_vt, pt_tt = _predict_tabfm(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=tabfm_cache, seed=6942 + k)
                oof_t[va_idx, j] = _invert_y(pt_vt, tfm, j)
                te_t[:, j] += _invert_y(pt_tt, tfm, j) / n_folds
                if j == 4:
                    mt_h = np.isfinite(herg_tier[tr_idx])
                    qtv, qtt = _predict_tabfm(xtr[mt_h][:, cols], herg_tier[tr_idx][mt_h].astype(int), xva[:, cols], xte[:, cols], is_clf=True, model_cache=tabfm_cache, seed=6942 + k)
                    pr_t_oof[va_idx] = qtv
                    pr_t_te += qtt / n_folds

        print(f"  [{tag}] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    save_list = [
        (f"{tag}_causilo", oof_c, te_c, pr_c_oof, pr_c_te),
        (f"{tag}_kumo", oof_k, te_k, pr_k_oof, pr_k_te),
    ]
    if args.with_tabfm:
        save_list.append((f"{tag}_tabfm", oof_t, te_t, pr_t_oof, pr_t_te))
    for nm, oo, te, po, pt in save_list:
        if args.upgma5f:
            tr_m = evaluate_upgma5f_triple(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po))
            print(format_triple_line(nm, tr_m, sec=dt), flush=True)
            save_upgma5f_preds(nm, oo, te.astype(np.float32), herg_probs_all=po, herg_probs_test=pt.astype(np.float32))
            rows.append({"model": nm, **tr_m["TestIW"], "All6509_MA_RAE": tr_m["All6509"]["MA_RAE"], "Nov824_MA_RAE": tr_m["Nov824"]["MA_RAE"]})
        else:
            m = evaluate_novel_oof(oo[nov_idx], data)
            ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
            bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(po[nov_idx][mhn])))
            print(format_metrics_line(nm, m, sec=dt) + f" | 999Q LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
            save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
            rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / f"metrics_{tag}{'_upgma5f' if args.upgma5f else ''}.csv", index=False)


if __name__ == "__main__":
    main()
