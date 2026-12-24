"""Curated Zero-Bloat Joint-L1 + C2-TabM Anchor + Quantile-Gaussian Target Scaling L2 Specialists (`l2_curated_qt_causilo`, `l2_curated_qt_kumo`).

Synthesizes the TWO biggest discoveries of Wave-D into one zero-bloat L2 champion:
1. Why `l2_causilo_adme_v2` (12-pk) hit `PPB = 0.5141` while uncurated 2,184-col Wave-D `l2_causilo_adme_v2` regressed to `0.5229`:
   - The **Joint-L1 (`111k OA + tr_idx`) + C2-TabM inner-OOF anchor** gave huge multi-task PPB/ADME leverage,
     while dumping 2,184 uncurated BindingDB/ToxCast columns into a single selector drowned out `PPB` & `RPTEC`!
2. Why `qt_chain_causilo` / `qt_chain_kumo` smashed all-time records on `HLM = 0.8333` (`-0.0204`) and `hERG = 0.5058`:
   - **Zero-bloat mechanistically curated transfer slices** + **Inside-Fold `QuantileTransformer(output_distribution="normal")`
     target scaling** + **standardized pre-SVD** + **15/15 Boltz-2 + Chai-1 `CYP3A4` + 3D `Ext-UniMol2`**!

Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer-val peeking, all anchors/scalers/SVDs/QTs fit strictly inside `tr_idx_k`).
"""

from __future__ import annotations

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
from sklearn.preprocessing import QuantileTransformer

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
from train_mech_target_specialists import TRANSFER_FILES
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_pocket_residual_experts import _inner_oof_multitask_tabm
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _load_u2_vac_cls
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")

CURATED_KEYWORDS = {
    "HLM_CLint": (
        "hlm", "rlm", "mlm", "microsome", "cl_int", "clearance", "half-life", "half_life",
        "cyp", "cp3a4", "cp2d6", "cp2c9", "cp1a2", "cp2c19", "cp2c8", "aofa", "aofb", "hyes",
        "logd", "logp", "lipo", "pka", "aqsoldb", "ksol", "logs", "pxr", "ahr",
    ),
    "MDCK-MDR1_Papp": (
        "mdck", "caco", "pampa", "pgp", "mdr1", "abcg2", "bcrp", "efflux", "papp",
        "logd", "logp", "lipo", "pka", "logs", "ksol", "aqsoldb", "vdss", "bbb", "hia",
        "cyp2d6", "cp2d6", "ppb",
    ),
    "PPB_fu": (
        "ppb", "ppbr", "protein_binding", "plasma", "albumin", "hsa", "agp", "serum", "solub",
        "logd", "logp", "lipo", "logs", "ksol", "aqsoldb", "pka", "vdss",
        "cyp2c9", "cp2c9", "cyp3a4", "cp3a4", "cyp1a2", "cp1a2", "mmp_score",
    ),
    "RPTEC_Cytotoxicity": (
        "qhts_", "hek293", "hepg2", "mmp", "cytotox", "cellloss", "viab", "mito", "oxid", "apopt",
        "tox21", "dili", "ld50", "clintox", "renal", "kidney", "nephro", "cell-prolif", "pgi50",
        "pld50", "pxr", "ahr", "sider_renal", "sider_hepato", "sider_cardiac",
        "logd", "logp", "lipo", "logs", "aqsoldb", "pka", "ppb", "herg", "cyp2c9", "cyp3a4",
    ),
    "hERG_Inhibition": (
        "herg", "kcnh2", "cyp2d6", "cp2d6", "hek293", "hepg2", "mmp", "cardiac",
        "pka", "logd", "logp", "lipo", "vdss", "ppb", "cyp3a4", "cp3a4", "pgp", "mdr1",
    ),
}


def _load_curated_slices() -> dict[str, np.ndarray]:
    loaded = []
    for fn in TRANSFER_FILES:
        p = CACHE_DIR / fn
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        if "preds" not in d or "task_names" not in d:
            continue
        loaded.append((fn, d["preds"].astype(np.float32), [str(x) for x in d["task_names"]]))
    out = {}
    for tgt, kws in CURATED_KEYWORDS.items():
        cols = []
        for fn, P, tnames in loaded:
            if "herg_central" in fn or "herg_graphgps" in fn:
                if tgt == "hERG_Inhibition":
                    cols.append(P)
                continue
            idx = [i for i, n in enumerate(tnames) if any(k in n.lower() for k in kws)]
            if idx:
                cols.append(P[:, idx])
        out[tgt] = np.hstack(cols).astype(np.float32)
        print(f"  Curated L2 slice [{tgt:18s}]: {out[tgt].shape[1]} cols", flush=True)
    return out


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    pslices = _build_pocket_slices()

    # Keep TabM anchor compact & high-SNR (core OA + Wave-2 ADME/hERG, no 2,184-col dilution!)
    oa_base_list = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    for ekp in ("oa_molformer_preds", "ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds", "ext_adme_gps_preds", "ext_herg_gps_preds", "ext_adme_u2_preds"):
        if ekp in feats:
            oa_base_list.append(feats[ekp])
    feats["oa_preds_all"] = np.hstack(oa_base_list).astype(np.float32)

    adme_dom = feats["adme_domain"].astype(np.float32)
    if "boltz2_scores_all" in feats:
        adme_dom = np.hstack([adme_dom, feats["boltz2_scores_all"]]).astype(np.float32)
    if "chai1_scores_all" in feats:
        adme_dom = np.hstack([adme_dom, feats["chai1_scores_all"]]).astype(np.float32)

    curated_slices = _load_curated_slices()
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))

    # Load clean 111k x 84 OneADMET for Joint L1 inner anchor
    oa_df = pd.read_parquet(CACHE_DIR / "oneadmet_clean.parquet")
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
    oa_fps, oa_d2, pb_fps, pb_d2 = _load_or_build_joint_feats(oa_smis, pb_smis)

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

        # Fast fold-pure Joint-L1 (4-bag, 20 ep) + C2-TabM (4-bag, 40 ep) inner anchors
        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=20, seed=5142 + k
        )
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=5142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=4, epochs=40, seed=5142 + k)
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

            X_d = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], curated_slices[tgt], c6a_fold[k]]).astype(np.float32)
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
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=5342 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=5542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=5642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(48, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=5742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([anc_tr, l1_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([anc_va, l1_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([anc_te, l1_te, X_d[te_idx], *s_te]).astype(np.float32)
            n_anc = anc_tr.shape[1] + l1_tr.shape[1]

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit = y_eval[tr_idx, j][mj].astype(np.float32)
            if j == 1:
                y_fit = np.clip(y_fit, -1.6, 1.85)
            elif j == 3:
                y_fit = np.clip(y_fit, 0.0, 99.0)
            elif j == 4:
                y_fit = np.clip(y_fit, -10.0, 105.0)

            # Use QuantileTransformer(normal) target scaling on ALL 5 targets (smashed HLM -0.020 & hERG 0.5058!)
            qt_y = QuantileTransformer(n_quantiles=min(512, len(y_fit)), output_distribution="normal", random_state=5942 + k + j)
            y_fit_q = np.clip(qt_y.fit_transform(y_fit.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=5942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_q)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.concatenate([np.arange(n_anc, dtype=np.int64), n_anc + np.argsort(-imp[n_anc:])[: min(k_budget[j] - n_anc, xtr.shape[1] - n_anc)]]))

            if j == 4:
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vq, pc_tq, qcv, qct = _predict_causilo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], seed=5942 + k, lo_cut=z_lo, hi_cut=z_hi
                )
                pk_vq, pk_tq, qkv, qkt = _predict_kumo_reg_with_qtier(
                    xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=5942 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi
                )
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_vq, pc_tq = _predict_causilo(xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], is_clf=False, seed=5942 + k)
                pk_vq, pk_tq = _predict_kumo_n(xtr[mj][:, cols], y_fit_q, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=5942 + k, num_estimators=16)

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

        print(f"  L2-Curated-QT fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("l2_curated_qt_causilo", oof_c, te_c, pr_c_oof, pr_c_te),
        ("l2_curated_qt_kumo", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(po[nov_idx][mhn])))
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q-QT LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_l2_curated_qt.csv", index=False)


if __name__ == "__main__":
    main()
