"""Upgraded Joint L1 -> L2 v2 + ADME-Domain Physics + Mega-MoLFormer + TL1p-Debiased Residual + 999-Quantile hERG_Tier.

Strictly nested 7-fold pure-novel Butina CV (ZERO outer-val peeking, ZERO OneADMET leakage):
1. Adds `adme_domain_feats.npz` (126 zero-leakage CYP metabolic sites, CAD/protonation, imhb_count, PAINS/Brenk alerts,
   3D ETKDGv3 conformer entropy, row-centered 15-pocket GNINA selectivity).
2. Auto-incorporates `oneadmet_mega_molformer_feats.npz` (506k x 300 Mega-MoLFormer) + `oneadmet_chemberta_feats.npz`
   (84-task CYP-fixed) + `oneadmet_mega_chemeleon_feats.npz` (300-task Mega-CheMeleon).
3. Breakthrough #1 (HLM Residual Censoring Fix): Strictly inside fold k, fits 1-param TL-1p (`b_k`) on inner-OOF
   C2 TabM anchor's HLM predictions BEFORE forming `r_j = y_j - TL1p(anc_tr[:, 0], b_k)` so the residual TFM models
   pure CYP/docking chemistry instead of undoing C2 censoring!
4. Breakthrough #2 (RPTEC Per-Target Feature Sparsity): Uses per-target `k_feat` (`200` on lower-SNR RPTEC, `280` on HLM,
   `350` on MDCK/PPB/hERG) to prevent TFM attention dilution on RPTEC.
5. Breakthrough #3 (999-Quantile Kumo Continuous-to-Tier hERG_Tier Extraction): Extracts exact calibrated posterior
   `P(Y_inh < 30%)`, `P(30% <= Y_inh < 70%)`, `P(Y_inh >= 70%)` directly from Kumo-Tabular Large's 999 quantiles
   (`q001..q999`) for `hERG_Inhibition` (`j=4`), preserving full continuous `% inhibition` information!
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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
import sdm

from eval_leaderboard import _tl1p_transform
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
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l1_joint_l2_openadmet import _fit_joint_l1_inner, _load_or_build_joint_feats
from train_new_tfms import _impute_median, _predict_causilo, _predict_causilo_reg_with_qtier
from train_pocket_residual_experts import _inner_oof_multitask_tabm
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _load_u2_vac_cls
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")


def _predict_kumo_reg_with_qtier(
    xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, xte: np.ndarray,
    model_cache: dict, seed: int = 42, num_estimators: int = 16,
    lo_cut: float = 30.0, hi_cut: float = 70.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Kumo-Tabular Large regression and return (q500_va, q500_te, qtier_probs_va, qtier_probs_te)."""
    dev = torch.device("cuda")
    xtr, xva, xte = _impute_median(xtr, xva, xte)
    if "reg" not in model_cache:
        model_cache["reg"] = sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device=dev)
    model = model_cache["reg"]

    n_tr, n_va = len(xtr), len(xva)
    x_all = np.vstack([xtr, xva, xte]).astype(np.float32)
    cols = [f"f{i}" for i in range(x_all.shape[1])]
    df_x = pd.DataFrame(x_all, columns=cols)
    tbl_x = sdm.TableTensor.from_pandas(df_x, stypes={c: "numerical" for c in cols}, device=dev)
    tbl_y = sdm.TableTensor.from_pandas(pd.DataFrame({"y": ytr.astype(np.float32)}), stypes={"y": "numerical"}, device=dev)["y"]

    gen = torch.Generator(device=dev).manual_seed(seed)
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:],
                num_estimators=num_estimators, estimator_batch_size=1, generator=gen,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:],
                num_estimators=num_estimators, estimator_batch_size=1, offload="cpu", generator=gen,
            )

    df_o = out.to_pandas()
    q_mat = df_o.to_numpy(dtype=np.float32)  # (n_va + n_te, 999)
    med = df_o["q500"].to_numpy(dtype=np.float32) if "q500" in df_o.columns else np.median(q_mat, axis=1)

    # Exact calibrated probabilities P(Y < 30), P(30 <= Y < 70), P(Y >= 70) from 999 quantiles
    p0 = (q_mat < lo_cut).mean(axis=1)
    p2 = (q_mat >= hi_cut).mean(axis=1)
    p1 = np.clip(1.0 - p0 - p2, 0.0, 1.0)
    probs = np.clip(np.column_stack([p0, p1, p2]).astype(np.float32), 1e-4, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    return med[:n_va], med[n_va:], probs[:n_va], probs[n_va:]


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

    # Keep feats["oa_preds_all"] WITHOUT oa_mega_preds so _build_mega_tabm_fold doesn't duplicate 300 cols!
    oa_base_list = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_base_list.append(feats["oa_molformer_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_base_list.append(np.load(p_cb)["preds"].astype(np.float32))
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    has_mmf = p_mmf.exists()
    if has_mmf:
        d_mmf = np.load(p_mmf)
        oa_base_list.append(d_mmf["preds"].astype(np.float32))
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)
        print(f"Loaded Mega-MoLFormer transfer features: preds={d_mmf['preds'].shape}, emb={d_mmf['emb'].shape}", flush=True)
    for ekp in ("ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds", "oa_mega_gps_preds", "ext_adme_gps_preds", "ext_herg_gps_preds", "ext_adme_u2_preds"):
        if ekp in feats:
            oa_base_list.append(feats[ekp])
            print(f"Loaded External ADME/Tox/hERG transfer block: {ekp}={feats[ekp].shape}", flush=True)
    feats["oa_preds_all"] = np.hstack(oa_base_list).astype(np.float32)
    oa_all_preds = np.hstack([feats["oa_mega_preds"], feats["oa_preds_all"]]).astype(np.float32)

    adme_dom = feats["adme_domain"].astype(np.float32)
    b2_all = feats.get("boltz2_scores_all")
    if b2_all is not None:
        adme_dom = np.hstack([adme_dom, b2_all]).astype(np.float32)
        print(f"Included Boltz-2 co-folding scores: {b2_all.shape}", flush=True)
    c1_all = feats.get("chai1_scores_all")
    if c1_all is not None:
        adme_dom = np.hstack([adme_dom, c1_all]).astype(np.float32)
        print(f"Included Chai-1 co-folding scores: {c1_all.shape}", flush=True)
    print(f"Loaded ADME-domain+Boltz2 features: {adme_dom.shape} | Total OA transfer preds: {oa_all_preds.shape}", flush=True)

    # Load upgraded 111k x 84 clean OneADMET for Joint L1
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

    # Fixed _norm_d2: transform finite values first, THEN impute missing values at signed-log1p median (centers at 0.0!)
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
    d2_med = np.nanmedian(d2_log_oa, axis=0).astype(np.float32)
    d2_med = np.where(np.isfinite(d2_med), d2_med, 0.0).astype(np.float32)
    d2_iqr = np.maximum(np.nanpercentile(np.where(np.isfinite(d2_log_oa), d2_log_oa, d2_med[None, :]), 75, axis=0) - np.nanpercentile(np.where(np.isfinite(d2_log_oa), d2_log_oa, d2_med[None, :]), 25, axis=0), 1e-2).astype(np.float32)
    X_oa_t = torch.from_numpy(np.hstack([oa_fps.astype(np.float32), _norm_d2(oa_d2, d2_med, d2_iqr)]))
    X_pb_t = torch.from_numpy(np.hstack([pb_fps.astype(np.float32), _norm_d2(pb_d2, d2_med, d2_iqr)]))
    y_oa_t = torch.from_numpy(oa_yz)
    m_oa_t = torch.from_numpy(oa_obs.astype(np.float32))
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa
    gc.collect()

    # Prep TabM anchor helper views (including adme_domain!)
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
    pslices = _build_pocket_slices()

    # Per-target feature budget (Breakthrough #2: compact k=200 on lower-SNR RPTEC prevents TFM attention dilution!)
    k_feat_direct = (280, 350, 350, 200, 350)
    k_feat_resid = (240, 310, 310, 190, 310)

    oof_l2_k, te_l2_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_l2_c, te_l2_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_l2_k_oof, pr_l2_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_l2_c_oof, pr_l2_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qt_k_oof, pr_qt_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qt_c_oof, pr_qt_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_res_k, te_res_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_res_c, te_res_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # 1. Honest Joint L1 (111k OA + tr_idx_k) inner OOF
        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=24, seed=142 + k
        )
        # 2. Honest C2 TabM + ADME-domain inner OOF anchor strictly inside tr_idx_k!
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=5, epochs=50, seed=142 + k)
        del xm_tr, xm_va, xm_te

        # Breakthrough #1: Fit 1-param TL-1p strictly on tr_idx_k uncensored HLM BEFORE forming HLM residual!
        m_hlm = np.isfinite(y_eval[tr_idx, 0])
        res_tl = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_eval[tr_idx, 0][m_hlm] - _tl1p_transform(anc_tr[m_hlm, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5), method="bounded",
        )
        b_hlm_k = float(res_tl.x)
        anc_tr_w, anc_va_w, anc_te_w = anc_tr.copy(), anc_va.copy(), anc_te.copy()
        anc_tr_w[:, 0] = _tl1p_transform(anc_tr_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        anc_va_w[:, 0] = _tl1p_transform(anc_va_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        anc_te_w[:, 0] = _tl1p_transform(anc_te_w[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
        for a in (anc_tr_w, anc_va_w, anc_te_w):
            # Keep RPTEC anchor on LINEAR scale to match exact linear competition RAE & L1 TFM feature selection!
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

            X_d = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(160, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)
            svd_srcs = [
                (feats[u2_key], 64, True),
                (feats["u2_vac_mean_boltz"], 64, True),
                (feats["oa_mega_emb"], 64, False),
                (mj_mat, 64, False),
                (pr_csr, 48, False),
            ]
            if has_mmf:
                svd_srcs.append((feats["oa_mega_mf_emb"], 64, False))
            for eke in ("ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb", "oa_mega_gps_emb", "ext_adme_gps_emb", "ext_herg_gps_emb", "ext_adme_u2_emb"):
                if eke in feats:
                    svd_srcs.append((feats[eke], 48, True))
            # Add ALL target-matched Boltz-2 PairFormer interface embeddings (scales seamlessly as Wave 2 pockets finish!)
            b2_pk_map = {
                "HLM_CLint": ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8"),
                "MDCK-MDR1_Papp": ("Pgp_ABCB1", "BCRP_ABCG2"),
                "PPB_fu": ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"),
                "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6"),
                "hERG_Inhibition": ("hERG_KCNH2",),
            }
            b2_tgt_embs = [feats[f"boltz2_emb_{pk}"] for pk in b2_pk_map[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt_embs:
                svd_srcs.append((np.hstack(b2_tgt_embs).astype(np.float32), min(64, 48 if len(b2_tgt_embs) == 1 else 64), True))
            b2_all_embs = [feats[k_] for k_ in sorted(feats) if k_.startswith("boltz2_emb_")]
            if len(b2_all_embs) >= 2:
                svd_srcs.append((np.hstack(b2_all_embs).astype(np.float32), 64, True))
            c1_all_embs = [feats[k_] for k_ in sorted(feats) if k_.startswith("chai1_emb_")]
            if c1_all_embs:
                svd_srcs.append((np.hstack(c1_all_embs).astype(np.float32), min(64, sum(e.shape[1] for e in c1_all_embs) - 1), True))
            s_tr, s_va, s_te = [], [], []
            for src, nc, do_std in svd_srcs:
                if do_std:
                    # Robust fold-pure scaling for Boltz-2 PairFormer embeddings (un-LayerNormed residual stream)
                    ss = StandardScaler().fit(src[tr_idx])
                    tr_s = np.clip(ss.transform(src[tr_idx]), -6.0, 6.0).astype(np.float32)
                    va_s = np.clip(ss.transform(src[va_idx]), -6.0, 6.0).astype(np.float32)
                    te_s = np.clip(ss.transform(src[te_idx]), -6.0, 6.0).astype(np.float32)
                    svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=142 + k + j)
                    s_tr.append(svd.fit_transform(tr_s).astype(np.float32))
                    s_va.append(svd.transform(va_s).astype(np.float32))
                    s_te.append(svd.transform(te_s).astype(np.float32))
                else:
                    svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=142 + k + j)
                    s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                    s_va.append(svd.transform(src[va_idx]).astype(np.float32))
                    s_te.append(svd.transform(src[te_idx]).astype(np.float32))

            xtr = np.hstack([anc_tr_w, l1_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([anc_va_w, l1_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([anc_te_w, l1_te, X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 1:
                yj = np.clip(yj, -1.6, 1.85)
            elif j == 3:
                yj = np.clip(yj, 0.0, 99.0)
            elif j == 4:
                yj = np.clip(yj, -10.0, 105.0)

            # (A) Direct L2 v2 with per-target feature budget
            m_sel = lgb.LGBMRegressor(objective="regression_l1", n_estimators=320, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=142 + k + j, verbose=-1)
            m_sel.fit(xtr[mj], yj)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            kd = k_feat_direct[j]
            cols_d = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-imp[13:])[: min(kd - 13, xtr.shape[1] - 13)]]))

            if j == 4:
                # Breakthrough #3: Extract BOTH q500 median AND exact 999-quantile P(<30, 30-70, >=70) posteriors for BOTH Kumo & Causilo!
                pk_v, pk_t, qtv, qtt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], model_cache=kumo_cache, seed=142 + k, num_estimators=16)
                pr_qt_k_oof[va_idx] = qtv
                pr_qt_k_te += qtt / n_folds
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], seed=142 + k)
                pr_qt_c_oof[va_idx] = qcv
                pr_qt_c_te += qct / n_folds
            else:
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], is_clf=False, model_cache=kumo_cache, seed=142 + k, num_estimators=16)
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols_d], yj, xva[:, cols_d], xte[:, cols_d], is_clf=False, seed=142 + k)
            if j == 3:
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
            oof_l2_k[va_idx, j] = pk_v
            te_l2_k[:, j] += pk_t / n_folds
            oof_l2_c[va_idx, j] = pc_v
            te_l2_c[:, j] += pc_t / n_folds

            # (B) Residual Pocket+ADME v2 predicting y_j - anc_j (TL-1p-debiased on HLM!)
            rj = yj - anc_tr_w[mj, j]
            m_rsel = lgb.LGBMRegressor(objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=242 + k + j, verbose=-1)
            m_rsel.fit(xtr[mj], rj)
            rimp = m_rsel.booster_.feature_importance(importance_type="gain")
            kr = k_feat_resid[j]
            cols_r = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-rimp[13:])[: min(kr - 13, xtr.shape[1] - 13)]]))

            rk_v, rk_t = _predict_kumo_n(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, model_cache=kumo_cache, seed=242 + k, num_estimators=16)
            rc_v, rc_t = _predict_causilo(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, seed=242 + k)
            fk_v, fk_t = anc_va_w[:, j] + rk_v, anc_te_w[:, j] + rk_t
            fc_v, fc_t = anc_va_w[:, j] + rc_v, anc_te_w[:, j] + rc_t
            if j == 3:
                fk_v, fk_t = np.clip(fk_v, 0.0, 99.0), np.clip(fk_t, 0.0, 99.0)
                fc_v, fc_t = np.clip(fc_v, 0.0, 99.0), np.clip(fc_t, 0.0, 99.0)
            oof_res_k[va_idx, j] = fk_v
            te_res_k[:, j] += fk_t / n_folds
            oof_res_c[va_idx, j] = fc_v
            te_res_c[:, j] += fc_t / n_folds

        # Upgraded Track-2 hERG_Tier L2 Classifier (with adme_domain CAD/basic_N + u2_dock_herg SVD + Mega-MoLFormer!)
        ps = pslices["hERG_Inhibition"]
        pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
        nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
        pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
        pocket_phys = np.hstack([
            feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
            feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
        ]).astype(np.float32)
        mj_h = np.hstack([feats[f"moljepa_{m}"] for m in TARGET_MOLJEPA["hERG_Inhibition"]]).astype(np.float32)
        svd_h_srcs = [
            (feats[TARGET_U2_DOCK["hERG_Inhibition"]], 48, False),
            (feats["u2_vac_mean_boltz"], 48, False),
            (feats["oa_mega_emb"], 48, False),
            (mj_h, 48, False),
        ]
        if has_mmf:
            svd_h_srcs.append((feats["oa_mega_mf_emb"], 48, False))
        for eke in ("ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb", "oa_mega_gps_emb", "ext_adme_gps_emb", "ext_herg_gps_emb", "ext_adme_u2_emb"):
            if eke in feats:
                svd_h_srcs.append((feats[eke], 48, False))
        if "boltz2_emb_hERG_KCNH2" in feats:
            svd_h_srcs.append((feats["boltz2_emb_hERG_KCNH2"], 48, True))
        if "chai1_emb_hERG_KCNH2" in feats:
            svd_h_srcs.append((feats["chai1_emb_hERG_KCNH2"], 48, True))
        sh_tr, sh_va, sh_te = [], [], []
        for src, nc, do_std in svd_h_srcs:
            if do_std:
                ss = StandardScaler().fit(src[tr_idx])
                tr_s = np.clip(ss.transform(src[tr_idx]), -6.0, 6.0).astype(np.float32)
                va_s = np.clip(ss.transform(src[va_idx]), -6.0, 6.0).astype(np.float32)
                te_s = np.clip(ss.transform(src[te_idx]), -6.0, 6.0).astype(np.float32)
                svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=342 + k)
                sh_tr.append(svd.fit_transform(tr_s).astype(np.float32))
                sh_va.append(svd.transform(va_s).astype(np.float32))
                sh_te.append(svd.transform(te_s).astype(np.float32))
            else:
                svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=342 + k)
                sh_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
                sh_va.append(svd.transform(src[va_idx]).astype(np.float32))
                sh_te.append(svd.transform(src[te_idx]).astype(np.float32))
        X_dh = np.hstack([adme_dom, pocket_phys, pr_act[:, : min(160, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
        X_dh = np.where(np.isfinite(X_dh), X_dh, np.nan)
        xtr_h = np.hstack([anc_tr_w, l1_tr, X_dh[tr_idx], *sh_tr]).astype(np.float32)
        xva_h = np.hstack([anc_va_w, l1_va, X_dh[va_idx], *sh_va]).astype(np.float32)
        xte_h = np.hstack([anc_te_w, l1_te, X_dh[te_idx], *sh_te]).astype(np.float32)
        mh = np.isfinite(herg_tier[tr_idx])
        mc_sel = lgb.LGBMClassifier(n_estimators=320, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=342 + k, verbose=-1)
        mc_sel.fit(xtr_h[mh], herg_tier[tr_idx][mh].astype(int))
        impc = mc_sel.booster_.feature_importance(importance_type="gain")
        cols_c = np.sort(np.concatenate([np.arange(13, dtype=np.int64), 13 + np.argsort(-impc[13:])[: min(307, xtr_h.shape[1] - 13)]]))
        ck_v, ck_t = _predict_kumo_n(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, model_cache=kumo_cache, seed=342 + k, num_estimators=16)
        cc_v, cc_t = _predict_causilo(xtr_h[mh][:, cols_c], herg_tier[tr_idx][mh], xva_h[:, cols_c], xte_h[:, cols_c], is_clf=True, seed=342 + k)
        pr_l2_k_oof[va_idx] = ck_v
        pr_l2_k_te += ck_t / n_folds
        pr_l2_c_oof[va_idx] = cc_v
        pr_l2_c_te += cc_t / n_folds
        print(f"  L2-ADME-v2 fold {k}/{n_folds-1} done (b_hlm={b_hlm_k:.3f}, {time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    # Also report exact 999-quantile Kumo continuous-to-tier LogLoss & MCC!
    qt_ll = float(log_loss(ht_n[mhn].astype(int), np.clip(pr_qt_k_oof[nov_idx][mhn], 1e-6, 1.0)))
    qt_mcc = float(matthews_corrcoef(ht_n[mhn].astype(int), pr_qt_k_oof[nov_idx][mhn].argmax(1)))
    qtc_ll = float(log_loss(ht_n[mhn].astype(int), np.clip(pr_qt_c_oof[nov_idx][mhn], 1e-6, 1.0)))
    qtc_mcc = float(matthews_corrcoef(ht_n[mhn].astype(int), pr_qt_c_oof[nov_idx][mhn].argmax(1)))
    print(f"  [Breakthrough #3] 999-Q Continuous->Tier hERG: Kumo LL={qt_ll:.4f} MCC={qt_mcc:.4f} | Causilo LL={qtc_ll:.4f} MCC={qtc_mcc:.4f}", flush=True)

    # Save Kumo & Causilo 999-quantile probs on resid_v2 models (so BOTH direct clfs AND 999-Q continuous-tier posteriors enter Track-2!)
    rows = []
    for nm, oo, te, po, pt in (
        ("l2_kumo_adme_v2", oof_l2_k, te_l2_k, pr_l2_k_oof, pr_l2_k_te),
        ("l2_causilo_adme_v2", oof_l2_c, te_l2_c, pr_l2_c_oof, pr_l2_c_te),
        ("kumo_adme_resid_v2", oof_res_k, te_res_k, pr_qt_k_oof, pr_qt_k_te),
        ("causilo_adme_resid_v2", oof_res_c, te_res_c, pr_qt_c_oof, pr_qt_c_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        extra = ""
        row = {"model": nm, **m}
        if po is not None:
            ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
            mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), po[nov_idx][mhn].argmax(1)))
            extra = f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}"
            row.update({"clf_logloss": ll, "clf_mcc_argmax": mcca})
            save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        else:
            save_model_preds(nm, oo[nov_idx], te.astype(np.float32))
        print(format_metrics_line(nm, m, sec=dt) + extra, flush=True)
        rows.append(row)
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_l2_adme_v2.csv", index=False)


if __name__ == "__main__":
    main()
