"""Train Tabular 3D-Complete + Selective `nov35` + 999-Q Calibrated hERG + Censored-Label Recovery Pillars.

Pillars (`--pillar`):
  - `struct3d`:   Complete 3D Structural CoFold Specialists (`struct3d_causilo`, `struct3d_kumo`)
                  upgrading `boltz2_causilo_struct` & `boltz2_kumo_struct` with 15 Boltz-2 + 5 Chai-1 +
                  15 AEV-PLIG + 3D conformer/dock physics + capped 3D `sel_u2_preds` + `QT(normal)` + 999-Q hERG.
  - `curated_l2`: Capped-External + Complete 3D + Selective `nov35` + 999-Q Two-Stage & Direct Specialists
                  (`l2_3d_sel_causilo`, `l2_3d_sel_kumo`, `resid_3d_sel_causilo`, `resid_3d_sel_kumo`, `mega_3d_sel_causilo`).
  - `censored`:   Exact Gaussian Tobit NLL -> Analytical Truncated-Median TabM (`tobit_truncmed_tabm`) +
                  Bounded Zero-Spike Censored-Recovered TFMs (`censored_3d_sel_causilo`, `censored_3d_sel_kumo`).

Strictly 7-fold pure-novel Taylor-Butina CV (`N = 824` novel val, ZERO outer-fold peeking).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP_DIR = Path(__file__).resolve().parent
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
for p in (str(AUTORESEARCH_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config import MODELS_DIR  # noqa: E402

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sdm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel  # noqa: E402
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups  # noqa: E402
from causilo import CausiloRegressor  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import log_loss, matthews_corrcoef  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

from eval_leaderboard import _norm_probs, _tl1p_transform, bayes_expected_mcc_decode  # noqa: E402
from eval_utils import (  # noqa: E402
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)
from train_boltz2_specialists import _qt_block, _svd_std_block  # noqa: E402
from train_causilo_kumo_v2 import _predict_kumo_n  # noqa: E402
from train_finetune_gnn import _cluster_inner_folds  # noqa: E402
from train_l1_joint_l2_openadmet import _fit_joint_l1_inner, _load_or_build_joint_feats  # noqa: E402
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier  # noqa: E402
from train_new_tfms import _impute_median, _predict_causilo, _predict_causilo_reg_with_qtier  # noqa: E402
from train_pocket_residual_experts import _inner_oof_multitask_tabm  # noqa: E402
from train_tabm_v2_and_pocket import _build_mega_tabm_fold  # noqa: E402
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices  # noqa: E402
from upgrade_features import (  # noqa: E402
    AEV_TARGET_PK,
    B2_TARGET_PK,
    BASE_CACHE_DIR,
    C1_TARGET_PK,
    PREDS_DIR,
    load_complete_3d_and_selective_features,
    select_fold_topk_transfer,
)

warnings.filterwarnings("ignore")
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _save_npz(name: str, oof_nov: np.ndarray, te_reg: np.ndarray, pr_nov: np.ndarray | None, pr_te: np.ndarray | None) -> Path:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out = PREDS_DIR / f"{name}.npz"
    payload = {
        "oof_novel": oof_nov.astype(np.float32),
        "test_pred": te_reg.astype(np.float32),
    }
    if pr_nov is not None and pr_te is not None:
        payload["herg_probs_novel"] = _norm_probs(pr_nov).astype(np.float32)
        payload["herg_probs_test"] = _norm_probs(pr_te).astype(np.float32)
    np.savez_compressed(out, **payload)
    return out


def _log_and_save(name: str, oof: np.ndarray, te: np.ndarray, pr_oof: np.ndarray | None, pr_te: np.ndarray | None, data: dict, dt: float) -> None:
    nov_idx = data["novel_idx"]
    m = evaluate_novel_oof(oof[nov_idx], data)
    extra = ""
    if pr_oof is not None and pr_te is not None:
        ht_n = data["herg_tier"][nov_idx]
        mhn = np.isfinite(ht_n)
        pn = _norm_probs(pr_oof[nov_idx][mhn])
        ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
        extra = f" | 999Q LL={ll:.4f} BayesMCC={bmcc:.4f}"
        _save_npz(name, oof[nov_idx], te, pr_oof[nov_idx], pr_te)
    else:
        _save_npz(name, oof[nov_idx], te, None, None)
    print(format_metrics_line(name, m, sec=dt) + extra, flush=True)


def _predict_resid_999q(
    xtr: np.ndarray,
    rtr: np.ndarray,
    xva: np.ndarray,
    xte: np.ndarray,
    anc_va: np.ndarray,
    anc_te: np.ndarray,
    kumo_cache: dict,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Kumo & Causilo on continuous hERG residual `r = y - anc` and extract per-row 999-quantile tier probabilities."""
    dev = torch.device("cuda")
    xtr_i, xva_i, xte_i = _impute_median(xtr, xva, xte)

    # 1. Causilo 1.5 raw 999 quantiles on residual
    mc = CausiloRegressor(device="cuda", model_version="1.5", random_state=seed)
    mc.fit(xtr_i, rtr.astype(np.float32))
    qc_va = np.asarray(mc.predict(xva_i, output_type="raw"), dtype=np.float32) + anc_va[:, None]
    qc_te = np.asarray(mc.predict(xte_i, output_type="raw"), dtype=np.float32) + anc_te[:, None]
    del mc
    torch.cuda.empty_cache()

    # 2. Kumo-Tabular Large 999 quantiles on residual
    if "reg" not in kumo_cache:
        kumo_cache["reg"] = sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device=dev)
    mk = kumo_cache["reg"]
    n_tr, n_va = len(xtr_i), len(xva_i)
    x_all = np.vstack([xtr_i, xva_i, xte_i]).astype(np.float32)
    cols = [f"f{i}" for i in range(x_all.shape[1])]
    tbl_x = sdm.TableTensor.from_pandas(pd.DataFrame(x_all, columns=cols), stypes={c: "numerical" for c in cols}, device=dev)
    tbl_y = sdm.TableTensor.from_pandas(pd.DataFrame({"y": rtr.astype(np.float32)}), stypes={"y": "numerical"}, device=dev)["y"]
    gen = torch.Generator(device=dev).manual_seed(seed)
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mk(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=16, estimator_batch_size=1, generator=gen)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mk(x_context=tbl_x[:n_tr], y_context=tbl_y, x_query=tbl_x[n_tr:], num_estimators=16, estimator_batch_size=1, offload="cpu", generator=gen)
    q_all = out.to_pandas().to_numpy(dtype=np.float32)
    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    qk_va = q_all[:n_va] + anc_va[:, None]
    qk_te = q_all[n_va:] + anc_te[:, None]

    def _q_to_med_pr(qm: np.ndarray):
        med = np.median(qm, axis=1).astype(np.float32)
        p0 = (qm < 30.0).mean(axis=1)
        p2 = (qm >= 70.0).mean(axis=1)
        p1 = np.clip(1.0 - p0 - p2, 0.0, 1.0)
        pr = np.clip(np.column_stack([p0, p1, p2]).astype(np.float32), 1e-4, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        return med, pr

    rc_va, pc_va = _q_to_med_pr(qc_va)
    rc_te, pc_te = _q_to_med_pr(qc_te)
    rk_va, pk_va = _q_to_med_pr(qk_va)
    rk_te, pk_te = _q_to_med_pr(qk_te)
    return rc_va, rc_te, pc_va, pc_te, rk_va, rk_te, pk_va, pk_te


# ---------------------------------------------------------------------------
# Pillar 1A: Complete 3D Structural CoFold Specialists (`struct3d_causilo`, `struct3d_kumo`)
# ---------------------------------------------------------------------------
def train_struct3d(data: dict, feats: dict, c6a_fold: np.ndarray, force: bool = False) -> None:
    if not force and (PREDS_DIR / "struct3d_causilo.npz").exists() and (PREDS_DIR / "struct3d_kumo.npz").exists():
        print("[skip] struct3d_causilo & struct3d_kumo already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    pslices = _build_pocket_slices()
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_emb_keys = sorted(k for k in feats if k.startswith("aev_plig_emb_"))
    P_3d = np.hstack([feats["sel_u2_preds"]] + ([feats["ext_u2_cf85_preds"]] if "ext_u2_cf85_preds" in feats else [])).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]

    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_o, pr_c_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_o, pr_k_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}
    k_feats = (260, 300, 300, 190, 290)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        all_b2_tr, all_b2_va, all_b2_te = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=56, seed=101 + k)
        all_c1_tr, all_c1_va, all_c1_te = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=121 + k)
        all_aev_tr, all_aev_va, all_aev_te = _svd_std_block(np.hstack([feats[ek] for ek in aev_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=141 + k)
        uv_tr, uv_va, uv_te = _svd_std_block(feats["u2_vac_mean_boltz"], tr_idx, va_idx, te_idx, nc=48, seed=161 + k)
        su2_tr, su2_va, su2_te = _svd_std_block(feats["sel_u2_emb"], tr_idx, va_idx, te_idx, nc=40, seed=181 + k)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            pocket_phys = np.hstack([
                feats["boltz2_scores_all15"],
                feats["chai1_scores_all5"],
                feats["aev_plig_scores_all15"],
                feats["adme_domain_full3d"],
                feats["gnina_scores"][:, ps["gnina"]],
                feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]],
                feats["sand_sims"][:, ps["sand"]],
                feats["u2_dock_shifts"][:, ps["shifts"]],
                feats["rdkit_2d"],
                c6a_fold[k],
            ]).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)

            # Strictly cap 3D conformer transfer columns (k=25 on hERG so 3D pore features dominate!)
            top_3d_ext = select_fold_topk_transfer(P_3d, y_eval[tr_idx, j], tr_idx, k_top=(25 if j == 4 else 45))
            X_d = np.hstack([pocket_phys, pr_act[:, : min(130, pr_act.shape[1])], P_3d[:, top_3d_ext]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr = [all_b2_tr, all_c1_tr, all_aev_tr, uv_tr, su2_tr]
            s_va = [all_b2_va, all_c1_va, all_aev_va, uv_va, su2_va]
            s_te = [all_b2_te, all_c1_te, all_aev_te, uv_te, su2_te]
            for pk_list, prefix, nc_t, sd_off in (
                (B2_TARGET_PK[tgt], "boltz2_emb_", 48, 210),
                (C1_TARGET_PK[tgt], "chai1_emb_", 40, 230),
                (AEV_TARGET_PK[tgt], "aev_plig_emb_", 36, 250),
            ):
                mats = [feats[f"{prefix}{pk}"] for pk in pk_list if f"{prefix}{pk}" in feats]
                if mats:
                    a, b, c = _svd_std_block(np.hstack(mats).astype(np.float32), tr_idx, va_idx, te_idx, nc=nc_t, seed=sd_off + k + j)
                    s_tr.append(a); s_va.append(b); s_te.append(c)
            a, b, c = _svd_std_block(feats[u2_key], tr_idx, va_idx, te_idx, nc=48, seed=270 + k + j)
            s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit = y_eval[tr_idx, j][mj].astype(np.float32)
            if j == 1:
                y_fit = np.clip(y_fit, -1.6, 1.85)
            elif j == 3:
                y_fit = np.clip(y_fit, 0.0, 99.0)
            elif j == 4:
                y_fit = np.clip(y_fit, -10.0, 105.0)

            qt_y = QuantileTransformer(n_quantiles=min(512, len(y_fit)), output_distribution="normal", random_state=300 + k + j)
            y_q = np.clip(qt_y.fit_transform(y_fit.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)

            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=27,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=300 + k + j, verbose=-1,
            )
            m_sel.fit(xtr[mj], y_q)
            cols = np.sort(np.argsort(-m_sel.booster_.feature_importance(importance_type="gain"))[: min(k_feats[j], xtr.shape[1])])

            if j == 4:
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vq, pc_tq, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], y_q, xva[:, cols], xte[:, cols], seed=300 + k, lo_cut=z_lo, hi_cut=z_hi)
                pk_vq, pk_tq, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], y_q, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=300 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi)
                pr_c_o[va_idx] = qcv
                pr_c_t += qct / n_folds
                pr_k_o[va_idx] = qkv
                pr_k_t += qkt / n_folds
            else:
                pc_vq, pc_tq = _predict_causilo(xtr[mj][:, cols], y_q, xva[:, cols], xte[:, cols], is_clf=False, seed=300 + k)
                pk_vq, pk_tq = _predict_kumo_n(xtr[mj][:, cols], y_q, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=300 + k, num_estimators=16)

            pc_v = qt_y.inverse_transform(pc_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pc_t = qt_y.inverse_transform(pc_tq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_v = qt_y.inverse_transform(pk_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_t = qt_y.inverse_transform(pk_tq.reshape(-1, 1)).ravel().astype(np.float32)
            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
            oof_c[va_idx, j], te_c[:, j] = pc_v, te_c[:, j] + pc_t / n_folds
            oof_k[va_idx, j], te_k[:, j] = pk_v, te_k[:, j] + pk_t / n_folds

        print(f"  [Struct3D 15B2+5C1+15AEV] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    _log_and_save("struct3d_causilo", oof_c, te_c, pr_c_o, pr_c_t, data, dt)
    _log_and_save("struct3d_kumo", oof_k, te_k, pr_k_o, pr_k_t, data, dt)


# ---------------------------------------------------------------------------
# Pillar 1B: Capped-External + Complete 3D + Selective `nov35` + 999-Q Specialists
# ---------------------------------------------------------------------------
def _prepare_joint_l1_tensors(data: dict, dev: torch.device):
    oa_df = pd.read_parquet(BASE_CACHE_DIR / "oneadmet_clean.parquet")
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
    del oa_fps, pb_fps, oa_d2, pb_d2, d2_log_oa, d2_imp
    gc.collect()
    return X_oa_t, torch.from_numpy(oa_yz), torch.from_numpy(oa_obs.astype(np.float32)), oa_tw_t, X_pb_t


def train_curated_l2(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    expected = ("l2_3d_sel_causilo", "l2_3d_sel_kumo", "resid_3d_sel_causilo", "resid_3d_sel_kumo", "mega_3d_sel_causilo")
    if not force and all((PREDS_DIR / f"{nm}.npz").exists() for nm in expected):
        print("[skip] All 5 curated_l2 3D+Selective legs already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t = _prepare_joint_l1_tensors(data, dev)

    # Set up TabM anchor helper keys with full 15-Boltz2 + 5-Chai1 + 15-AEV-PLIG + selective nov35
    feats["oa_preds_all"] = np.hstack([
        feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"], feats["oa_molformer_preds"],
        feats["oa_mega_mf_preds"], feats["sel_ch_preds"], feats["sel_mf_preds"], feats["sel_u2_preds"],
    ]).astype(np.float32)
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    adme_3d_all = np.hstack([
        feats["adme_domain_full3d"], feats["boltz2_scores_all15"], feats["chai1_scores_all5"], feats["aev_plig_scores_all15"],
    ]).astype(np.float32)
    feats["dock_phys_all"] = np.hstack([
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"], feats["prolif_summary"], feats["u2_dock_shifts"], adme_3d_all,
    ]).astype(np.float32)

    P_clean = feats["transfer_pool_clean"]
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_emb_keys = sorted(k for k in feats if k.startswith("aev_plig_emb_"))
    pslices = _build_pocket_slices()

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    k_l2 = (260, 290, 290, 175, 280)
    k_res = (240, 280, 280, 175, 270)
    k_mega = (250, 280, 280, 175, 270)

    oof_l2_c, te_l2_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_l2_k, te_l2_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_l2_c_o, pr_l2_c_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_l2_k_o, pr_l2_k_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_res_c, te_res_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_res_k, te_res_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_res_c_o, pr_res_c_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_res_k_o, pr_res_k_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_mg_c, te_mg_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_mg_c_o, pr_mg_c_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        l1_tr, l1_va, l1_te, _, _, _, _ = _fit_joint_l1_inner(
            X_oa_t, y_oa_t, m_oa_t, oa_tw_t, X_pb_t, tr_idx, va_idx, te_idx, data, cluster_ids, n_inner=4, epochs=22, seed=5142 + k
        )
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=5142 + k)
        anc_tr, anc_va, anc_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=4, epochs=42, seed=5142 + k)
        del xm_tr, xm_va, xm_te

        m_hlm = np.isfinite(y_eval[tr_idx, 0])
        res_tl = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_eval[tr_idx, 0][m_hlm] - _tl1p_transform(anc_tr[m_hlm, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5),
            method="bounded",
        )
        b_hlm_k = float(res_tl.x)
        for a in (anc_tr, anc_va, anc_te):
            a[:, 0] = _tl1p_transform(a[:, 0], b_hlm_k, lo_hlm, hi_hlm).astype(np.float32)
            a[:, 3] = np.clip(a[:, 3], 0.0, 99.0)

        # Shared fold-pure global SVDs
        g_svds = []
        for si, (src, nc) in enumerate((
            (np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), 48),
            (np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), 40),
            (np.hstack([feats[ek] for ek in aev_emb_keys]).astype(np.float32), 40),
            (feats["u2_vac_mean_boltz"], 40),
            (feats["sel_ch_emb"], 36),
            (feats["sel_mf_emb"], 32),
            (feats["sel_u2_emb"], 36),
            (feats["oa_mega_emb"], 36),
            (feats["oa_mega_mf_emb"], 32),
        )):
            g_svds.append(_svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=5200 + 13 * si + k))

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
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

            # Cap external transfer features strictly (k=45 on hERG so 3D pore features dominate!)
            top_ext = select_fold_topk_transfer(P_clean, y_eval[tr_idx, j], tr_idx, k_top=(45 if j == 4 else 150))
            X_d = np.hstack([
                adme_3d_all, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], P_clean[:, top_ext], c6a_fold[k],
            ]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr = [x[0] for x in g_svds]
            s_va = [x[1] for x in g_svds]
            s_te = [x[2] for x in g_svds]
            for si, (src, nc) in enumerate(((feats[u2_key], 40), (mj_mat, 36))):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=5400 + 11 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if j == 4 and "ext_herg_ch_emb" in feats:
                a, b, c = _svd_std_block(feats["ext_herg_ch_emb"], tr_idx, va_idx, te_idx, nc=32, seed=5480 + k)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            for pk_list, prefix, nc_t, sd_off in (
                (B2_TARGET_PK[tgt], "boltz2_emb_", 44, 5500),
                (C1_TARGET_PK[tgt], "chai1_emb_", 36, 5540),
                (AEV_TARGET_PK[tgt], "aev_plig_emb_", 32, 5580),
            ):
                mats = [feats[f"{prefix}{pk}"] for pk in pk_list if f"{prefix}{pk}" in feats]
                if mats:
                    a, b, c = _svd_std_block(np.hstack(mats).astype(np.float32), tr_idx, va_idx, te_idx, nc=nc_t, seed=sd_off + k + j)
                    s_tr.append(a); s_va.append(b); s_te.append(c)

            x_noanc_tr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            x_noanc_va = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            x_noanc_te = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            xtr = np.hstack([anc_tr, l1_tr, x_noanc_tr]).astype(np.float32)
            xva = np.hstack([anc_va, l1_va, x_noanc_va]).astype(np.float32)
            xte = np.hstack([anc_te, l1_te, x_noanc_te]).astype(np.float32)
            n_anc = anc_tr.shape[1] + l1_tr.shape[1]

            mj = np.isfinite(y_eval[tr_idx, j])
            y_raw_j = y_eval[tr_idx, j][mj].astype(np.float32)
            y_fit = y_raw_j.copy()
            if j == 1:
                y_fit = np.clip(y_fit, -1.6, 1.85)
            elif j == 3:
                y_fit = np.clip(y_fit, 0.0, 99.0)
            elif j == 4:
                y_fit = np.clip(y_fit, -10.0, 105.0)

            qt_y = QuantileTransformer(n_quantiles=min(512, len(y_fit)), output_distribution="normal", random_state=5942 + k + j)
            y_q = np.clip(qt_y.fit_transform(y_fit.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)

            # (1) Curated Two-Stage L2 QT + Pure 999-Quantile hERG (`l2_3d_sel_causilo`, `l2_3d_sel_kumo`)
            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=5942 + 41 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_q)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            cols_d = np.sort(np.concatenate([np.arange(n_anc, dtype=np.int64), n_anc + np.argsort(-imp[n_anc:])[: min(k_l2[j] - n_anc, xtr.shape[1] - n_anc)]]))

            if j == 4:
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vq, pc_tq, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols_d], y_q, xva[:, cols_d], xte[:, cols_d], seed=5942 + k, lo_cut=z_lo, hi_cut=z_hi)
                pk_vq, pk_tq, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols_d], y_q, xva[:, cols_d], xte[:, cols_d], model_cache=kumo_cache, seed=5942 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi)
                pr_l2_c_o[va_idx], pr_l2_c_t = qcv, pr_l2_c_t + qct / n_folds
                pr_l2_k_o[va_idx], pr_l2_k_t = qkv, pr_l2_k_t + qkt / n_folds
            else:
                pc_vq, pc_tq = _predict_causilo(xtr[mj][:, cols_d], y_q, xva[:, cols_d], xte[:, cols_d], is_clf=False, seed=5942 + k)
                pk_vq, pk_tq = _predict_kumo_n(xtr[mj][:, cols_d], y_q, xva[:, cols_d], xte[:, cols_d], is_clf=False, model_cache=kumo_cache, seed=5942 + k, num_estimators=16)

            pc_v = qt_y.inverse_transform(pc_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pc_t = qt_y.inverse_transform(pc_tq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_v = qt_y.inverse_transform(pk_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_t = qt_y.inverse_transform(pk_tq.reshape(-1, 1)).ravel().astype(np.float32)
            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
            oof_l2_c[va_idx, j], te_l2_c[:, j] = pc_v, te_l2_c[:, j] + pc_t / n_folds
            oof_l2_k[va_idx, j], te_l2_k[:, j] = pk_v, te_l2_k[:, j] + pk_t / n_folds

            # (2) Residual 3D+Selective Specialists + Residual 999-Q hERG (`resid_3d_sel_causilo`, `resid_3d_sel_kumo`)
            rj = (np.clip(y_raw_j, 0.0, 99.0) if j == 3 else y_raw_j) - anc_tr[mj, j]
            m_rsel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=27,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=6242 + k + j, verbose=-1,
            )
            m_rsel.fit(xtr[mj], rj)
            rimp = m_rsel.booster_.feature_importance(importance_type="gain")
            cols_r = np.sort(np.concatenate([np.arange(n_anc, dtype=np.int64), n_anc + np.argsort(-rimp[n_anc:])[: min(k_res[j] - n_anc, xtr.shape[1] - n_anc)]]))

            if j == 4:
                fc_v, fc_t, pcv_r, pct_r, fk_v, fk_t, pkv_r, pkt_r = _predict_resid_999q(
                    xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], anc_va[:, 4], anc_te[:, 4], kumo_cache, seed=6242 + k
                )
                pr_res_c_o[va_idx], pr_res_c_t = pcv_r, pr_res_c_t + pct_r / n_folds
                pr_res_k_o[va_idx], pr_res_k_t = pkv_r, pr_res_k_t + pkt_r / n_folds
            else:
                rc_v, rc_t = _predict_causilo(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, seed=6242 + k)
                rk_v, rk_t = _predict_kumo_n(xtr[mj][:, cols_r], rj, xva[:, cols_r], xte[:, cols_r], is_clf=False, model_cache=kumo_cache, seed=6242 + k, num_estimators=16)
                fc_v, fc_t = anc_va[:, j] + rc_v, anc_te[:, j] + rc_t
                fk_v, fk_t = anc_va[:, j] + rk_v, anc_te[:, j] + rk_t
                if j == 3:
                    fc_v, fc_t = np.clip(fc_v, 0.0, 99.0), np.clip(fc_t, 0.0, 99.0)
                    fk_v, fk_t = np.clip(fk_v, 0.0, 99.0), np.clip(fk_t, 0.0, 99.0)
            oof_res_c[va_idx, j], te_res_c[:, j] = fc_v, te_res_c[:, j] + fc_t / n_folds
            oof_res_k[va_idx, j], te_res_k[:, j] = fk_v, te_res_k[:, j] + fk_t / n_folds

            # (3) Direct Single-Stage 3D+Selective Causilo (`mega_3d_sel_causilo`, upgrading `causilo_mega`)
            m_msel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=260, learning_rate=0.04, num_leaves=27,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=6542 + k + j, verbose=-1,
            )
            m_msel.fit(x_noanc_tr[mj], y_q)
            cols_m = np.sort(np.argsort(-m_msel.booster_.feature_importance(importance_type="gain"))[: min(k_mega[j], x_noanc_tr.shape[1])])
            if j == 4:
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                mc_vq, mc_tq, qm_v, qm_t = _predict_causilo_reg_with_qtier(
                    x_noanc_tr[mj][:, cols_m], y_q, x_noanc_va[:, cols_m], x_noanc_te[:, cols_m], seed=6542 + k, lo_cut=z_lo, hi_cut=z_hi
                )
                pr_mg_c_o[va_idx], pr_mg_c_t = qm_v, pr_mg_c_t + qm_t / n_folds
            else:
                mc_vq, mc_tq = _predict_causilo(x_noanc_tr[mj][:, cols_m], y_q, x_noanc_va[:, cols_m], x_noanc_te[:, cols_m], is_clf=False, seed=6542 + k)
            mc_v = qt_y.inverse_transform(mc_vq.reshape(-1, 1)).ravel().astype(np.float32)
            mc_t = qt_y.inverse_transform(mc_tq.reshape(-1, 1)).ravel().astype(np.float32)
            if j == 3:
                mc_v, mc_t = np.clip(mc_v, 0.0, 99.0), np.clip(mc_t, 0.0, 99.0)
            oof_mg_c[va_idx, j], te_mg_c[:, j] = mc_v, te_mg_c[:, j] + mc_t / n_folds

        print(f"  [Curated L2 + Resid + Mega 3D+Sel] fold {k}/{n_folds - 1} done (b_hlm={b_hlm_k:.3f}, {time.monotonic() - tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    _log_and_save("l2_3d_sel_causilo", oof_l2_c, te_l2_c, pr_l2_c_o, pr_l2_c_t, data, dt)
    _log_and_save("l2_3d_sel_kumo", oof_l2_k, te_l2_k, pr_l2_k_o, pr_l2_k_t, data, dt)
    _log_and_save("resid_3d_sel_causilo", oof_res_c, te_res_c, pr_res_c_o, pr_res_c_t, data, dt)
    _log_and_save("resid_3d_sel_kumo", oof_res_k, te_res_k, pr_res_k_o, pr_res_k_t, data, dt)
    _log_and_save("mega_3d_sel_causilo", oof_mg_c, te_mg_c, pr_mg_c_o, pr_mg_c_t, data, dt)


# ---------------------------------------------------------------------------
# Pillar 4: Exact Gaussian Tobit-TruncMed TabM + Bounded Censored-Recovered TFMs
# ---------------------------------------------------------------------------
def _trunc_normal_median(mu: torch.Tensor, sig: torch.Tensor, lo_b: float, hi_b: float) -> torch.Tensor:
    """Exact analytical median of N(mu, sig^2) truncated to [lo_b, hi_b] (float64 tail-safe)."""
    mu64, sig64 = mu.double(), sig.double()
    fl = torch.special.ndtr((lo_b - mu64) / sig64)
    fu = torch.special.ndtr((hi_b - mu64) / sig64)
    p_mid = (0.5 * (fl + fu)).clamp(1e-12, 1.0 - 1e-12)
    return (mu64 + sig64 * torch.special.ndtri(p_mid)).clamp(lo_b, hi_b).to(mu.dtype)


def _fit_fold_tobit_truncmed_tabm(
    xtr_t: torch.Tensor,
    xva_t: torch.Tensor,
    xte_t: torch.Tensor,
    tr_idx: np.ndarray,
    data: dict,
    cluster_ids: np.ndarray,
    fold_k: int,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 4-bag cluster-disjoint Exact Gaussian Tobit NLL -> Analytical Truncated-Median TabM per endpoint inside `tr_idx`."""
    n_tr_k, n_va_k, n_te = len(tr_idx), len(xva_t), len(xte_t)
    inner_oof = np.zeros((n_tr_k, 5), dtype=np.float32)
    va_pred = np.zeros((n_va_k, 5), dtype=np.float32)
    te_pred = np.zeros((n_te, 5), dtype=np.float32)
    va_pr = np.zeros((n_va_k, 3), dtype=np.float32)
    te_pr = np.zeros((n_te, 3), dtype=np.float32)

    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    cl_w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** 0.45 for i in tr_idx], dtype=np.float32)
    cl_w /= np.mean(cl_w)

    n_inner, epochs, bs = 4, 48, 128
    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=9100 + fold_k)

    for j, col in enumerate(ALL_REG_TARGETS):
        lo_b, hi_b = ASSAY_BOUNDS[col]
        if j == 1:
            # Physical MDCK `< 0` threshold sits near -0.50 on log10 scale while evaluated uncensored min is -3.0
            lo_b_tmed = -2.50
        elif j == 4:
            lo_b_tmed, hi_b = -30.0, 120.0
        else:
            lo_b_tmed = lo_b

        eq_k = data["eq_mask"][tr_idx, j]
        lt_k = data["lt_mask"][tr_idx, j]
        gt_k = data["gt_mask"][tr_idx, j]
        obs_any = eq_k | lt_k | gt_k

        u_vals = data["U"][tr_idx, j].copy()
        if j == 1:
            u_vals[lt_k] = -0.50
        l_vals = data["L"][tr_idx, j].copy()
        y_k = np.where(eq_k, data["y_eval"][tr_idx, j], np.where(lt_k, u_vals, l_vals)).astype(np.float32)
        if j == 3:
            y_k[eq_k] = np.clip(y_k[eq_k], 0.0, 99.0)
        kind_k = np.where(eq_k, 0, np.where(lt_k, 1, np.where(gt_k, 2, -1))).astype(np.int64)

        for s in range(n_inner):
            in_tr = np.flatnonzero((sub != s) & obs_any)
            in_va_all = np.flatnonzero(sub == s)
            in_va_eq = np.flatnonzero((sub == s) & eq_k)
            y_iv = data["y_eval"][tr_idx[in_va_eq], j]
            if j == 3:
                y_iv = np.clip(y_iv, 0.0, 99.0)

            in_tr_t = torch.from_numpy(in_tr).to(dev)
            in_va_eq_t = torch.from_numpy(in_va_eq).to(dev)
            in_va_all_t = torch.from_numpy(in_va_all).to(dev)
            y_t = torch.from_numpy(y_k[in_tr]).to(dev)
            kd_t = torch.from_numpy(kind_k[in_tr]).to(dev)
            w_t = torch.from_numpy(cl_w[in_tr]).to(dev)
            mu0 = float(np.nanmedian(data["y_eval"][tr_idx[in_tr][eq_k[in_tr]], j]))
            sig_scale = 18.0 if j in (3, 4) else 0.45
            sig_floor = 4.0 if j in (3, 4) else 0.12

            torch.manual_seed(9300 + 100 * fold_k + 10 * j + s)
            rng = np.random.default_rng(9300 + 100 * fold_k + 10 * j + s)
            model = TabMModel(
                n_num_features=xtr_t.shape[1],
                cat_cardinalities=[],
                n_classes=2,
                backbone={"type": "MLP", "n_blocks": 3, "d_block": 384, "dropout": 0.28},
                bins=None,
                num_embeddings=None,
                arch_type="tabm",
                k=16,
                share_training_batches=True,
            ).to(dev)
            opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.2e-3, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            best_mae = np.inf
            best_in_va = np.full(len(in_va_all), mu0, dtype=np.float32)
            best_ov = np.full(n_va_k, mu0, dtype=np.float32)
            best_ot = np.full(n_te, mu0, dtype=np.float32)
            best_ov_pr = np.full((n_va_k, 3), 1 / 3, dtype=np.float32)
            best_ot_pr = np.full((n_te, 3), 1 / 3, dtype=np.float32)

            @torch.no_grad()
            def _eval_xt(Xt: torch.Tensor):
                out = model(Xt, None)
                mu = out[:, :, 0] + mu0
                sig = F.softplus(out[:, :, 1]) * sig_scale + sig_floor
                tmed = _trunc_normal_median(mu, sig, lo_b_tmed, hi_b).mean(dim=1)
                if j == 4:
                    p0 = torch.special.ndtr((30.0 - mu.double()) / sig.double()).mean(dim=1)
                    p2 = torch.special.ndtr((mu.double() - 70.0) / sig.double()).mean(dim=1)
                    p1 = (1.0 - p0 - p2).clamp(0.0, 1.0)
                    pr = torch.stack([p0, p1, p2], dim=-1).float().clamp(1e-4, 1.0)
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                    return tmed.cpu().numpy(), pr.cpu().numpy()
                return tmed.cpu().numpy(), None

            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(in_tr))
                for st in range(0, len(in_tr), bs):
                    bi = perm[st : st + bs]
                    bi_t = torch.from_numpy(bi).to(dev)
                    opt.zero_grad(set_to_none=True)
                    out = model(xtr_t[in_tr_t[bi_t]], None)
                    mu = out[:, :, 0] + mu0
                    sig = F.softplus(out[:, :, 1]) * sig_scale + sig_floor
                    yb = y_t[bi_t, None]
                    kb = kd_t[bi_t, None]
                    wb = w_t[bi_t, None]

                    nll_eq = 0.5 * ((yb - mu) / sig) ** 2 + torch.log(sig) + LOG_SQRT_2PI
                    nll_lt = -torch.special.log_ndtr((yb - mu) / sig)
                    nll_gt = -torch.special.log_ndtr((mu - yb) / sig)
                    nll = torch.where(kb == 0, nll_eq, torch.where(kb == 1, nll_lt, nll_gt))
                    loss = (nll * wb).sum() / (wb.sum() * mu.shape[1]).clamp(min=1e-4)
                    m_eq_b = kd_t[bi_t] == 0
                    if m_eq_b.any():
                        tmed_b = _trunc_normal_median(mu[m_eq_b], sig[m_eq_b], lo_b_tmed, hi_b)
                        l1_scale = (1.0 / 20.0) if j in (3, 4) else 0.50
                        loss = loss + l1_scale * (torch.abs(tmed_b - yb[m_eq_b]) * wb[m_eq_b]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 12 and (ep % 4 == 0 or ep == epochs):
                    model.eval()
                    iv_p, _ = _eval_xt(xtr_t[in_va_eq_t])
                    mae = float(np.mean(np.abs(iv_p - y_iv)))
                    if mae < best_mae:
                        best_mae = mae
                        best_in_va, _ = _eval_xt(xtr_t[in_va_all_t])
                        best_ov, ov_pr = _eval_xt(xva_t)
                        best_ot, ot_pr = _eval_xt(xte_t)
                        if j == 4 and ov_pr is not None and ot_pr is not None:
                            best_ov_pr, best_ot_pr = ov_pr, ot_pr

            inner_oof[in_va_all, j] = best_in_va
            va_pred[:, j] += best_ov / n_inner
            te_pred[:, j] += best_ot / n_inner
            if j == 4:
                va_pr += best_ov_pr / n_inner
                te_pr += best_ot_pr / n_inner
            del model
            torch.cuda.empty_cache()

        if j == 3:
            inner_oof[:, 3] = np.clip(inner_oof[:, 3], 0.0, 99.0)
            va_pred[:, 3] = np.clip(va_pred[:, 3], 0.0, 99.0)
            te_pred[:, 3] = np.clip(te_pred[:, 3], 0.0, 99.0)

    return inner_oof, va_pred, te_pred, va_pr, te_pr


def train_censored_specialists(data: dict, feats: dict, c6a_fold: np.ndarray, dev: torch.device, force: bool = False) -> None:
    expected = ("tobit_truncmed_tabm", "censored_3d_sel_causilo", "censored_3d_sel_kumo")
    if not force and all((PREDS_DIR / f"{nm}.npz").exists() for nm in expected):
        print("[skip] All 3 censored specialists already cached in preds/", flush=True)
        return

    t0 = time.monotonic()
    P_clean = feats["transfer_pool_clean"]
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_emb_keys = sorted(k for k in feats if k.startswith("aev_plig_emb_"))
    b2_all_emb = np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32)
    c1_all_emb = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
    aev_all_emb = np.hstack([feats[ek] for ek in aev_emb_keys]).astype(np.float32)
    pslices = _build_pocket_slices()

    scal_base = np.hstack([
        feats["rdkit_2d"],
        feats["adme_domain_full3d"],
        feats["boltz2_scores_all15"],
        feats["chai1_scores_all5"],
        feats["aev_plig_scores_all15"],
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]

    oof_tb, te_tb = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_tb_o, pr_tb_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_cc, te_cc = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_ck, te_ck = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_cc_o, pr_cc_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_ck_o, pr_ck_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}
    k_budget = (260, 290, 290, 180, 280)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Build fold-pure multi-endpoint Tobit TabM feature matrix
        top_union = set()
        for j_u in range(5):
            top_union.update(int(x) for x in select_fold_topk_transfer(P_clean, y_eval[tr_idx, j_u], tr_idx, k_top=(40 if j_u == 4 else 80)))
        top_u_cols = np.array(sorted(top_union), dtype=np.int64)

        p_tr, p_va, p_te = [], [], []
        for si, mat in enumerate((np.hstack([scal_base, c6a_fold[k]]).astype(np.float32), P_clean[:, top_u_cols])):
            a, b, c = _qt_block(mat, tr_idx, va_idx, te_idx, seed=9400 + 17 * si + k)
            p_tr.append(a); p_va.append(b); p_te.append(c)
        g_svds = []
        for si, (src, nc) in enumerate((
            (b2_all_emb, 48),
            (c1_all_emb, 40),
            (aev_all_emb, 40),
            (feats["chemeleon"], 36),
            (feats["u2_vac_mean_boltz"], 40),
            (feats["u2_dock_all15_cnn"], 40),
            (feats["sel_ch_emb"], 36),
            (feats["sel_mf_emb"], 32),
            (feats["sel_u2_emb"], 36),
            (feats["oa_mega_emb"], 36),
        )):
            ab = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=9500 + 13 * si + k)
            g_svds.append(ab)
            p_tr.append(ab[0]); p_va.append(ab[1]); p_te.append(ab[2])

        xtr_t = torch.from_numpy(np.hstack(p_tr).astype(np.float32)).to(dev)
        xva_t = torch.from_numpy(np.hstack(p_va).astype(np.float32)).to(dev)
        xte_t = torch.from_numpy(np.hstack(p_te).astype(np.float32)).to(dev)

        tmed_tr, tmed_va, tmed_te, pr_va, pr_te = _fit_fold_tobit_truncmed_tabm(
            xtr_t, xva_t, xte_t, tr_idx, data, cluster_ids, k, dev
        )
        del xtr_t, xva_t, xte_t
        torch.cuda.empty_cache()

        oof_tb[va_idx], te_tb = tmed_va, te_tb + tmed_te / n_folds
        pr_tb_o[va_idx], pr_tb_t = pr_va, pr_tb_t + pr_te / n_folds

        # Now train Censored-Recovered Causilo 1.5 & Kumo-Tabular Large using bounded `tmed_tr` pseudo-labels on `<` & `>` rows!
        adme_3d_all = np.hstack([
            feats["adme_domain_full3d"], feats["boltz2_scores_all15"], feats["chai1_scores_all5"], feats["aev_plig_scores_all15"],
        ]).astype(np.float32)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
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

            top_ext = select_fold_topk_transfer(P_clean, y_eval[tr_idx, j], tr_idx, k_top=(45 if j == 4 else 145))
            X_d = np.hstack([
                adme_3d_all, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], P_clean[:, top_ext], c6a_fold[k],
            ]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr = [x[0] for x in g_svds]
            s_va = [x[1] for x in g_svds]
            s_te = [x[2] for x in g_svds]
            for si, (src, nc) in enumerate(((feats[u2_key], 40), (mj_mat, 36))):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=9700 + 11 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            for pk_list, prefix, nc_t, sd_off in (
                (B2_TARGET_PK[tgt], "boltz2_emb_", 44, 9800),
                (C1_TARGET_PK[tgt], "chai1_emb_", 36, 9840),
                (AEV_TARGET_PK[tgt], "aev_plig_emb_", 32, 9880),
            ):
                mats = [feats[f"{prefix}{pk}"] for pk in pk_list if f"{prefix}{pk}" in feats]
                if mats:
                    a, b, c = _svd_std_block(np.hstack(mats).astype(np.float32), tr_idx, va_idx, te_idx, nc=nc_t, seed=sd_off + k + j)
                    s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([tmed_tr, X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([tmed_va, X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([tmed_te, X_d[te_idx], *s_te]).astype(np.float32)
            n_anc = tmed_tr.shape[1]

            eq_k = data["eq_mask"][tr_idx, j]
            lt_k = data["lt_mask"][tr_idx, j]
            gt_k = data["gt_mask"][tr_idx, j]
            obs_any = eq_k | lt_k | gt_k

            lo_b, hi_b = ASSAY_BOUNDS[tgt]
            y_eq = y_eval[tr_idx, j][eq_k].astype(np.float32)
            if j == 1:
                y_eq = np.clip(y_eq, -1.6, 1.85)
            elif j == 3:
                y_eq = np.clip(y_eq, 0.0, 99.0)
            elif j == 4:
                y_eq = np.clip(y_eq, -10.0, 105.0)

            y_rec = np.full(len(tr_idx), np.nan, dtype=np.float32)
            y_rec[eq_k] = y_eq
            if j < 4:
                q01, q35, q65, q99 = [float(np.quantile(y_eq, q)) for q in (0.01, 0.35, 0.65, 0.99)]
                if lt_k.any():
                    y_rec[lt_k] = np.clip(tmed_tr[lt_k, j], max(lo_b, q01), q35).astype(np.float32)
                if gt_k.any():
                    y_rec[gt_k] = np.clip(tmed_tr[gt_k, j], q65, min(hi_b, q99)).astype(np.float32)

            fit_mask = obs_any if j < 4 else eq_k
            y_fit_all = y_rec[fit_mask]

            # Fit normalizer on uncensored `y_eq` so marginal uncensored quantiles stay 100% unshifted!
            qt_eq = QuantileTransformer(n_quantiles=min(512, len(y_eq)), output_distribution="normal", random_state=9942 + k + j)
            qt_eq.fit(y_eq.reshape(-1, 1))
            y_q_all = np.clip(qt_eq.transform(y_fit_all.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)

            m_sel = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=27,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=9942 + k + j, verbose=-1,
            )
            m_sel.fit(xtr[fit_mask], y_q_all)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.concatenate([np.arange(n_anc, dtype=np.int64), n_anc + np.argsort(-imp[n_anc:])[: min(k_budget[j] - n_anc, xtr.shape[1] - n_anc)]]))

            if j == 4:
                z_lo = float(qt_eq.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_eq.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vq, pc_tq, qcv, qct = _predict_causilo_reg_with_qtier(
                    xtr[fit_mask][:, cols], y_q_all, xva[:, cols], xte[:, cols], seed=9942 + k, lo_cut=z_lo, hi_cut=z_hi
                )
                pk_vq, pk_tq, qkv, qkt = _predict_kumo_reg_with_qtier(
                    xtr[fit_mask][:, cols], y_q_all, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=9942 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi
                )
                pr_cc_o[va_idx], pr_cc_t = qcv, pr_cc_t + qct / n_folds
                pr_ck_o[va_idx], pr_ck_t = qkv, pr_ck_t + qkt / n_folds
            else:
                pc_vq, pc_tq = _predict_causilo(xtr[fit_mask][:, cols], y_q_all, xva[:, cols], xte[:, cols], is_clf=False, seed=9942 + k)
                pk_vq, pk_tq = _predict_kumo_n(xtr[fit_mask][:, cols], y_q_all, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=9942 + k, num_estimators=16)

            pc_v = qt_eq.inverse_transform(pc_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pc_t = qt_eq.inverse_transform(pc_tq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_v = qt_eq.inverse_transform(pk_vq.reshape(-1, 1)).ravel().astype(np.float32)
            pk_t = qt_eq.inverse_transform(pk_tq.reshape(-1, 1)).ravel().astype(np.float32)
            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
            oof_cc[va_idx, j], te_cc[:, j] = pc_v, te_cc[:, j] + pc_t / n_folds
            oof_ck[va_idx, j], te_ck[:, j] = pk_v, te_ck[:, j] + pk_t / n_folds

        print(f"  [Censored Tobit-TruncMed + Recovered TFMs] fold {k}/{n_folds - 1} done ({time.monotonic() - tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    _log_and_save("tobit_truncmed_tabm", oof_tb, te_tb, pr_tb_o, pr_tb_t, data, dt)
    _log_and_save("censored_3d_sel_causilo", oof_cc, te_cc, pr_cc_o, pr_cc_t, data, dt)
    _log_and_save("censored_3d_sel_kumo", oof_ck, te_ck, pr_ck_o, pr_ck_t, data, dt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pillar", choices=("all", "struct3d", "curated_l2", "censored"), default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    data = load_canonical_data()
    feats, c6a_fold = load_complete_3d_and_selective_features(data)

    if args.pillar in ("all", "struct3d"):
        train_struct3d(data, feats, c6a_fold, force=args.force)
    if args.pillar in ("all", "curated_l2"):
        train_curated_l2(data, feats, c6a_fold, dev, force=args.force)
    if args.pillar in ("all", "censored"):
        train_censored_specialists(data, feats, c6a_fold, dev, force=args.force)


if __name__ == "__main__":
    main()
