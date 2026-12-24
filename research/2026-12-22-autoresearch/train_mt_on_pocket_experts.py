"""Direction B: Multi-Target C2 TabM fed Target-Specific Pocket Expert Features & Trained on Pocket-Expert Errors!

100% Zero-Leakage Nested Architecture (strictly inside each outer fold k in 0..6):
- Stage 1 (Target-Specific Pocket Experts — Strictly Inside tr_idx_k):
    Run 5-fold cluster-disjoint inner CV of target-specific `Kumo-Tabular Large` (undiluted matched pockets:
    6 CYPs -> HLM, P-gp/BCRP -> MDCK, HSA1/2+AGP -> PPB, OCT2/OAT1/MATE1 -> RPTEC, KCNH2 -> hERG)
    to produce 100% honest out-of-fold pocket predictions `pkt_tr_oof (N_tr, 5)`, plus `pkt_va`, `pkt_te`.
- Stage 2 (Multi-Target Models consuming Target-Specific Pocket Experts):
    1. `mm_tabm_with_pocket_feats`: Multi-target C2 TabM (log1p RPTEC, inv-cluster weights) receiving all 5
       pocket-expert predictions `pkt_pred_5` alongside the full Mega multi-modal feature store!
    2. `mm_tabm_on_pocket_resid`  : Multi-target C2 TabM explicitly predicting the joint 5-endpoint RESIDUAL
       `r = y - pkt_pred` (with exact C2 censored bounds shifted by `-pkt_pred`!!), so multi-target C2 learning
       directly fixes pocket-expert errors using cross-endpoint transfer + 30.5% censored HLM molecules!
"""

from __future__ import annotations

import gc
import os
import time
import warnings
from collections import Counter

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
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups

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
from train_causilo_kumo_v2 import _predict_kumo_n
from train_new_tfms import _build_pocket_fold, _select_top_k
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _cluster_inner_folds, _load_u2_vac_cls, _qt_fit
from train_target_specific import _build_pocket_slices

warnings.filterwarnings("ignore")


def _inv_cluster_w(tr_idx: np.ndarray, cluster_ids: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    cnt = Counter(int(cluster_ids[i]) for i in tr_idx)
    w = np.array([(1.0 / max(cnt[int(cluster_ids[i])], 1)) ** alpha for i in tr_idx], dtype=np.float32)
    return (w / np.mean(w)).astype(np.float32)


def _train_mt_tabm_stage2(
    x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray,
    pkt_tr: np.ndarray, pkt_va: np.ndarray, pkt_te: np.ndarray,
    tr_idx: np.ndarray, data: dict, cluster_ids: np.ndarray,
    residual_mode: bool, n_inner: int = 6, epochs: int = 56, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device("cuda")
    lo_all = data["L"][tr_idx].copy()
    hi_all = data["U"][tr_idx].copy()
    cl_w = _inv_cluster_w(tr_idx, cluster_ids, alpha=0.4)
    w_all = data["W"][tr_idx].copy() * cl_w[:, None]
    w_all[data["lt_mask"][tr_idx, 0], 0] *= 0.70  # gentler HLM < left-censoring weight
    y_ev_all = data["y_eval"][tr_idx].copy()

    # Transform RPTEC (col 3) into log1p space for targets AND pocket anchor
    p_tr_t = pkt_tr.copy()
    p_va_t = pkt_va.copy()
    p_te_t = pkt_te.copy()
    for arr in (lo_all, hi_all, y_ev_all):
        fin = np.isfinite(arr[:, 3])
        arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))
    p_tr_t[:, 3] = np.log1p(np.clip(p_tr_t[:, 3], 0.0, None))
    p_va_t[:, 3] = np.log1p(np.clip(p_va_t[:, 3], 0.0, None))
    p_te_t[:, 3] = np.log1p(np.clip(p_te_t[:, 3], 0.0, None))

    if residual_mode:
        # Shift targets & censoring bounds by -p_tr_t so TabM learns exact C2 residual (y - pkt)!
        lo_all = np.where(np.isfinite(lo_all), lo_all - p_tr_t, -np.inf)
        hi_all = np.where(np.isfinite(hi_all), hi_all - p_tr_t, np.inf)
        y_ev_all = np.where(np.isfinite(y_ev_all), y_ev_all - p_tr_t, np.nan)

    # Track-1 aligned target weights
    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    x_va_t, x_te_t = torch.from_numpy(x_va).to(dev), torch.from_numpy(x_te).to(dev)
    va_bag, te_bag = np.zeros((len(x_va), 5)), np.zeros((len(x_te), 5))

    for s in range(n_inner):
        in_tr, in_va = np.flatnonzero(sub != s), np.flatnonzero(sub == s)
        med_np = np.array([float(np.nanmedian(y_ev_all[in_tr, j])) for j in range(5)], dtype=np.float32)
        sc_np = np.array([max(float(np.nanmean(np.abs(y_ev_all[in_tr, j] - np.nanmean(y_ev_all[in_tr, j])))), 1e-4) for j in range(5)], dtype=np.float32)
        med_t, sc_t = torch.from_numpy(med_np).to(dev), torch.from_numpy(sc_np).to(dev)

        lo_t, hi_t, wt_t = torch.from_numpy(lo_all[in_tr]).to(dev), torch.from_numpy(hi_all[in_tr]).to(dev), torch.from_numpy(w_all[in_tr]).to(dev)
        hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
        lo_z = torch.where(hl_t, (lo_t - med_t) / sc_t, torch.zeros_like(lo_t))
        hi_z = torch.where(hh_t, (hi_t - med_t) / sc_t, torch.zeros_like(hi_t))

        x_in_tr, x_in_va = torch.from_numpy(x_tr[in_tr]).to(dev), torch.from_numpy(x_tr[in_va]).to(dev)
        y_in_va_orig = data["y_eval"][tr_idx[in_va]]
        p_in_va_t = p_tr_t[in_va]

        torch.manual_seed(seed * 29 + s)
        model = TabMModel(
            n_num_features=x_tr.shape[1], cat_cardinalities=[], n_classes=5,
            backbone={"type": "MLP", "n_blocks": 3, "d_block": 512, "dropout": 0.35},
            bins=None, num_embeddings=None, arch_type="tabm-mini", k=32, share_training_batches=True,
        ).to(dev)
        opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_e = np.full(5, np.inf)
        best_va, best_te = np.zeros((len(x_va), 5), dtype=np.float32), np.zeros((len(x_te), 5), dtype=np.float32)

        def _decode(raw_pred: np.ndarray, anchor: np.ndarray) -> np.ndarray:
            out = raw_pred + anchor if residual_mode else raw_pred
            out = out.copy()
            out[:, 3] = np.expm1(np.clip(out[:, 3], -1.0, 5.0))
            return out

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(in_tr), device=dev)
            for st in range(0, len(in_tr), 128):
                bi = perm[st : st + 128]
                opt.zero_grad(set_to_none=True)
                pz = model(x_in_tr[bi], None)
                err = torch.where(hl_t[bi].unsqueeze(1), F.relu(lo_z[bi].unsqueeze(1) - pz), torch.zeros_like(pz)) + torch.where(
                    hh_t[bi].unsqueeze(1), F.relu(pz - hi_z[bi].unsqueeze(1)), torch.zeros_like(pz)
                )
                denom = wt_t[bi].unsqueeze(1).sum(dim=0).clamp(min=1e-4)
                loss = (tgt_w_t * ((wt_t[bi].unsqueeze(1) * err).sum(dim=0) / denom).mean(dim=0)).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_raw = (torch.cat([model(x_in_va[i : i + 512], None).mean(1) for i in range(0, len(in_va), 512)]) * sc_t + med_t).cpu().numpy()
                    iv_p = _decode(iv_raw, p_in_va_t)
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_in_va_orig[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_p[mj, j] - y_in_va_orig[mj, j])))
                            if ej < best_e[j]:
                                best_e[j] = ej
                                imp_j.append(j)
                    if imp_j:
                        ov_raw = (torch.cat([model(x_va_t[i : i + 512], None).mean(1) for i in range(0, len(x_va), 512)]) * sc_t + med_t).cpu().numpy()
                        ot_raw = (torch.cat([model(x_te_t[i : i + 512], None).mean(1) for i in range(0, len(x_te), 512)]) * sc_t + med_t).cpu().numpy()
                        ov = _decode(ov_raw, p_va_t)
                        ot = _decode(ot_raw, p_te_t)
                        for j in imp_j:
                            best_va[:, j] = ov[:, j]
                            best_te[:, j] = ot[:, j]

        va_bag += best_va / n_inner
        te_bag += best_te / n_inner
        del model
        torch.cuda.empty_cache()

    return va_bag.astype(np.float32), te_bag.astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    feats["moljepa_next4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_p.append(np.load(p_cb)["preds"].astype(np.float32))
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
    y_eval = data["y_eval"]
    pslices = _build_pocket_slices()

    oof_feat = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_feat = np.zeros((n_te, 5), dtype=np.float64)
    oof_resid = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_resid = np.zeros((n_te, 5), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        sub5 = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=5, seed=300 + k)

        # Stage 1: Honest 5-fold inner OOF of target-specific Kumo-Pocket experts strictly inside tr_idx_k
        pkt_tr = np.zeros((len(tr_idx), 5), dtype=np.float32)
        pkt_va = np.zeros((len(va_idx), 5), dtype=np.float32)
        pkt_te = np.zeros((n_te, 5), dtype=np.float32)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            xtr_p, xva_p, xte_p = _build_pocket_fold(tgt, pslices[tgt], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k + j)
            mj_all = np.isfinite(y_eval[tr_idx, j])
            cols_j = _select_top_k(xtr_p[mj_all], y_eval[tr_idx, j][mj_all], min(220, xtr_p.shape[1]), is_clf=False, seed=42 + k + j)
            yj_all = y_eval[tr_idx, j].copy()
            if j == 3:
                fin = np.isfinite(yj_all)
                yj_all[fin] = np.log1p(np.clip(yj_all[fin], 0.0, None))

            # 5-fold inner OOF on tr_idx_k (so pkt_tr has ZERO in-sample leakage!)
            for s in range(5):
                itr = (sub5 != s) & np.isfinite(yj_all)
                iva = sub5 == s
                pv_in, _ = _predict_kumo_n(xtr_p[itr][:, cols_j], yj_all[itr], xtr_p[iva][:, cols_j], xtr_p[:1, cols_j], is_clf=False, model_cache=kumo_cache, seed=42 + 10 * k + s, num_estimators=8)
                if j == 3:
                    pv_in = np.expm1(np.clip(pv_in, -1.0, 5.0))
                pkt_tr[iva, j] = pv_in

            # Full tr_idx fit -> predict va_idx and te_idx
            pv_out, pt_out = _predict_kumo_n(xtr_p[mj_all][:, cols_j], yj_all[mj_all], xva_p[:, cols_j], xte_p[:, cols_j], is_clf=False, model_cache=kumo_cache, seed=99 + k, num_estimators=12)
            if j == 3:
                pv_out = np.expm1(np.clip(pv_out, -1.0, 5.0))
                pt_out = np.expm1(np.clip(pt_out, -1.0, 5.0))
            pkt_va[:, j] = pv_out
            pkt_te[:, j] = pt_out

        # Stage 2: Build Mega TabM features augmented with QT-normalized 5 pocket-expert predictions
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        qp_tr, qp_va, qp_te = _qt_fit(pkt_tr, pkt_va, pkt_te, seed=77 + k)
        xa_tr = np.hstack([xm_tr, qp_tr])
        xa_va = np.hstack([xm_va, qp_va])
        xa_te = np.hstack([xm_te, qp_te])

        # Variant B1: Multi-target TabM with pocket experts as features
        vf, tf = _train_mt_tabm_stage2(xa_tr, xa_va, xa_te, pkt_tr, pkt_va, pkt_te, tr_idx, data, cluster_ids, residual_mode=False, seed=400 + k)
        oof_feat[va_idx] = vf
        te_feat += tf / n_folds

        # Variant B2: Multi-target C2 TabM trained explicitly on pocket-expert errors (y - pkt_pred)
        vr, tr_ = _train_mt_tabm_stage2(xa_tr, xa_va, xa_te, pkt_tr, pkt_va, pkt_te, tr_idx, data, cluster_ids, residual_mode=True, seed=500 + k)
        oof_resid[va_idx] = vr
        te_resid += tr_ / n_folds

        print(f"  MT-on-Pocket fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)
        del xm_tr, xm_va, xm_te, xa_tr, xa_va, xa_te
        gc.collect()

    dt = time.monotonic() - t0
    mf = evaluate_novel_oof(oof_feat[nov_idx], data)
    mr = evaluate_novel_oof(oof_resid[nov_idx], data)
    print(format_metrics_line("mm_tabm_with_pocket_feats", mf, sec=dt), flush=True)
    print(format_metrics_line("mm_tabm_on_pocket_resid", mr, sec=dt), flush=True)
    save_model_preds("mm_tabm_with_pocket_feats", oof_feat[nov_idx], te_feat.astype(np.float32))
    save_model_preds("mm_tabm_on_pocket_resid", oof_resid[nov_idx], te_resid.astype(np.float32))
    pd.DataFrame([{"model": "mm_tabm_with_pocket_feats", **mf}, {"model": "mm_tabm_on_pocket_resid", **mr}]).to_csv(EXP_DIR / "metrics_mt_on_pocket.csv", index=False)


if __name__ == "__main__":
    main()
