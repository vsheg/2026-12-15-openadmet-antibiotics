"""Target-Specific Pocket Residual Experts trained on Strictly Nested Inner-OOF Errors of Multi-Target TabM.

Zero-leakage residual boosting architecture:
- Strictly inside each outer fold k in 0..6 (va_idx NEVER seen):
  Stage 1 (Multi-Target Anchor):
    Run 5-fold cluster-disjoint inner CV of multi-target TabM (`mm_tabm_log_rptec`, C2 censored loss) inside tr_idx_k.
    -> Produces 100% honest out-of-fold base predictions `base_tr_oof` on tr_idx_k, plus `base_va`, `base_te`.
  Stage 2 (Target-Specific Pocket Residual Experts):
    For each endpoint j in 0..4, compute honest residual `r_tr = y_tr - base_tr_oof[:, j]` (in log1p space for RPTEC).
    Build undiluted matched-pocket feature matrix (pocket GNINA/DrugCLIP/SAND/ProLIF residue contacts + pocket u2_dock
    + target Mol-JEPA + RDKit2D + Mega/84-task OneADMET + C6a + all 5 multi-target base predictions `base_pred_all5`!).
    Select top-320 features for predicting the RESIDUAL strictly inside tr_idx_k via LGBM L1 gain.
    Fit BOTH:
      1. `kumo_pocket_resid`    : NVIDIA Kumo-Tabular Large (q500 exact L1 median residual, num_estimators=16)
      2. `causilo_pocket_resid` : Causilo 1.5 (output_type="median" exact L1 median residual)
    Final prediction: `y_hat = base_pred + r_hat` (or `expm1(log1p(clip(base,0)) + r_hat)` for RPTEC).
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
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from sklearn.decomposition import TruncatedSVD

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
from train_new_tfms import _predict_causilo
from train_tabm_v2_and_pocket import _build_mega_tabm_fold, _cluster_inner_folds, _load_u2_vac_cls
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")


def _inner_oof_multitask_tabm(
    x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray,
    tr_idx: np.ndarray, data: dict, cluster_ids: np.ndarray,
    n_inner: int = 5, epochs: int = 54, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly inside-fold 5-fold cluster-disjoint inner OOF of multi-target TabM (C2 + log1p RPTEC)."""
    dev = torch.device("cuda")
    lo_all = data["L"][tr_idx].copy()
    hi_all = data["U"][tr_idx].copy()
    w_all = data["W"][tr_idx].copy()
    y_ev_all = data["y_eval"][tr_idx].copy()
    for arr in (lo_all, hi_all, y_ev_all):
        fin = np.isfinite(arr[:, 3])
        arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))

    sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=n_inner, seed=seed)
    x_va_t = torch.from_numpy(x_va).to(dev)
    x_te_t = torch.from_numpy(x_te).to(dev)

    tr_oof = np.zeros((len(x_tr), 5), dtype=np.float32)
    va_bag = np.zeros((len(x_va), 5), dtype=np.float64)
    te_bag = np.zeros((len(x_te), 5), dtype=np.float64)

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

        torch.manual_seed(seed * 31 + s)
        model = TabMModel(
            n_num_features=x_tr.shape[1], cat_cardinalities=[], n_classes=5,
            backbone={"type": "MLP", "n_blocks": 3, "d_block": 512, "dropout": 0.35},
            bins=None, num_embeddings=None, arch_type="tabm-mini", k=32, share_training_batches=True,
        ).to(dev)
        opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.1e-3, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_e = np.full(5, np.inf)
        best_iv = np.zeros((len(in_va), 5), dtype=np.float32)
        best_va = np.zeros((len(x_va), 5), dtype=np.float32)
        best_te = np.zeros((len(x_te), 5), dtype=np.float32)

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
                obs = (wt_t[bi].unsqueeze(1) > 0).sum(dim=0).clamp(min=1).float()
                loss = ((wt_t[bi].unsqueeze(1) * err).sum(dim=0) / obs).mean(dim=0).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.inference_mode():
                    iv_p = (torch.cat([model(x_in_va[i : i + 512], None).mean(1) for i in range(0, len(in_va), 512)]) * sc_t + med_t).cpu().numpy()
                    iv_p[:, 3] = np.expm1(np.clip(iv_p[:, 3], -1.0, 5.0))
                    imp_j = []
                    for j in range(5):
                        mj = np.isfinite(y_in_va_orig[:, j])
                        if mj.any():
                            ej = float(np.mean(np.abs(iv_p[mj, j] - y_in_va_orig[mj, j])))
                            if ej < best_e[j]:
                                best_e[j] = ej
                                imp_j.append(j)
                    if imp_j:
                        ov = (torch.cat([model(x_va_t[i : i + 512], None).mean(1) for i in range(0, len(x_va), 512)]) * sc_t + med_t).cpu().numpy()
                        ot = (torch.cat([model(x_te_t[i : i + 512], None).mean(1) for i in range(0, len(x_te), 512)]) * sc_t + med_t).cpu().numpy()
                        ov[:, 3] = np.expm1(np.clip(ov[:, 3], -1.0, 5.0))
                        ot[:, 3] = np.expm1(np.clip(ot[:, 3], -1.0, 5.0))
                        for j in imp_j:
                            best_iv[:, j] = iv_p[:, j]
                            best_va[:, j] = ov[:, j]
                            best_te[:, j] = ot[:, j]

        tr_oof[in_va] = best_iv
        va_bag += best_va / n_inner
        te_bag += best_te / n_inner
        del model
        torch.cuda.empty_cache()

    return tr_oof, va_bag.astype(np.float32), te_bag.astype(np.float32)


def _build_pocket_resid_feats(
    tgt: str, ps: dict, feats: dict, c6a_k: np.ndarray,
    base_tr: np.ndarray, base_va: np.ndarray, base_te: np.ndarray,
    tr_idx, va_idx, te_idx, seed: int,
):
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
        pocket_phys, pr_act[:, : min(200, pr_act.shape[1])],
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k,
    ]).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)

    s_tr, s_va, s_te = [], [], []
    for src, nc in (
        (feats[u2_key], 80), (feats["u2_vac_mean_boltz"], 64), (feats["oa_mega_emb"], 80),
        (feats["chemeleon"], 64), (mj_mat, 64), (pr_csr, 64),
    ):
        svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=seed)
        s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        s_va.append(svd.transform(src[va_idx]).astype(np.float32))
        s_te.append(svd.transform(src[te_idx]).astype(np.float32))

    # First 5 columns are ALWAYS the multi-target anchor predictions (force-kept!)
    return (
        np.hstack([base_tr, X_d[tr_idx], *s_tr]).astype(np.float32),
        np.hstack([base_va, X_d[va_idx], *s_va]).astype(np.float32),
        np.hstack([base_te, X_d[te_idx], *s_te]).astype(np.float32),
    )


def _select_resid_cols(xtr: np.ndarray, rtr: np.ndarray, k_feat: int, seed: int) -> np.ndarray:
    m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=seed, verbose=-1)
    m.fit(xtr, rtr)
    imp = m.booster_.feature_importance(importance_type="gain")
    # Force-keep first 5 multi-target anchor prediction cols + top (k_feat-5) residual features
    rest = 5 + np.argsort(-imp[5:])[: min(k_feat - 5, xtr.shape[1] - 5)]
    return np.sort(np.concatenate([np.arange(5, dtype=np.int64), rest]))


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

    oof_base = np.full((n_tr, 5), np.nan, dtype=np.float32)
    oof_kumo = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_kumo = np.zeros((n_te, 5), dtype=np.float64)
    oof_caus = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te_caus = np.zeros((n_te, 5), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Stage 1: Honest 5-fold inner OOF of multi-target TabM strictly inside tr_idx_k
        xm_tr, xm_va, xm_te = _build_mega_tabm_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
        b_tr, b_va, b_te = _inner_oof_multitask_tabm(xm_tr, xm_va, xm_te, tr_idx, data, cluster_ids, n_inner=5, epochs=54, seed=42 + k)
        oof_base[va_idx] = b_va
        del xm_tr, xm_va, xm_te
        gc.collect()

        # Stage 2: Target-specific pocket experts trained strictly on honest residuals (y_tr - b_tr)
        for j, tgt in enumerate(ALL_REG_TARGETS):
            mj = np.isfinite(y_eval[tr_idx, j])
            xtr, xva, xte = _build_pocket_resid_feats(
                tgt, pslices[tgt], feats, c6a_fold[k], b_tr, b_va, b_te, tr_idx, va_idx, te_idx, seed=100 + k + j
            )
            if j == 3:
                r_tr = np.log1p(np.clip(y_eval[tr_idx, j][mj], 0.0, None)) - np.log1p(np.clip(b_tr[mj, j], 0.0, None))
            else:
                r_tr = y_eval[tr_idx, j][mj] - b_tr[mj, j]

            cols_j = _select_resid_cols(xtr[mj], r_tr, k_feat=320, seed=200 + k + j)

            rk_va, rk_te = _predict_kumo_n(xtr[mj][:, cols_j], r_tr, xva[:, cols_j], xte[:, cols_j], is_clf=False, model_cache=kumo_cache, seed=42 + k, num_estimators=16)
            rc_va, rc_te = _predict_causilo(xtr[mj][:, cols_j], r_tr, xva[:, cols_j], xte[:, cols_j], is_clf=False, seed=42 + k)

            if j == 3:
                pk_va = np.expm1(np.clip(np.log1p(np.clip(b_va[:, j], 0.0, None)) + rk_va, -1.0, 5.0))
                pk_te = np.expm1(np.clip(np.log1p(np.clip(b_te[:, j], 0.0, None)) + rk_te, -1.0, 5.0))
                pc_va = np.expm1(np.clip(np.log1p(np.clip(b_va[:, j], 0.0, None)) + rc_va, -1.0, 5.0))
                pc_te = np.expm1(np.clip(np.log1p(np.clip(b_te[:, j], 0.0, None)) + rc_te, -1.0, 5.0))
            else:
                pk_va, pk_te = b_va[:, j] + rk_va, b_te[:, j] + rk_te
                pc_va, pc_te = b_va[:, j] + rc_va, b_te[:, j] + rc_te

            oof_kumo[va_idx, j] = pk_va.astype(np.float32)
            te_kumo[:, j] += pk_te / n_folds
            oof_caus[va_idx, j] = pc_va.astype(np.float32)
            te_caus[:, j] += pc_te / n_folds

        print(f"  Pocket residual boosting fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    mb = evaluate_novel_oof(oof_base[nov_idx], data)
    mk = evaluate_novel_oof(oof_kumo[nov_idx], data)
    mc = evaluate_novel_oof(oof_caus[nov_idx], data)
    print(format_metrics_line("base_tabm_inner5_anchor", mb, sec=dt), flush=True)
    print(format_metrics_line("kumo_pocket_resid", mk, sec=dt), flush=True)
    print(format_metrics_line("causilo_pocket_resid", mc, sec=dt), flush=True)

    save_model_preds("kumo_pocket_resid", oof_kumo[nov_idx], te_kumo.astype(np.float32))
    save_model_preds("causilo_pocket_resid", oof_caus[nov_idx], te_caus.astype(np.float32))
    pd.DataFrame([
        {"model": "base_tabm_inner5_anchor", **mb},
        {"model": "kumo_pocket_resid", **mk},
        {"model": "causilo_pocket_resid", **mc},
    ]).to_csv(EXP_DIR / "metrics_pocket_residual.csv", index=False)


if __name__ == "__main__":
    main()
