"""Causilo 1.5 & NVIDIA Kumo-Tabular Large v2: Wider Embeddings, Modality-Pure Views, & Inside-Fold Censored Context!

Hypotheses tested (strictly 7-fold pure-novel Butina, ZERO outer validation peeking):
1. Feature starvation fix (`wide450` + richer 96-128d SVDs + Kumo `num_estimators=16`):
   In v1, Kumo/Causilo only saw 48d SVD per block and 250 LGBM-pruned features (which under-ranks dense neural embeddings).
2. Modality-pure 2D+JEPA+OneADMET view (`2d_jepa_oa`, ZERO docking noise):
   Our LOO ablation proved pure 2D+JEPA+OA is the #1 ensemble diversity donor on RPTEC (+0.0072)!
3. Inside-Fold C2-Imputed Censored Context (`hlm_cens`):
   Causilo & Kumo dropped 30.5% censored HLM (<23.1 / >1108.8) & 18.4% censored MDCK rows, scoring 0.880-0.888 on HLM
   vs TabM's 0.850. Strictly inside tr_idx_k, we fit a fast C2_Bounded_MAE_w025 ridge/TabM latent imputer ONLY on tr_idx_k,
   impute censored rows clipped strictly inside their observed bound (<= LOQ for '<', >= ULOQ for '>'), and feed all
   +1,383 censored HLM molecules into Causilo 1.5 and Kumo-Tabular Large's in-context prompt!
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
import torch.nn.functional as F
from autogluon.tabular.models.tabm.tabm_reference import Model as TabMModel
from autogluon.tabular.models.tabm.tabm_reference import make_parameter_groups
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer, RobustScaler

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
from train_new_tfms import _impute_median, _predict_causilo
from train_tabm_v2_and_pocket import _load_u2_vac_cls, _qt_fit, _svd_rob

warnings.filterwarnings("ignore")


def _select_hybrid_cols(x_tr: np.ndarray, y_tr: np.ndarray, n_scalar: int, k_scalar: int, k_svd: int, is_clf: bool, seed: int) -> np.ndarray:
    """Balanced selection: pick Top-k_scalar from tabular/OA/docking scalars + Top-k_svd from dense embedding SVDs!"""
    if is_clf:
        m = lgb.LGBMClassifier(n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr.astype(int))
    else:
        m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr)
    imp = m.booster_.feature_importance(importance_type="gain")
    sc_top = np.argsort(-imp[:n_scalar])[: min(k_scalar, n_scalar)]
    svd_imp = imp[n_scalar:]
    svd_top = n_scalar + np.argsort(-svd_imp)[: min(k_svd, len(svd_imp))]
    return np.sort(np.concatenate([sc_top, svd_top]))


def _predict_kumo_n(xtr, ytr, xva, xte, is_clf: bool, model_cache: dict, seed: int, num_estimators: int = 16):
    import sdm

    dev = torch.device("cuda")
    xtr, xva, xte = _impute_median(xtr, xva, xte)
    key = "clf" if is_clf else "reg"
    if key not in model_cache:
        model_cache[key] = sdm.models.KumoTabular(
            task="classification" if is_clf else "regression", size="large", pretrained=True, device=dev
        )
    model = model_cache[key]
    cols = [f"f{i}" for i in range(xtr.shape[1])]
    df_all = pd.DataFrame(np.vstack([xtr, xva, xte]), columns=cols)
    stypes = {c: "numerical" for c in cols}
    n_tr, n_va = len(xtr), len(xva)

    tbl_x = sdm.TableTensor.from_pandas(df_all, stypes=stypes, device=dev)
    if is_clf:
        tbl_y = sdm.TableTensor.from_pandas(pd.DataFrame({"y": ytr.astype(int)}), stypes={"y": "categorical"}, device=dev)["y"]
    else:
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
    if is_clf:
        cols_c = ["0", "1", "2"] if "0" in df_o.columns else [0, 1, 2]
        arr = df_o[cols_c].to_numpy(dtype=np.float32)
        pv, pt = arr[:n_va], arr[n_va:]
    else:
        arr = df_o["q500"].to_numpy(dtype=np.float32) if "q500" in df_o.columns else np.median(df_o.to_numpy(dtype=np.float32), axis=1)
        pv, pt = arr[:n_va], arr[n_va:]
    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    return pv, pt


def _fit_c2_censored_imputer_fold(x_tr: np.ndarray, tr_idx: np.ndarray, data: dict, seed: int) -> np.ndarray:
    """Strictly inside-fold C2_Bounded_MAE_w025 latent TabM imputer (ZERO outer val access!).
    Returns latent predictions (len(tr_idx), 5) in eval space (log1p for RPTEC) for imputing censored '<'/'>' training rows.
    """
    dev = torch.device("cuda")
    x_tr_imp, _, _ = _impute_median(x_tr, x_tr[:1], x_tr[:1])
    sc = RobustScaler()
    x_s = np.clip(sc.fit_transform(x_tr_imp), -8.0, 8.0).astype(np.float32)
    x_t = torch.from_numpy(x_s).to(dev)

    lo = data["L"][tr_idx].copy()
    hi = data["U"][tr_idx].copy()
    wt = data["W"][tr_idx].copy()
    y_ev = data["y_eval"][tr_idx].copy()
    for arr in (lo, hi, y_ev):
        fin = np.isfinite(arr[:, 3])
        arr[fin, 3] = np.log1p(np.clip(arr[fin, 3], 0.0, None))

    med = np.array([float(np.nanmedian(y_ev[:, j])) for j in range(5)], dtype=np.float32)
    mad = np.array([max(float(np.nanmean(np.abs(y_ev[:, j] - np.nanmean(y_ev[:, j])))), 1e-4) for j in range(5)], dtype=np.float32)
    med_t, mad_t = torch.from_numpy(med).to(dev), torch.from_numpy(mad).to(dev)

    lo_t, hi_t, wt_t = torch.from_numpy(lo).to(dev), torch.from_numpy(hi).to(dev), torch.from_numpy(wt).to(dev)
    hl_t, hh_t = torch.isfinite(lo_t), torch.isfinite(hi_t)
    lo_z = torch.where(hl_t, (lo_t - med_t) / mad_t, torch.zeros_like(lo_t))
    hi_z = torch.where(hh_t, (hi_t - med_t) / mad_t, torch.zeros_like(hi_t))

    torch.manual_seed(seed)
    model = TabMModel(
        n_num_features=x_s.shape[1], cat_cardinalities=[], n_classes=5,
        backbone={"type": "MLP", "n_blocks": 2, "d_block": 384, "dropout": 0.35},
        bins=None, num_embeddings=None, arch_type="tabm-mini", k=16, share_training_batches=True,
    ).to(dev)
    opt = torch.optim.AdamW(make_parameter_groups(model), lr=1.2e-3, weight_decay=2.5e-2)
    for _ in range(30):
        model.train()
        perm = torch.randperm(len(x_s), device=dev)
        for st in range(0, len(x_s), 128):
            bi = perm[st : st + 128]
            opt.zero_grad(set_to_none=True)
            pz = model(x_t[bi], None)
            err = torch.where(hl_t[bi].unsqueeze(1), F.relu(lo_z[bi].unsqueeze(1) - pz), torch.zeros_like(pz)) + torch.where(
                hh_t[bi].unsqueeze(1), F.relu(pz - hi_z[bi].unsqueeze(1)), torch.zeros_like(pz)
            )
            obs = (wt_t[bi].unsqueeze(1) > 0).sum(dim=0).clamp(min=1).float()
            loss = ((wt_t[bi].unsqueeze(1) * err).sum(dim=0) / obs).mean(dim=0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.inference_mode():
        pred = (torch.cat([model(x_t[i : i + 512], None).mean(1) for i in range(0, len(x_s), 512)]) * mad_t + med_t).cpu().numpy()
    del model, x_t
    torch.cuda.empty_cache()
    return pred.astype(np.float32)


def _build_wide_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int, mode: str):
    if mode == "2d_jepa_oa":
        sc_parts = [feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k]
        svd_specs = [
            ("chemeleon", 96), ("oa_chemeleon_emb", 96), ("oa_mega_emb", 128),
            ("oa_fp_mlp_emb", 64), ("oa_molformer_emb", 64), ("oa_chemberta_emb", 48), ("moljepa_top4", 128), ("moljepa_next4", 64),
        ]
    else:  # wide450 or cens
        sc_parts = [
            feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"],
            feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"],
            feats["prolif_summary"], feats["u2_dock_shifts"], c6a_k,
        ]
        svd_specs = [
            ("chemeleon", 96), ("oa_chemeleon_emb", 96), ("oa_mega_emb", 128),
            ("u2_vac_mean_boltz", 96), ("u2_vac_cls_boltz", 64), ("u2_dock_all15_cnn", 96),
            ("moljepa_top4", 96), ("moljepa_next4", 64), ("oa_fp_mlp_emb", 64),
            ("oa_molformer_emb", 48), ("oa_chemberta_emb", 48), ("prolif_res_csr", 80),
        ]

    X_d = np.hstack(sc_parts).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)
    n_scalar = X_d.shape[1]
    s_tr, s_va, s_te = [], [], []
    for bname, nc in svd_specs:
        if bname not in feats:
            continue
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        s_tr.append(svd.fit_transform(feats[bname][tr_idx]).astype(np.float32))
        s_va.append(svd.transform(feats[bname][va_idx]).astype(np.float32))
        s_te.append(svd.transform(feats[bname][te_idx]).astype(np.float32))
    return np.hstack([X_d[tr_idx], *s_tr]), np.hstack([X_d[va_idx], *s_va]), np.hstack([X_d[te_idx], *s_te]), n_scalar


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="kumo_wide450,causilo_wide450,kumo_2d_jepa_oa,causilo_2d_jepa_oa,kumo_cens,causilo_cens")
    args = ap.parse_args()
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]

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
        dcb = np.load(p_cb)
        oa_p.append(dcb["preds"].astype(np.float32))
        feats["oa_chemberta_emb"] = dcb["emb"].astype(np.float32)
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    # Cache built fold views so Kumo & Causilo share identical fold-pure matrices!
    view_cache: dict[str, dict] = {}
    needed_views = {m.split("_", 1)[1] for m in wanted}
    for vw in sorted(needed_views):
        base_mode = "2d_jepa_oa" if vw == "2d_jepa_oa" else "wide450"
        if base_mode in view_cache:
            continue
        print(f"Building 7 fold-pure '{base_mode}' matrices + balanced scalar/SVD Top-420 selectors ...", flush=True)
        tabs, top_reg, top_clf, c2_imp = [], [[None] * 5 for _ in range(n_folds)], [None] * n_folds, [None] * n_folds
        k_sc, k_sv = (200, 200) if base_mode == "2d_jepa_oa" else (240, 200)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte, n_sc = _build_wide_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k, mode=base_mode)
            tabs.append((xtr, xva, xte))
            for j in range(5):
                mj = np.isfinite(y_eval[tr_idx, j])
                top_reg[k][j] = _select_hybrid_cols(xtr[mj], y_eval[tr_idx, j][mj], n_sc, k_sc, k_sv, is_clf=False, seed=42 + k + j)
            mh = np.isfinite(herg_tier[tr_idx])
            top_clf[k] = _select_hybrid_cols(xtr[mh], herg_tier[tr_idx][mh], n_sc, k_sc, k_sv, is_clf=True, seed=142 + k)
            if "cens" in needed_views and base_mode == "wide450":
                c2_imp[k] = _fit_c2_censored_imputer_fold(xtr, tr_idx, data, seed=700 + k)
        view_cache[base_mode] = {"tabs": tabs, "top_reg": top_reg, "top_clf": top_clf, "c2_imp": c2_imp}

    kumo_cache: dict = {}
    rows = []
    for mname in wanted:
        t0 = time.monotonic()
        fam, vw = mname.split("_", 1)
        base_mode = "2d_jepa_oa" if vw == "2d_jepa_oa" else "wide450"
        use_cens = vw == "cens"
        vc = view_cache[base_mode]

        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
        te_pr = np.zeros((n_te, 3), dtype=np.float64)

        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte = vc["tabs"][k]

            for j in range(5):
                cols_j = vc["top_reg"][k][j]
                if use_cens and j in (0, 1, 2, 3):
                    # Combine uncensored '=' rows + strictly inside-fold C2-imputed censored '<'/'>' rows (clipped strictly inside observed bound!)
                    eq_m = data["eq_mask"][tr_idx, j]
                    lt_m = data["lt_mask"][tr_idx, j]
                    gt_m = data["gt_mask"][tr_idx, j]
                    all_m = eq_m | lt_m | gt_m
                    y_full = np.zeros(len(tr_idx), dtype=np.float32)
                    y_ev_k = y_eval[tr_idx, j].copy()
                    lo_k = data["L"][tr_idx, j].copy()
                    hi_k = data["U"][tr_idx, j].copy()
                    if j == 3:
                        for arr in (y_ev_k, lo_k, hi_k):
                            fin = np.isfinite(arr)
                            arr[fin] = np.log1p(np.clip(arr[fin], 0.0, None))
                    imp_k = vc["c2_imp"][k][:, j]
                    y_full[eq_m] = y_ev_k[eq_m]
                    y_full[lt_m] = np.minimum(imp_k[lt_m], hi_k[lt_m])
                    y_full[gt_m] = np.maximum(imp_k[gt_m], lo_k[gt_m])
                    mj = all_m & np.isfinite(y_full)
                    yj = y_full[mj]
                else:
                    mj = np.isfinite(y_eval[tr_idx, j])
                    yj = y_eval[tr_idx, j][mj]
                    if j == 3:
                        yj = np.log1p(np.clip(yj, 0.0, None))

                if fam == "kumo":
                    pv, pt = _predict_kumo_n(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, model_cache=kumo_cache, seed=42 + k, num_estimators=16)
                else:
                    pv, pt = _predict_causilo(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, seed=42 + k)

                if j == 3:
                    pv = np.expm1(np.clip(pv, -1.0, 5.0))
                    pt = np.expm1(np.clip(pt, -1.0, 5.0))
                oof[va_idx, j] = pv
                te_p[:, j] += pt / n_folds

            # Smooth 3-class hERG_Tier
            mh = np.isfinite(herg_tier[tr_idx])
            cols_c = vc["top_clf"][k]
            if fam == "kumo":
                pv, pt = _predict_kumo_n(xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c], is_clf=True, model_cache=kumo_cache, seed=142 + k, num_estimators=16)
            else:
                pv, pt = _predict_causilo(xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c], is_clf=True, seed=142 + k)
            oof_pr[va_idx] = pv
            te_pr += pt / n_folds

        m = evaluate_novel_oof(oof[nov_idx], data)
        ht_n = herg_tier[nov_idx]
        mhn = np.isfinite(ht_n)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(oof_pr[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), oof_pr[nov_idx][mhn].argmax(1)))
        dt = time.monotonic() - t0
        print(format_metrics_line(mname, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(mname, oof[nov_idx], te_p.astype(np.float32), herg_probs_novel=oof_pr[nov_idx], herg_probs_test=te_pr.astype(np.float32))
        rows.append({"model": mname, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca, "sec": round(dt, 1)})
        gc.collect()
        torch.cuda.empty_cache()

    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_causilo_kumo_v2.csv", index=False)


if __name__ == "__main__":
    main()
