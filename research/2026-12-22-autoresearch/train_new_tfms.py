"""2026 SOTA Tabular Foundation Models: Causilo 1.5, NVIDIA Kumo-Tabular Large, and Google TabFM 1.0 (ZERO leakage).

All runs strictly offline using cached weights under models/external/{hf_cache,xdg_cache}:
- Strictly inside-fold TruncatedSVD + inside-fold LightGBM-gain Top-K feature selection (ZERO outer val peeking).
- Trains BOTH:
    1. Mega-OneADMET + Full Feature Store view (top-250 features per target)
    2. Target-Specific Pocket-Focused view (undiluted pocket ProLIF + GNINA/DrugCLIP/SAND + pocket u2_dock + Mega-OneADMET)
- Evaluates RPTEC in BOTH linear & log1p(RPTEC) space where applicable, and outputs smooth 3-class hERG_Tier probabilities!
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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef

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
from train_target_specific import TARGET_MOLJEPA, TARGET_POCKETS, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")


def _select_top_k(x_tr: np.ndarray, y_tr: np.ndarray, k_feat: int, is_clf: bool, seed: int) -> np.ndarray:
    if is_clf:
        m = lgb.LGBMClassifier(n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr.astype(int))
    else:
        m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=350, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1)
        m.fit(x_tr, y_tr)
    imp = m.booster_.feature_importance(importance_type="gain")
    return np.sort(np.argsort(-imp)[: min(k_feat, x_tr.shape[1])])


def _build_mega_fold(feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    parts = [
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"],
        feats["gnina_scores"], feats["drugclip_sims"], feats["sand_sims"],
        feats["prolif_summary"], feats["u2_dock_shifts"], c6a_k,
    ]
    X_d = np.hstack(parts).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)
    s_tr, s_va, s_te = [], [], []
    for bname, nc in (
        ("chemeleon", 48), ("oa_chemeleon_emb", 48), ("oa_mega_emb", 64),
        ("u2_vac_mean_boltz", 48), ("u2_dock_all15_cnn", 48), ("moljepa_top4", 48),
        ("oa_fp_mlp_emb", 32), ("oa_molformer_emb", 32), ("prolif_res_csr", 48),
    ):
        if bname not in feats:
            continue
        svd = TruncatedSVD(n_components=nc, random_state=seed)
        s_tr.append(svd.fit_transform(feats[bname][tr_idx]).astype(np.float32))
        s_va.append(svd.transform(feats[bname][va_idx]).astype(np.float32))
        s_te.append(svd.transform(feats[bname][te_idx]).astype(np.float32))
    return np.hstack([X_d[tr_idx], *s_tr]), np.hstack([X_d[va_idx], *s_va]), np.hstack([X_d[te_idx], *s_te])


def _build_pocket_fold(tgt: str, ps: dict, feats: dict, c6a_k: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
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
        pocket_phys, pr_act[:, : min(180, pr_act.shape[1])],
        feats["rdkit_2d"], feats["oa_preds_all"], feats["oa_mega_preds"], c6a_k,
    ]).astype(np.float32)
    X_d = np.where(np.isfinite(X_d), X_d, np.nan)
    s_tr, s_va, s_te = [], [], []
    for src, nc in (
        (feats["chemeleon"], 48), (feats["oa_mega_emb"], 64), (feats["u2_vac_mean_boltz"], 48),
        (feats[u2_key], 64), (mj_mat, 48), (pr_csr, 48),
    ):
        svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=seed)
        s_tr.append(svd.fit_transform(src[tr_idx]).astype(np.float32))
        s_va.append(svd.transform(src[va_idx]).astype(np.float32))
        s_te.append(svd.transform(src[te_idx]).astype(np.float32))
    return np.hstack([X_d[tr_idx], *s_tr]), np.hstack([X_d[va_idx], *s_va]), np.hstack([X_d[te_idx], *s_te])


def _impute_median(xtr: np.ndarray, xva: np.ndarray, xte: np.ndarray):
    med = np.nanmedian(xtr.astype(np.float64), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return (
        np.where(np.isfinite(xtr), xtr, med).astype(np.float32),
        np.where(np.isfinite(xva), xva, med).astype(np.float32),
        np.where(np.isfinite(xte), xte, med).astype(np.float32),
    )


def _predict_causilo(xtr, ytr, xva, xte, is_clf: bool, seed: int):
    from causilo import CausiloClassifier, CausiloRegressor

    xtr, xva, xte = _impute_median(xtr, xva, xte)
    if is_clf:
        m = CausiloClassifier(device="cuda", model_version="1.5", random_state=seed)
        m.fit(xtr, ytr.astype(np.int64))
        pv = m.predict_proba(xva).astype(np.float32)
        pt = m.predict_proba(xte).astype(np.float32)
        del m
        torch.cuda.empty_cache()
        return pv, pt
    m = CausiloRegressor(device="cuda", model_version="1.5", random_state=seed)
    m.fit(xtr, ytr.astype(np.float32))
    pv = m.predict(xva, output_type="median").astype(np.float32)
    pt = m.predict(xte, output_type="median").astype(np.float32)
    del m
    torch.cuda.empty_cache()
    return pv, pt


def _predict_causilo_reg_with_qtier(
    xtr, ytr, xva, xte, seed: int = 42, lo_cut: float = 30.0, hi_cut: float = 70.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Causilo 1.5 regression and return (median_va, median_te, 999q_tier_probs_va, 999q_tier_probs_te)."""
    from causilo import CausiloRegressor

    xtr, xva, xte = _impute_median(xtr, xva, xte)
    m = CausiloRegressor(device="cuda", model_version="1.5", random_state=seed)
    m.fit(xtr, ytr.astype(np.float32))
    q_va = np.asarray(m.predict(xva, output_type="raw"), dtype=np.float32)
    q_te = np.asarray(m.predict(xte, output_type="raw"), dtype=np.float32)
    del m
    torch.cuda.empty_cache()

    def _to_med_probs(q_mat: np.ndarray):
        med = np.median(q_mat, axis=1).astype(np.float32)
        p0 = (q_mat < lo_cut).mean(axis=1)
        p2 = (q_mat >= hi_cut).mean(axis=1)
        p1 = np.clip(1.0 - p0 - p2, 0.0, 1.0)
        pr = np.clip(np.column_stack([p0, p1, p2]).astype(np.float32), 1e-4, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        return med, pr

    mv, pv = _to_med_probs(q_va)
    mt, pt = _to_med_probs(q_te)
    return mv, mt, pv, pt


def _predict_kumo(xtr, ytr, xva, xte, is_clf: bool, model_cache: dict, seed: int):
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
        df_y = pd.DataFrame({"y": ytr.astype(int)})
        tbl_y = sdm.TableTensor.from_pandas(df_y, stypes={"y": "categorical"}, device=dev)["y"]
    else:
        df_y = pd.DataFrame({"y": ytr.astype(np.float32)})
        tbl_y = sdm.TableTensor.from_pandas(df_y, stypes={"y": "numerical"}, device=dev)["y"]

    gen = torch.Generator(device=dev).manual_seed(seed)
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                x_context=tbl_x[:n_tr],
                y_context=tbl_y,
                x_query=tbl_x[n_tr:],
                num_estimators=8,
                estimator_batch_size=1,
                generator=gen,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                x_context=tbl_x[:n_tr],
                y_context=tbl_y,
                x_query=tbl_x[n_tr:],
                num_estimators=8,
                estimator_batch_size=1,
                offload="cpu",
                generator=gen,
            )
    if is_clf:
        df_o = out.to_pandas()
        cols_c = ["0", "1", "2"] if "0" in df_o.columns else [0, 1, 2]
        arr = df_o[cols_c].to_numpy(dtype=np.float32)
        pv, pt = arr[:n_va], arr[n_va:]
    else:
        df_o = out.to_pandas()
        # KumoTabular returns 999 posterior quantiles (q001..q999): q500 is the exact Bayes-optimal L1/MAE median!
        if "q500" in df_o.columns:
            arr = df_o["q500"].to_numpy(dtype=np.float32)
        else:
            arr = np.median(df_o.to_numpy(dtype=np.float32), axis=1)
        pv, pt = arr[:n_va], arr[n_va:]
    del tbl_x, tbl_y, out
    torch.cuda.empty_cache()
    return pv, pt


def _predict_tabfm(xtr, ytr, xva, xte, is_clf: bool, model_cache: dict, seed: int):
    from tabfm import TabFMClassifier, TabFMRegressor, tabfm_v1_0_0_pytorch

    xtr, xva, xte = _impute_median(xtr, xva, xte)
    key = "clf" if is_clf else "reg"
    if key not in model_cache:
        model_cache[key] = tabfm_v1_0_0_pytorch.load(
            model_type="classification" if is_clf else "regression",
            device="cuda",
            dtype=torch.bfloat16,
        )
    base_m = model_cache[key]
    if is_clf:
        est = TabFMClassifier(model=base_m, n_estimators=16, max_num_features=300, use_amp=True, batch_size=1, random_state=seed)
        est.fit(xtr, ytr.astype(np.int64))
        pv = est.predict_proba(xva).astype(np.float32)
        pt = est.predict_proba(xte).astype(np.float32)
    else:
        est = TabFMRegressor(model=base_m, n_estimators=16, max_num_features=300, use_amp=True, batch_size=1, random_state=seed)
        est.fit(xtr, ytr.astype(np.float32))
        pv = est.predict(xva).astype(np.float32)
        pt = est.predict(xte).astype(np.float32)
    del est
    torch.cuda.empty_cache()
    return pv, pt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="causilo_mega,causilo_pocket,kumo_mega,kumo_pocket,tabfm_mega")
    ap.add_argument("--k-feat", type=int, default=250)
    args = ap.parse_args()
    wanted = [x.strip() for x in args.models.split(",") if x.strip()]

    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    d_m = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = d_m["preds"].astype(np.float32)
    feats["oa_mega_emb"] = d_m["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    feats["moljepa_top4"] = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets")]).astype(np.float32)
    oa_p = [feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_p.append(feats["oa_molformer_preds"])
    feats["oa_preds_all"] = np.hstack(oa_p).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    # Pre-build Mega fold matrices & Top-K indices if any *_mega model requested
    need_mega = any(m.endswith("_mega") for m in wanted)
    need_pocket = any(m.endswith("_pocket") for m in wanted)

    mega_tabs, mega_top_reg, mega_top_clf = [], [[None] * 5 for _ in range(n_folds)], [None] * n_folds
    if need_mega:
        print(f"Building 7 fold-pure Mega matrices + inside-fold Top-{args.k_feat} selectors ...", flush=True)
        for k in range(n_folds):
            tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
            va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
            xtr, xva, xte = _build_mega_fold(feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
            mega_tabs.append((xtr, xva, xte))
            for j in range(5):
                mj = np.isfinite(y_eval[tr_idx, j])
                mega_top_reg[k][j] = _select_top_k(xtr[mj], y_eval[tr_idx, j][mj], args.k_feat, is_clf=False, seed=42 + k + j)
            mh = np.isfinite(herg_tier[tr_idx])
            mega_top_clf[k] = _select_top_k(xtr[mh], herg_tier[tr_idx][mh], args.k_feat, is_clf=True, seed=142 + k)

    pslices = _build_pocket_slices() if need_pocket else None
    kumo_cache: dict = {}
    tabfm_cache: dict = {}

    rows = []
    for mname in wanted:
        t0 = time.monotonic()
        fam, view = mname.split("_", 1)
        oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
        te_p = np.zeros((n_te, 5), dtype=np.float64)
        oof_pr = np.full((n_tr, 3), np.nan, dtype=np.float32)
        te_pr = np.zeros((n_te, 3), dtype=np.float64)

        try:
            for k in range(n_folds):
                tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
                va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

                for j, tgt in enumerate(ALL_REG_TARGETS):
                    mj = np.isfinite(y_eval[tr_idx, j])
                    if view == "mega":
                        xtr, xva, xte = mega_tabs[k]
                        cols_j = mega_top_reg[k][j]
                    else:
                        xtr, xva, xte = _build_pocket_fold(tgt, pslices[tgt], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
                        cols_j = _select_top_k(xtr[mj], y_eval[tr_idx, j][mj], min(220, xtr.shape[1]), is_clf=False, seed=42 + k + j)

                    # Train RPTEC in log1p space for better tail calibration!
                    yj = y_eval[tr_idx, j][mj]
                    if j == 3:
                        yj = np.log1p(np.clip(yj, 0.0, None))

                    if fam == "causilo":
                        pv, pt = _predict_causilo(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, seed=42 + k)
                    elif fam == "kumo":
                        pv, pt = _predict_kumo(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, model_cache=kumo_cache, seed=42 + k)
                    elif fam == "tabfm":
                        pv, pt = _predict_tabfm(xtr[mj][:, cols_j], yj, xva[:, cols_j], xte[:, cols_j], is_clf=False, model_cache=tabfm_cache, seed=42 + k)
                    else:
                        raise ValueError(fam)

                    if j == 3:
                        pv = np.expm1(np.clip(pv, -1.0, 5.0))
                        pt = np.expm1(np.clip(pt, -1.0, 5.0))
                    oof[va_idx, j] = pv
                    te_p[:, j] += pt / n_folds

                # Smooth 3-class hERG_Tier classification
                mh = np.isfinite(herg_tier[tr_idx])
                if view == "mega":
                    xtr, xva, xte = mega_tabs[k]
                    cols_c = mega_top_clf[k]
                else:
                    xtr, xva, xte = _build_pocket_fold("hERG_Inhibition", pslices["hERG_Inhibition"], feats, c6a_fold[k], tr_idx, va_idx, te_idx, seed=42 + k)
                    cols_c = _select_top_k(xtr[mh], herg_tier[tr_idx][mh], min(220, xtr.shape[1]), is_clf=True, seed=142 + k)

                if fam == "causilo":
                    pv, pt = _predict_causilo(xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c], is_clf=True, seed=142 + k)
                elif fam == "kumo":
                    pv, pt = _predict_kumo(xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c], is_clf=True, model_cache=kumo_cache, seed=142 + k)
                elif fam == "tabfm":
                    pv, pt = _predict_tabfm(xtr[mh][:, cols_c], herg_tier[tr_idx][mh], xva[:, cols_c], xte[:, cols_c], is_clf=True, model_cache=tabfm_cache, seed=142 + k)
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
        except Exception as exc:
            import traceback
            print(f"  [ERROR {mname}] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

        kumo_cache.clear()
        tabfm_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()

    if rows:
        pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_new_tfms.csv", index=False)


if __name__ == "__main__":
    main()
