"""Fast 3-minute Clean Minimal hERG Fix & 2-View Gate (`>= +0.010` MCC bar).

Fixes the omitted `ext_herg_emb` (281k hERG molecules) + `ext_gps_emb` + `oa_fp_emb` in `ablate_debloat_clean.py`,
runs ONLY target j=4 (hERG) for clean `S3_FullEmb` and `S2_PureCoFold` (ZERO ad-hoc bloat!),
and tests whether `50/50 (S3 + S2)` beats single `S3` by `>= +0.010` MCC.
"""

from __future__ import annotations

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

from eval_leaderboard import bayes_expected_mcc_decode
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import _svd_std_block
from train_new_tfms import _predict_causilo_reg_with_qtier
from train_wave_g_hlm_tobit import load_all_wave_g_transfer_pool, select_fold_topk_transfer
from wave_f_utils import (
    PREDS_WAVE_F_DIR,
    evaluate_upgma7f_quad,
    load_upgma7f_data,
    save_wave_f_preds,
    wave_f_invert_y,
    wave_f_transform_y,
)

warnings.filterwarnings("ignore")


def _select_top_k(xtr, y_t, k_max: int, seed: int) -> np.ndarray:
    if xtr.shape[1] <= k_max:
        return np.arange(xtr.shape[1], dtype=np.int64)
    m = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=220, learning_rate=0.05, num_leaves=23,
        min_child_samples=30, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1,
    )
    m.fit(xtr, y_t)
    imp = m.booster_.feature_importance(importance_type="gain")
    return np.sort(np.argsort(-imp)[:k_max])


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    P_all, embs = load_all_wave_g_transfer_pool()

    b2_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("boltz2_emb_")]).astype(np.float32)
    c1_all_emb = np.hstack([feats[k] for k in sorted(feats) if k.startswith("chai1_emb_")]).astype(np.float32)
    mj_all = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets", "graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    ext_emb_all = np.hstack([
        embs["oa_mega_emb"], embs["oa_fp_emb"], embs["ext_ch_emb"],
        embs["ext_mf_emb"], embs["ext_gps_emb"], embs["ext_u2_emb"], embs["ext_herg_emb"],
    ]).astype(np.float32)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval = data["y_eval"]

    base = np.load(PREDS_WAVE_F_DIR / "clean_minimal_s3_causilo.npz")
    oof_t1 = base["oof_all"].copy()
    test_t1 = base["test_pred"].copy()

    j = 4
    stages = ("S2_Clean_CoFold3D", "S3_Clean_FullExtEmb")
    oofs = {s: oof_t1.copy() for s in stages}
    tes = {s: test_t1.copy().astype(np.float64) for s in stages}
    for s in stages:
        oofs[s][:, j] = np.nan
        tes[s][:, j] = 0.0
    prs_o = {s: np.full((n_tr, 3), np.nan, dtype=np.float32) for s in stages}
    prs_t = {s: np.zeros((n_te, 3), dtype=np.float64) for s in stages}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        fp_tr, fp_va, fp_te = _svd_std_block(feats["fp_ecfp4"], tr_idx, va_idx, te_idx, nc=48, seed=100 + k)
        ch_tr, ch_va, ch_te = _svd_std_block(feats["chemeleon"], tr_idx, va_idx, te_idx, nc=48, seed=110 + k)
        uv_tr, uv_va, uv_te = _svd_std_block(feats["u2_vac_mean_boltz"], tr_idx, va_idx, te_idx, nc=48, seed=120 + k)
        ud_tr, ud_va, ud_te = _svd_std_block(feats["u2_dock_all15_cnn"], tr_idx, va_idx, te_idx, nc=48, seed=130 + k)
        mj_tr, mj_va, mj_te = _svd_std_block(mj_all, tr_idx, va_idx, te_idx, nc=48, seed=140 + k)
        b2_tr, b2_va, b2_te = _svd_std_block(b2_all_emb, tr_idx, va_idx, te_idx, nc=64, seed=150 + k)
        c1_tr, c1_va, c1_te = _svd_std_block(c1_all_emb, tr_idx, va_idx, te_idx, nc=64, seed=160 + k)
        ee_tr, ee_va, ee_te = _svd_std_block(ext_emb_all, tr_idx, va_idx, te_idx, nc=80, seed=170 + k)
        he_tr, he_va, he_te = _svd_std_block(embs["ext_herg_emb"], tr_idx, va_idx, te_idx, nc=32, seed=180 + k)

        r2_tr, r2_va, r2_te = feats["rdkit_2d"][tr_idx], feats["rdkit_2d"][va_idx], feats["rdkit_2d"][te_idx]
        cf_sc = np.hstack([feats["boltz2_scores_all"], feats["chai1_scores_all"]]).astype(np.float32)

        mj_mask = np.isfinite(y_eval[tr_idx, j])
        y_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj_mask], j=j, seed=200 + k + j)
        top_ext = select_fold_topk_transfer(P_all, y_eval[tr_idx, j], tr_idx, k_top=200)

        X_blocks = {
            "S2_Clean_CoFold3D": (
                np.hstack([r2_tr, fp_tr, ch_tr, uv_tr, ud_tr, mj_tr, cf_sc[tr_idx], b2_tr, c1_tr]),
                np.hstack([r2_va, fp_va, ch_va, uv_va, ud_va, mj_va, cf_sc[va_idx], b2_va, c1_va]),
                np.hstack([r2_te, fp_te, ch_te, uv_te, ud_te, mj_te, cf_sc[te_idx], b2_te, c1_te]),
            ),
            "S3_Clean_FullExtEmb": (
                np.hstack([r2_tr, fp_tr, ch_tr, uv_tr, ud_tr, mj_tr, cf_sc[tr_idx], b2_tr, c1_tr, P_all[tr_idx][:, top_ext], ee_tr, he_tr]),
                np.hstack([r2_va, fp_va, ch_va, uv_va, ud_va, mj_va, cf_sc[va_idx], b2_va, c1_va, P_all[va_idx][:, top_ext], ee_va, he_va]),
                np.hstack([r2_te, fp_te, ch_te, uv_te, ud_te, mj_te, cf_sc[te_idx], b2_te, c1_te, P_all[te_idx][:, top_ext], ee_te, he_te]),
            ),
        }

        for s in stages:
            xtr, xva, xte = X_blocks[s]
            xtr = np.where(np.isfinite(xtr), xtr, np.nan).astype(np.float32)
            xva = np.where(np.isfinite(xva), xva, np.nan).astype(np.float32)
            xte = np.where(np.isfinite(xte), xte, np.nan).astype(np.float32)
            cols = _select_top_k(xtr[mj_mask], y_t, k_max=280, seed=300 + k + j)
            pv, pt, qv, qt = _predict_causilo_reg_with_qtier(
                xtr[mj_mask][:, cols], y_t, xva[:, cols], xte[:, cols],
                seed=300 + k, lo_cut=30.0, hi_cut=70.0,
            )
            prs_o[s][va_idx] = qv
            prs_t[s] += qt / n_folds
            oofs[s][va_idx, j] = wave_f_invert_y(pv, tfm, j)
            tes[s][:, j] += wave_f_invert_y(pt, tfm, j) / n_folds

        print(f"  [Clean hERG] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    print(f"\n=== Clean hERG Results ({time.monotonic()-t0:.1f}s) ===", flush=True)
    for label, o, po, pt in [
        ("S2_Clean_CoFold3D", oofs["S2_Clean_CoFold3D"], prs_o["S2_Clean_CoFold3D"], prs_t["S2_Clean_CoFold3D"]),
        ("S3_Clean_FullExtEmb", oofs["S3_Clean_FullExtEmb"], prs_o["S3_Clean_FullExtEmb"], prs_t["S3_Clean_FullExtEmb"]),
        ("50/50 S3_FullExt + S2_CoFold", oofs["S3_Clean_FullExtEmb"], 0.5 * prs_o["S3_Clean_FullExtEmb"] + 0.5 * prs_o["S2_Clean_CoFold3D"], 0.5 * prs_t["S3_Clean_FullExtEmb"] + 0.5 * prs_t["S2_Clean_CoFold3D"]),
    ]:
        bm = bayes_expected_mcc_decode(po)
        q = evaluate_upgma7f_quad(o, data, probs_all=po, tier_pred=bm)
        tc = np.bincount(bayes_expected_mcc_decode(pt), minlength=3)
        print(
            f"  {label:30s} | MCC All={q['All6509']['hERG_MCC']:.4f} TW={q['TestIW']['hERG_MCC']:.4f} Hi={q['HiIW']['hERG_MCC']:.4f} Nov={q['Nov824']['hERG_MCC']:.4f} "
            f"| LL TW={q['TestIW']['hERG_LL']:.4f} Hi={q['HiIW']['hERG_LL']:.4f} Nov={q['Nov824']['hERG_LL']:.4f} | tiers={tc.tolist()}",
            flush=True,
        )

    save_wave_f_preds(
        "clean_minimal_s2_herg_causilo",
        oofs["S2_Clean_CoFold3D"], tes["S2_Clean_CoFold3D"].astype(np.float32),
        herg_probs_all=prs_o["S2_Clean_CoFold3D"], herg_probs_test=prs_t["S2_Clean_CoFold3D"].astype(np.float32),
    )
    save_wave_f_preds(
        "clean_minimal_s3_fullherg_causilo",
        oofs["S3_Clean_FullExtEmb"], tes["S3_Clean_FullExtEmb"].astype(np.float32),
        herg_probs_all=prs_o["S3_Clean_FullExtEmb"], herg_probs_test=prs_t["S3_Clean_FullExtEmb"].astype(np.float32),
    )


if __name__ == "__main__":
    main()
