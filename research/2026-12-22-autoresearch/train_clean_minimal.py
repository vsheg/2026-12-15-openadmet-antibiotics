"""Clean Minimal Single-Model Pipeline (`Causilo 1.5`, 7-Fold Full-6,509 UPGMA) — `>= 0.01` Survivors Only!

Zero ensemble, zero Kumo twins, zero inner-OOF Joint-L1, zero inner-OOF TabM, zero c6a, zero local_sar,
zero prolif/drugclip/sand/gnina, zero 4-layer adme_domain, zero TL-1p, zero AtomAttn, zero Tobit, zero Track-2 Bridge.

Retains ONLY the components verified by controlled 7-fold UPGMA ablation (`>= 0.01` rule):
  1. Base 2D (`RDKit 2D` + `ECFP4` SVD-48)
  2. Frozen Foundation Molecular Encoders (`CheMeleon`, `Uni-Mol2`, `Mol-JEPA`) — `-0.010` TestIW / `-0.013` HiIW
  3. 3D Protein-Ligand Co-Folding (`Boltz-2` 15pk + `Chai-1` 5pk) — `+0.013` Nov824 hERG MCC / `-0.008` Nov824 MA-RAE
  4. Strictly `cf85` Leak-Free External Transfer (`P_all` inside-fold Spearman Top-200 + SVD embeddings incl. 281k hERG) — `-0.019` to `-0.022` MA-RAE & `+0.010` HiIW / `+0.024` Nov824 hERG MCC
  5. Raw linear `hERG_Inhibition` 999-quantile `(lo=30, hi=70)` + zero-parameter `Bayes Expected-MCC` (`+0.023–0.040` MCC)

Usage:
  .venv/bin/python research/2026-12-22-autoresearch/train_clean_minimal.py            # full 7-fold train + export (~14 min)
  .venv/bin/python research/2026-12-22-autoresearch/train_clean_minimal.py --export   # export verified CSVs from saved npz
"""

from __future__ import annotations

import argparse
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
from src.submission import save_and_verify_submissions

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import _svd_std_block
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_wave_g_hlm_tobit import load_all_wave_g_transfer_pool, select_fold_topk_transfer
from wave_f_utils import (
    PREDS_WAVE_F_DIR,
    evaluate_upgma7f_quad,
    format_quad_line,
    load_upgma7f_data,
    save_wave_f_preds,
    wave_f_invert_y,
    wave_f_transform_y,
)

warnings.filterwarnings("ignore")

PRED_TAG = "clean_minimal_s3_fullherg_causilo"
SUB_DIR = EXP_DIR / "submission"


def _select_top_k(xtr: np.ndarray, y_t: np.ndarray, k_max: int, seed: int) -> np.ndarray:
    if xtr.shape[1] <= k_max:
        return np.arange(xtr.shape[1], dtype=np.int64)
    m = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=220, learning_rate=0.05, num_leaves=23,
        min_child_samples=30, subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=seed, verbose=-1,
    )
    m.fit(xtr, y_t)
    imp = m.booster_.feature_importance(importance_type="gain")
    return np.sort(np.argsort(-imp)[:k_max])


def train_and_save() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    oof = np.full((n_tr, 5), np.nan, dtype=np.float32)
    te = np.zeros((n_te, 5), dtype=np.float64)
    pr_o = np.full((n_tr, 3), np.nan, dtype=np.float32)
    pr_t = np.zeros((n_te, 3), dtype=np.float64)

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

        for j in range(5):
            mj = np.isfinite(y_eval[tr_idx, j])
            y_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=200 + k + j)
            top_ext = select_fold_topk_transfer(P_all, y_eval[tr_idx, j], tr_idx, k_top=200)

            extra_tr = [he_tr] if j == 4 else []
            extra_va = [he_va] if j == 4 else []
            extra_te = [he_te] if j == 4 else []
            xtr = np.hstack([r2_tr, fp_tr, ch_tr, uv_tr, ud_tr, mj_tr, cf_sc[tr_idx], b2_tr, c1_tr, P_all[tr_idx][:, top_ext], ee_tr, *extra_tr])
            xva = np.hstack([r2_va, fp_va, ch_va, uv_va, ud_va, mj_va, cf_sc[va_idx], b2_va, c1_va, P_all[va_idx][:, top_ext], ee_va, *extra_va])
            xte = np.hstack([r2_te, fp_te, ch_te, uv_te, ud_te, mj_te, cf_sc[te_idx], b2_te, c1_te, P_all[te_idx][:, top_ext], ee_te, *extra_te])

            xtr = np.where(np.isfinite(xtr), xtr, np.nan).astype(np.float32)
            xva = np.where(np.isfinite(xva), xva, np.nan).astype(np.float32)
            xte = np.where(np.isfinite(xte), xte, np.nan).astype(np.float32)
            cols = _select_top_k(xtr[mj], y_t, k_max=280, seed=300 + k + j)

            if j == 4:
                pv, pt, qv, qt = _predict_causilo_reg_with_qtier(
                    xtr[mj][:, cols], y_t, xva[:, cols], xte[:, cols], seed=300 + k, lo_cut=30.0, hi_cut=70.0,
                )
                pr_o[va_idx] = qv
                pr_t += qt / n_folds
            else:
                pv, pt = _predict_causilo(xtr[mj][:, cols], y_t, xva[:, cols], xte[:, cols], is_clf=False, seed=300 + k)
            oof[va_idx, j] = wave_f_invert_y(pv, tfm, j)
            te[:, j] += wave_f_invert_y(pt, tfm, j) / n_folds

        print(f"  [Clean Minimal] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    save_wave_f_preds(PRED_TAG, oof, te.astype(np.float32), herg_probs_all=pr_o, herg_probs_test=pr_t.astype(np.float32))
    print(f"Saved {PRED_TAG}.npz ({time.monotonic()-t0:.1f}s)", flush=True)
    return oof, te.astype(np.float32), pr_o, pr_t.astype(np.float32)


def export_submissions() -> None:
    data = load_upgma7f_data()
    d = np.load(PREDS_WAVE_F_DIR / f"{PRED_TAG}.npz")
    oof, te, po, pt = d["oof_all"], d["test_pred"], d["herg_probs_all"], d["herg_probs_test"]

    tier_oof = bayes_expected_mcc_decode(po)
    tier_te = bayes_expected_mcc_decode(pt).astype(np.int64)
    q = evaluate_upgma7f_quad(oof, data, probs_all=po, tier_pred=tier_oof)
    print(format_quad_line("CleanMinimal_Causilo1.5", q), flush=True)
    print(
        f"  Track-2 MCC: All6509={q['All6509']['hERG_MCC']:.4f} | TestIW={q['TestIW']['hERG_MCC']:.4f} "
        f"| HiIW={q['HiIW']['hERG_MCC']:.4f} | Nov824={q['Nov824']['hERG_MCC']:.4f} "
        f"| tiers={np.bincount(tier_te, minlength=3).tolist()}",
        flush=True,
    )

    adme_te = {
        "HLM_CLint": np.power(10.0, te[:, 0]),
        "MDCK-MDR1_Papp": np.power(10.0, te[:, 1]),
        "PPB_fu": np.clip(np.power(10.0, te[:, 2]), 1e-6, 1.0),
        "RPTEC_Cytotoxicity": np.clip(te[:, 3], 0.0, 99.0),
    }
    save_and_verify_submissions(SUB_DIR, adme_te, tier_te)
    print(f"Exported & verified clean single-model submissions in {SUB_DIR}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export verified CSVs from saved clean_minimal npz.")
    args = ap.parse_args()
    if not args.export:
        train_and_save()
    export_submissions()


if __name__ == "__main__":
    main()
