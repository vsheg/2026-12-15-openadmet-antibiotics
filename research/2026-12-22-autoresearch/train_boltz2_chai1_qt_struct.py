"""True Pure-3D Co-Folding Specialists (`wave_e_cofold3d_causilo`, `wave_e_cofold3d_kumo`) — ZERO OneADMET & ZERO Stale c6a Leak!

Fixes TWO flaws in legacy `boltz2_*_struct`:
1. Removes stale Day-1 `c6a_per_fold.npz` (which leaked OneADMET + 2D-FPs into "pure 3D" models!).
2. Applies our proven per-endpoint optimal transforms (`QT(normal)` on HLM/MDCK/hERG with exact `(z_30, z_70)` 999-Q,
   raw `log10(fu)` on PPB, `log1p(RPTEC)` on RPTEC!) across ALL 15/15 Boltz-2 + ALL completed Chai-1 pockets
   (`CYP3A4`, `hERG_KCNH2`, `MATE1_SLC47A1`, ...) + 3D docked/vacuum Uni-Mol2 + GNINA/ProLIF/DrugCLIP/SAND + `adme_domain_v2`!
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

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    ALL_REG_TARGETS,
    EXP_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    save_model_preds,
)
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_U2_DOCK, _build_pocket_slices
from train_wave_e_cpu_families import _invert_y, _transform_y
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

warnings.filterwarnings("ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upgma5f", action="store_true")
    args = ap.parse_args()
    t0 = time.monotonic()
    data = load_upgma5f_data() if args.upgma5f else load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    pslices = _build_pocket_slices()

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    print(f"Pure-3D Wave-E CoFold (ZERO OneADMET, ZERO c6a): {len(b2_emb_keys)} Boltz-2 + {len(c1_emb_keys)} Chai-1 pockets", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}
    k_feats = (260, 300, 320, 220, 320)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            b2_pks = B2_TARGET_PK[tgt]
            phys_parts = [
                feats["boltz2_scores_all"], feats["adme_domain"],
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
                feats["rdkit_2d"],
            ]
            if "chai1_scores_all" in feats:
                phys_parts.insert(1, feats["chai1_scores_all"])
            pocket_phys = np.hstack(phys_parts).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
            X_d = np.hstack([pocket_phys, pr_act[:, : min(140, pr_act.shape[1])]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            tgt_b2 = [feats[f"boltz2_emb_{pk}"] for pk in b2_pks if f"boltz2_emb_{pk}" in feats]
            if tgt_b2:
                a, b, c = _svd_std_block(np.hstack(tgt_b2).astype(np.float32), tr_idx, va_idx, te_idx, nc=64, seed=442 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=64, seed=542 + k + j)
            s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                all_c1 = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
                a, b, c = _svd_std_block(all_c1, tr_idx, va_idx, te_idx, nc=min(64, all_c1.shape[1] - 1), seed=592 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            for si, (src, nc) in enumerate(((feats[u2_key], 64), (feats["u2_vac_mean_boltz"], 64))):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=642 + 17 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit_t, tfm = _transform_y(y_eval[tr_idx, j][mj], j=j, seed=742 + k + j)

            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=742 + 37 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], y_fit_t)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(k_feats[j], xtr.shape[1])])

            if j == 4:
                qt_y = tfm[1]
                z_lo = float(qt_y.transform(np.array([[30.0]], dtype=np.float32))[0, 0])
                z_hi = float(qt_y.transform(np.array([[70.0]], dtype=np.float32))[0, 0])
                pc_vt, pc_tt, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], seed=742 + k, lo_cut=z_lo, hi_cut=z_hi)
                pk_vt, pk_tt, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=742 + k, num_estimators=16, lo_cut=z_lo, hi_cut=z_hi)
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_vt, pc_tt = _predict_causilo(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, seed=742 + k)
                pk_vt, pk_tt = _predict_kumo_n(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=742 + k, num_estimators=16)

            oof_c[va_idx, j] = _invert_y(pc_vt, tfm, j)
            te_c[:, j] += _invert_y(pc_tt, tfm, j) / n_folds
            oof_k[va_idx, j] = _invert_y(pk_vt, tfm, j)
            te_k[:, j] += _invert_y(pk_tt, tfm, j) / n_folds

        print(f"  Pure-3D Wave-E CoFold fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("wave_e_cofold3d_causilo", oof_c, te_c, pr_c_oof, pr_c_te),
        ("wave_e_cofold3d_kumo", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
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
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / f"metrics_wave_e_cofold3d{'_upgma5f' if args.upgma5f else ''}.csv", index=False)


if __name__ == "__main__":
    main()
