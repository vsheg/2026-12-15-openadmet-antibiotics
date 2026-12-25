"""Wave-F Pillar 2: Unified 7-Fold Pure-3D Co-Folding Specialists (`wave_f_cofold3d_causilo`, `wave_f_cofold3d_kumo`).

ZERO external transfer, ZERO `c6a`, ZERO proven-negative `gnina_scores`/`prolif_summary` scalars!
Uses ALL 15/15 Boltz-2 + ALL 5/5 Chai-1 (`CYP3A4`, `hERG_KCNH2`, `MATE1_SLC47A1`, `Pgp_ABCB1`, `HSA_ALB_Site1`) +
84 3D conformer/docked physics + Uni-Mol2 docked/vacuum + ProLIF residue contacts + DrugCLIP/SAND + `adme_domain_v2`!
Track-2 ROOT-CAUSE FIX: RAW LINEAR `hERG_Inhibition` 999-Q (`lo=30, hi=70`) + direct 3-class `hERG_Tier` (ZERO QT!).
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
import pandas as pd

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, EXP_DIR
from feature_store import load_all_feature_blocks
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_U2_DOCK, _build_pocket_slices
from wave_f_utils import (
    evaluate_upgma7f_quad,
    format_quad_line,
    load_upgma7f_data,
    save_wave_f_preds,
    wave_f_invert_y,
    wave_f_transform_y,
)

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    pslices = _build_pocket_slices()

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    aev_emb_keys = sorted(k for k in feats if k.startswith("aev_plig_emb_"))
    print(f"[Wave-F Pillar 2 Pure-3D] {len(b2_emb_keys)} Boltz-2 + {len(c1_emb_keys)} Chai-1 + {len(aev_emb_keys)} AEV-PLIG pockets (ZERO ext, ZERO c6a, RAW hERG)", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_c_oof, clf_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    clf_k_oof, clf_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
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
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]],
                feats["u2_dock_shifts"][:, ps["shifts"]], feats["rdkit_2d"],
            ]
            if "chai1_scores_all" in feats:
                phys_parts.insert(1, feats["chai1_scores_all"])
            if "aev_plig_scores_all" in feats:
                phys_parts.insert(2, feats["aev_plig_scores_all"])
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
                a, b, c = _svd_std_block(all_c1, tr_idx, va_idx, te_idx, nc=min(80, all_c1.shape[1] - 1), seed=592 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if aev_emb_keys:
                all_aev = np.hstack([feats[ek] for ek in aev_emb_keys]).astype(np.float32)
                a, b, c = _svd_std_block(all_aev, tr_idx, va_idx, te_idx, nc=40, seed=612 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            for si, (src, nc) in enumerate(((feats[u2_key], 64), (feats["u2_vac_mean_boltz"], 64))):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=642 + 17 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_fit_t, tfm = wave_f_transform_y(y_eval[tr_idx, j][mj], j=j, seed=742 + k + j)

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
                pc_vt, pc_tt, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], seed=742 + k, lo_cut=30.0, hi_cut=70.0)
                pk_vt, pk_tt, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=742 + k, num_estimators=16, lo_cut=30.0, hi_cut=70.0)
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds

                mt_h = np.isfinite(herg_tier[tr_idx])
                yh_cls = herg_tier[tr_idx][mt_h].astype(int)
                ccv, cct = _predict_causilo(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, seed=742 + k)
                ckv, ckt = _predict_kumo_n(xtr[mt_h][:, cols], yh_cls, xva[:, cols], xte[:, cols], is_clf=True, model_cache=kumo_cache, seed=742 + k, num_estimators=16)
                clf_c_oof[va_idx] = ccv
                clf_c_te += cct / n_folds
                clf_k_oof[va_idx] = ckv
                clf_k_te += ckt / n_folds
            else:
                pc_vt, pc_tt = _predict_causilo(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, seed=742 + k)
                pk_vt, pk_tt = _predict_kumo_n(xtr[mj][:, cols], y_fit_t, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=742 + k, num_estimators=16)

            oof_c[va_idx, j] = wave_f_invert_y(pc_vt, tfm, j)
            te_c[:, j] += wave_f_invert_y(pc_tt, tfm, j) / n_folds
            oof_k[va_idx, j] = wave_f_invert_y(pk_vt, tfm, j)
            te_k[:, j] += wave_f_invert_y(pk_tt, tfm, j) / n_folds

        print(f"  [Wave-F Pillar 2 Pure-3D] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    rows = []
    for nm, oo, te, po, pt, co, ct in (
        ("wave_f_cofold3d_causilo", oof_c, te_c, pr_c_oof, pr_c_te, clf_c_oof, clf_c_te),
        ("wave_f_cofold3d_kumo", oof_k, te_k, pr_k_oof, pr_k_te, clf_k_oof, clf_k_te),
    ):
        q = evaluate_upgma7f_quad(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po))
        print(format_quad_line(nm + " [999Q]", q, sec=dt), flush=True)
        qc = evaluate_upgma7f_quad(oo, data, probs_all=co, tier_pred=bayes_expected_mcc_decode(co))
        print(format_quad_line(nm + " [CLF ]", qc), flush=True)
        save_wave_f_preds(nm, oo, te.astype(np.float32), herg_probs_all=po, herg_probs_test=pt.astype(np.float32), herg_probs_clf_all=co, herg_probs_clf_test=ct.astype(np.float32))
        rows.append({"model": nm, **q["TestIW"], "HiIW_MA_RAE": q["HiIW"]["MA_RAE"], "HiIW_MCC": q["HiIW"]["hERG_MCC"], "HiIW_LL": q["HiIW"]["hERG_LL"], "All6509_MA_RAE": q["All6509"]["MA_RAE"], "Nov824_MA_RAE": q["Nov824"]["MA_RAE"], "Nov824_MCC": q["Nov824"]["hERG_MCC"]})
    pd.DataFrame(rows).to_csv(EXP_DIR / "metrics_wave_f_pillar2.csv", index=False)


if __name__ == "__main__":
    main()
