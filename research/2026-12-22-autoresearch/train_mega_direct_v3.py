"""Zero-Dilution Direct Multi-Modal Mega-v3 Champions (Causilo 1.5 + NVIDIA Kumo-Tabular Large).

Addresses our key LOO ablation finding:
- On RPTEC_Cytotoxicity, forcing 13 TabM/L1 anchor columns diluted compact TFM attention (`0.8489 -> 0.8723`).
- `causilo_mega_v3` & `kumo_mega_v3` remove noisy TabM anchors and combine ALL orthogonal 2026 modalities cleanly:
  1. Mega-OneADMET CheMeleon (300 tasks) + Mega-OneADMET MoLFormer-XL (300 tasks, 4x TTA) + 84-task OneADMET
  2. ALL completed Boltz-2 protein-ligand pockets (scores + physiological CYP/Renal/PPB contrasts + PairFormer SVDs)
  3. ALL completed Chai-1 protein-ligand pockets (PAE/PDE/pLDDT/ipTM + PairFormer trunk SVDs)
  4. ADME-domain chemistry/3D-entropy + target-matched 15-pocket GNINA/ProLIF/DrugCLIP/SAND/Uni-Mol2 + Mol-JEPA + C6a
  5. Compact per-target feature budgets (`RPTEC k=190`) + 999-Quantile continuous-to-tier `hERG_Tier` for BOTH Kumo & Causilo!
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
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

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
from train_boltz2_specialists import B2_TARGET_PK, _svd_std_block
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_preds"] = dm["preds"].astype(np.float32)
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    pslices = _build_pocket_slices()

    oa_parts = [feats["oa_mega_preds"], feats["oa_chemeleon_preds"], feats["oa_fp_mlp_preds"]]
    if "oa_molformer_preds" in feats:
        oa_parts.append(feats["oa_molformer_preds"])
    p_cb = CACHE_DIR / "oneadmet_chemberta_feats.npz"
    if p_cb.exists():
        oa_parts.append(np.load(p_cb)["preds"].astype(np.float32))
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    has_mmf = p_mmf.exists()
    if has_mmf:
        d_mmf = np.load(p_mmf)
        oa_parts.append(d_mmf["preds"].astype(np.float32))
        feats["oa_mega_mf_emb"] = d_mmf["emb"].astype(np.float32)
    for ekp in ("ext_adme_ch_preds", "ext_herg_ch_preds", "ext_adme_mf_preds", "oa_mega_gps_preds", "ext_adme_gps_preds", "ext_herg_gps_preds", "ext_adme_u2_preds"):
        if ekp in feats:
            oa_parts.append(feats[ekp])
    oa_all_preds = np.hstack(oa_parts).astype(np.float32)

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    extra_scores = [feats["adme_domain"]]
    if "boltz2_scores_all" in feats:
        extra_scores.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        extra_scores.append(feats["chai1_scores_all"])
    phys_extra = np.hstack(extra_scores).astype(np.float32)
    print(
        f"Mega-Direct-v3: OA={oa_all_preds.shape[1]} | phys+cofold={phys_extra.shape[1]} | "
        f"Boltz2_pks={len(b2_emb_keys)} | Chai1_pks={len(c1_emb_keys)} | MegaMF={has_mmf}",
        flush=True,
    )

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    k_budget = (260, 340, 360, 190, 320)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_oof, pr_c_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_k_oof, pr_k_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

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

            X_d = np.hstack([phys_extra, pocket_phys, pr_act[:, : min(140, pr_act.shape[1])], feats["rdkit_2d"], oa_all_preds, c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            for src, nc, do_std in [
                (feats[u2_key], 48, False),
                (feats["u2_vac_mean_boltz"], 48, False),
                (feats["oa_mega_emb"], 56, False),
                (mj_mat, 56, False),
                (pr_csr, 40, False),
            ] + ([(feats["oa_mega_mf_emb"], 56, False)] if has_mmf else []) + [
                (feats[ek], 48, False) for ek in ("ext_adme_ch_emb", "ext_herg_ch_emb", "ext_adme_mf_emb", "oa_mega_gps_emb", "ext_adme_gps_emb", "ext_herg_gps_emb", "ext_adme_u2_emb") if ek in feats
            ]:
                if do_std:
                    a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=542 + k + j)
                else:
                    svd = TruncatedSVD(n_components=min(nc, src.shape[1] - 1), random_state=542 + k + j)
                    a = svd.fit_transform(src[tr_idx]).astype(np.float32)
                    b = svd.transform(src[va_idx]).astype(np.float32)
                    c = svd.transform(src[te_idx]).astype(np.float32)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=56, seed=642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=56, seed=742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            c1_tgt = [feats[f"chai1_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"chai1_emb_{pk}" in feats]
            if c1_tgt:
                a, b, c = _svd_std_block(np.hstack(c1_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=842 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(c1_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=942 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 1:
                yj = np.clip(yj, -1.6, 1.85)
            elif j == 3:
                # CRITICAL: Train L1-median TFMs & L1 feature selection on LINEAR RPTEC (exact competition metric scale!)
                yj = np.clip(yj, 0.0, 99.0)
            elif j == 4:
                yj = np.clip(yj, -10.0, 105.0)
            m_sel = lgb.LGBMRegressor(objective="regression_l1", n_estimators=320, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=542 + k + j, verbose=-1)
            m_sel.fit(xtr[mj], yj)
            cols = np.sort(np.argsort(-m_sel.booster_.feature_importance(importance_type="gain"))[: min(k_budget[j], xtr.shape[1])])

            if j == 4:
                pk_v, pk_t, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=542 + k, num_estimators=16)
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], seed=542 + k)
                # Pure 999-quantile continuous-to-tier posteriors (strictly beats 50/50 direct-3-class dilution by ~0.003 LL!)
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
            else:
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=542 + k, num_estimators=16)
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, seed=542 + k)

            if j == 3:
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
            oof_k[va_idx, j] = pk_v
            te_k[:, j] += pk_t / n_folds
            oof_c[va_idx, j] = pc_v
            te_c[:, j] += pc_t / n_folds
        print(f"  Mega-Direct-v3 fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("causilo_mega_v3", oof_c, te_c, pr_c_oof, pr_c_te),
        ("kumo_mega_v3", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), po[nov_idx][mhn].argmax(1)))
        print(format_metrics_line(nm, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_mega_direct_v3.csv", index=False)


if __name__ == "__main__":
    main()
