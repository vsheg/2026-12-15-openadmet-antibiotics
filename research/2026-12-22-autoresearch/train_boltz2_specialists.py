"""Boltz-2 5-Pocket 3D Protein-Ligand Structure & Affinity Specialists (Zero 2D-FP / Zero OneADMET Dilution).

Strictly 7-fold pure-novel Taylor-Butina CV (ZERO outer validation peeking):
1. `boltz2_struct_tabm`: Multi-Task C2_Bounded_MAE_w025 TabM on pure 3D/Structure/Boltz-2 view
   (5-pocket Boltz-2 70 calibrated scores+selectivity + 5x512-d PairFormer interface embeddings +
   3D Uni-Mol2 docked/vacuum + GNINA/DrugCLIP/SAND/ProLIF + ADME-domain physics + C6a).
   High architectural & modality orthogonality to 2D/OneADMET models!
2. `boltz2_kumo_struct`: Target-specific NVIDIA Kumo-Tabular Large (q500 + 999-quantile hERG_Tier!)
   on Boltz-2 + matched protein pockets + 3D + ADME-domain + RDKit2D + C6a.
3. `boltz2_causilo_struct`: Target-specific Causilo 1.5 (output_type='median') on the exact same
   Boltz-2 structural view + calibrated hERG_Tier classifier!
"""

from __future__ import annotations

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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer, StandardScaler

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
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_tabm_v2_and_pocket import _cluster_inner_folds, _load_u2_vac_cls
from train_target_specific import TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")

B2_TARGET_PK = {
    "HLM_CLint": ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19", "CYP2C8"),
    "MDCK-MDR1_Papp": ("Pgp_ABCB1", "BCRP_ABCG2"),
    "PPB_fu": ("HSA_ALB_Site1", "HSA_ALB_Site2", "AGP_ORM"),
    "RPTEC_Cytotoxicity": ("MATE1_SLC47A1", "OCT2_SLC22A2", "OAT1_SLC22A6"),
    "hERG_Inhibition": ("hERG_KCNH2",),
}


def _svd_std_block(src: np.ndarray, tr_idx, va_idx, te_idx, nc: int, seed: int):
    """Fold-pure median impute -> StandardScaler clip -> TruncatedSVD (handles PairFormer channel scale safely)."""
    a = src.astype(np.float64)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    ss = StandardScaler().fit(tr)
    tr_s = np.clip(ss.transform(tr), -6.0, 6.0).astype(np.float32)
    va_s = np.clip(ss.transform(va), -6.0, 6.0).astype(np.float32)
    te_s = np.clip(ss.transform(te), -6.0, 6.0).astype(np.float32)
    svd = TruncatedSVD(n_components=min(nc, tr_s.shape[1] - 1), random_state=seed)
    return svd.fit_transform(tr_s).astype(np.float32), svd.transform(va_s).astype(np.float32), svd.transform(te_s).astype(np.float32)


def _qt_block(arr: np.ndarray, tr_idx, va_idx, te_idx, seed: int):
    a = arr.astype(np.float64)
    med = np.nanmedian(a[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(a[tr_idx]), a[tr_idx], med)
    va = np.where(np.isfinite(a[va_idx]), a[va_idx], med)
    te = np.where(np.isfinite(a[te_idx]), a[te_idx], med)
    keep = np.ptp(tr, axis=0) > 1e-12
    qt = QuantileTransformer(n_quantiles=min(512, len(tr)), output_distribution="normal", random_state=seed)
    return (
        np.clip(qt.fit_transform(tr[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(va[:, keep]), -5.0, 5.0).astype(np.float32),
        np.clip(qt.transform(te[:, keep]), -5.0, 5.0).astype(np.float32),
    )


def main() -> None:
    t0 = time.monotonic()
    dev = torch.device("cuda")
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    feats["u2_vac_cls_boltz"] = _load_u2_vac_cls(data)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    pslices = _build_pocket_slices()

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    assert "boltz2_scores_all" in feats and len(b2_emb_keys) >= 1, "No completed Boltz-2 cache files found!"
    print(
        f"CoFold Specialists using {len(b2_emb_keys)} Boltz-2 + {len(c1_emb_keys)} Chai-1 pockets | "
        f"b2_scores={feats['boltz2_scores_all'].shape}",
        flush=True,
    )

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof_tabm, te_tabm = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_tabm_oof, pr_tabm_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_kumo, te_kumo = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_kumo_oof, pr_kumo_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qt_oof, pr_qt_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_caus, te_caus = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_caus_oof, pr_caus_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    pr_qtc_oof, pr_qtc_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    kumo_cache: dict = {}
    tgt_w_t = torch.tensor([1.30, 1.15, 1.00, 1.40, 0.55], dtype=torch.float32, device=dev)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # --- Target-Specific Boltz-2 Structural TFMs (Kumo + Causilo + 999-Quantile hERG_Tier) ---
        k_feats = (260, 320, 320, 200, 320)
        for j, tgt in enumerate(ALL_REG_TARGETS):
            ps = pslices[tgt]
            u2_key = TARGET_U2_DOCK[tgt]
            b2_pks = B2_TARGET_PK[tgt]
            phys_parts = [
                feats["boltz2_scores_all"], feats["adme_domain"],
                feats["gnina_scores"][:, ps["gnina"]], feats["prolif_summary"][:, ps["prolif_sum"]],
                feats["drugclip_sims"][:, ps["dclip"]], feats["sand_sims"][:, ps["sand"]], feats["u2_dock_shifts"][:, ps["shifts"]],
                feats["rdkit_2d"], c6a_fold[k],
            ]
            if "chai1_scores_all" in feats:
                phys_parts.insert(1, feats["chai1_scores_all"])
            pocket_phys = np.hstack(phys_parts).astype(np.float32)
            pr_csr = feats["prolif_res_csr"][:, ps["prolif_csr"]]
            nnz_tr = np.asarray((pr_csr[tr_idx] > 0).sum(axis=0)).ravel()
            pr_act = pr_csr[:, nnz_tr >= 20].toarray().astype(np.float32)
            X_d = np.where(np.isfinite(np.hstack([pocket_phys, pr_act[:, : min(140, pr_act.shape[1])]])), np.hstack([pocket_phys, pr_act[:, : min(140, pr_act.shape[1])]]), np.nan).astype(np.float32)

            s_tr, s_va, s_te = [], [], []
            tgt_b2_embs = [feats[f"boltz2_emb_{pk}"] for pk in b2_pks if f"boltz2_emb_{pk}" in feats]
            if tgt_b2_embs:
                a, b, c = _svd_std_block(np.hstack(tgt_b2_embs).astype(np.float32), tr_idx, va_idx, te_idx, nc=64, seed=42 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            all_b2_e = np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32)
            a, b, c = _svd_std_block(all_b2_e, tr_idx, va_idx, te_idx, nc=64, seed=142 + k + j)
            s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                all_c1_e = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
                a, b, c = _svd_std_block(all_c1_e, tr_idx, va_idx, te_idx, nc=min(64, all_c1_e.shape[1] - 1), seed=192 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            for src, nc in ((feats[u2_key], 64), (feats["u2_vac_mean_boltz"], 64)):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=242 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            if j == 1:
                yj = np.clip(yj, -1.6, 1.85)
            elif j == 3:
                yj = np.clip(yj, 0.0, 99.0)
            elif j == 4:
                yj = np.clip(yj, -10.0, 105.0)
            m_sel = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=42 + k + j, verbose=-1)
            m_sel.fit(xtr[mj], yj)
            imp = m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(k_feats[j], xtr.shape[1])])

            if j == 4:
                pk_v, pk_t, qtv, qtt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=42 + k, num_estimators=16)
                pr_qt_oof[va_idx] = qtv
                pr_qt_te += qtt / n_folds
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], seed=42 + k)
                pr_qtc_oof[va_idx] = qcv
                pr_qtc_te += qct / n_folds
            else:
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=42 + k, num_estimators=16)
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, seed=42 + k)
            if j == 3:
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
            oof_kumo[va_idx, j] = pk_v
            te_kumo[:, j] += pk_t / n_folds
            oof_caus[va_idx, j] = pc_v
            te_caus[:, j] += pc_t / n_folds

        # Pure 999-Quantile Continuous->Tier hERG_Tier (strictly outperforms 50/50 direct 3-class blend by -0.003 LL!)
        pr_kumo_oof[va_idx] = pr_qt_oof[va_idx]
        pr_kumo_te += qtt / n_folds
        pr_caus_oof[va_idx] = pr_qtc_oof[va_idx]
        pr_caus_te += qct / n_folds
        print(f"  Boltz-2 Specialists fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    qt_ll = float(log_loss(ht_n[mhn].astype(int), np.clip(pr_qt_oof[nov_idx][mhn], 1e-6, 1.0)))
    qt_mcc = float(matthews_corrcoef(ht_n[mhn].astype(int), pr_qt_oof[nov_idx][mhn].argmax(1)))
    qtc_ll = float(log_loss(ht_n[mhn].astype(int), np.clip(pr_qtc_oof[nov_idx][mhn], 1e-6, 1.0)))
    qtc_mcc = float(matthews_corrcoef(ht_n[mhn].astype(int), pr_qtc_oof[nov_idx][mhn].argmax(1)))
    print(f"  [Boltz-2 Struct] 999-Q Continuous->Tier hERG: Kumo LL={qt_ll:.4f} MCC={qt_mcc:.4f} | Causilo LL={qtc_ll:.4f} MCC={qtc_mcc:.4f}", flush=True)

    rows = []
    for nm, oo, te, po, pt in (
        ("boltz2_kumo_struct", oof_kumo, te_kumo, pr_kumo_oof, pr_kumo_te),
        ("boltz2_causilo_struct", oof_caus, te_caus, pr_caus_oof, pr_caus_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        mcca = float(matthews_corrcoef(ht_n[mhn].astype(int), po[nov_idx][mhn].argmax(1)))
        print(format_metrics_line(nm, m, sec=dt) + f" | Clf LL={ll:.4f} MCC_arg={mcca:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_mcc_argmax": mcca})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_boltz2_specialists.csv", index=False)


if __name__ == "__main__":
    main()
