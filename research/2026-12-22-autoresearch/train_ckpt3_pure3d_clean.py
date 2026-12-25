"""Checkpoint #3 Upgrade — Pillar 1: Clean Unstarved Pure-3D CoFold (`ckpt3_pure3d_clean_{causilo,kumo}`).

Fixes `ckpt3_cofold5pk`:
  - DROPS proven-noisy rigid-docking leftovers (`gnina_scores`, `prolif_summary`, `prolif_res_csr`, `c6a`)
  - ADDS `adme_domain_v2` (pH 7.4 CAD) + `adme_domain_3d_conf` (3D Cavalli/SASA, r=-0.416 on hERG!) + `adme_domain_3d_dock`
  - Dedicated 1-to-1 matched `boltz2_emb` + `chai1_emb` (all 5/5 Chai-1) + `u2_dock` + `AEV-PLIG hERG_KCNH2`
  - RAW linear `RPTEC` & RAW linear `hERG 999-Q (30, 70)` (ZERO QT distortion, ZERO OneADMET/2D-FP!)
  - Evaluates strictly on 7-fold pure-novel Butina (`98.2%` train/fold) + saves `100%` Full-Data Refit (`6,509` rows) for test!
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
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import (
    ALL_REG_TARGETS,
    PREDS_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)
from common import (
    B2_TARGET_PK,
    TARGET_U2_DOCK,
    _predict_causilo,
    _predict_causilo_reg_with_qtier,
    _predict_kumo_n,
    _predict_kumo_reg_with_qtier,
    _svd_std_block,
)
from feature_store import load_all_feature_blocks

warnings.filterwarnings("ignore")

C1_TARGET_PK = {
    "HLM_CLint": "CYP3A4",
    "MDCK-MDR1_Papp": "Pgp_ABCB1",
    "PPB_fu": "HSA_ALB_Site1",
    "RPTEC_Cytotoxicity": "MATE1_SLC47A1",
    "hERG_Inhibition": "hERG_KCNH2",
}


def _fit_one_split(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    feats: dict[str, np.ndarray],
    b2_emb_keys: list[str],
    c1_emb_keys: list[str],
    y_eval: np.ndarray,
    kumo_cache: dict,
    seed: int,
):
    k_feats = (280, 320, 320, 220, 320)
    va_k, te_k = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((len(te_idx), 5), dtype=np.float32)
    va_c, te_c = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((len(te_idx), 5), dtype=np.float32)
    pk_va, pk_te = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((len(te_idx), 3), 1 / 3, dtype=np.float32)
    pc_va, pc_te = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((len(te_idx), 3), 1 / 3, dtype=np.float32)

    all_b2_e = np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32)
    all_c1_e = np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32)
    ab2_tr, ab2_va, ab2_te = _svd_std_block(all_b2_e, tr_idx, va_idx, te_idx, nc=64, seed=seed + 10)
    ac1_tr, ac1_va, ac1_te = _svd_std_block(all_c1_e, tr_idx, va_idx, te_idx, nc=64, seed=seed + 20)
    uv_tr, uv_va, uv_te = _svd_std_block(feats["u2_vac_mean_boltz"], tr_idx, va_idx, te_idx, nc=48, seed=seed + 30)

    base_scal = np.hstack([
        feats["boltz2_scores_all"], feats["chai1_scores_all"],
        feats["adme_domain"], feats["adme_domain_v2"],
        feats["adme_domain_3d_conf"], feats["adme_domain_3d_dock"],
        feats["rdkit_2d"],
    ]).astype(np.float32)

    for j, tgt in enumerate(ALL_REG_TARGETS):
        b2_pks = B2_TARGET_PK[tgt]
        c1_pk = C1_TARGET_PK[tgt]
        u2_key = TARGET_U2_DOCK[tgt]

        tgt_b2 = np.hstack([feats[f"boltz2_emb_{pk}"] for pk in b2_pks if f"boltz2_emb_{pk}" in feats]).astype(np.float32)
        tb2_tr, tb2_va, tb2_te = _svd_std_block(tgt_b2, tr_idx, va_idx, te_idx, nc=64, seed=seed + 100 + j)
        tc1_tr, tc1_va, tc1_te = _svd_std_block(feats[f"chai1_emb_{c1_pk}"].astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=seed + 120 + j)
        ud_tr, ud_va, ud_te = _svd_std_block(feats[u2_key], tr_idx, va_idx, te_idx, nc=64, seed=seed + 140 + j)

        extra_tr, extra_va, extra_te = [], [], []
        if j == 4 and "aev_plig_emb_hERG_KCNH2" in feats:
            ah_tr, ah_va, ah_te = _svd_std_block(feats["aev_plig_emb_hERG_KCNH2"], tr_idx, va_idx, te_idx, nc=32, seed=seed + 160)
            extra_tr = [ah_tr, feats["aev_plig_scores_hERG_KCNH2"][tr_idx]]
            extra_va = [ah_va, feats["aev_plig_scores_hERG_KCNH2"][va_idx]]
            extra_te = [ah_te, feats["aev_plig_scores_hERG_KCNH2"][te_idx]]

        xtr = np.hstack([base_scal[tr_idx], tb2_tr, tc1_tr, ab2_tr, ac1_tr, ud_tr, uv_tr, *extra_tr]).astype(np.float32)
        xva = np.hstack([base_scal[va_idx], tb2_va, tc1_va, ab2_va, ac1_va, ud_va, uv_va, *extra_va]).astype(np.float32)
        xte = np.hstack([base_scal[te_idx], tb2_te, tc1_te, ab2_te, ac1_te, ud_te, uv_te, *extra_te]).astype(np.float32)
        xtr = np.where(np.isfinite(xtr), xtr, np.nan).astype(np.float32)
        xva = np.where(np.isfinite(xva), xva, np.nan).astype(np.float32)
        xte = np.where(np.isfinite(xte), xte, np.nan).astype(np.float32)

        mj = np.isfinite(y_eval[tr_idx, j])
        yj = y_eval[tr_idx, j][mj]
        if j == 1:
            yj = np.clip(yj, -1.6, 1.85)
        elif j == 3:
            yj = np.clip(yj, 0.0, 99.0)
        elif j == 4:
            yj = np.clip(yj, -10.0, 105.0)

        m_sel = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=27,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=seed + j, verbose=-1,
        )
        m_sel.fit(xtr[mj], yj)
        cols = np.sort(np.argsort(-m_sel.booster_.feature_importance(importance_type="gain"))[: min(k_feats[j], xtr.shape[1])])

        if j == 4:
            kv, kt, pk_va, pk_te = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=seed, num_estimators=16)
            cv, ct, pc_va, pc_te = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], seed=seed, lo_cut=30.0, hi_cut=70.0)
        else:
            kv, kt = _predict_kumo_n(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=seed, num_estimators=16)
            cv, ct = _predict_causilo(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, seed=seed)

        if j == 3:
            kv, kt = np.clip(kv, 0.0, 99.0), np.clip(kt, 0.0, 99.0)
            cv, ct = np.clip(cv, 0.0, 99.0), np.clip(ct, 0.0, 99.0)
        va_k[:, j], te_k[:, j] = kv, kt
        va_c[:, j], te_c[:, j] = cv, ct

    return va_k, te_k, pk_va, pk_te, va_c, te_c, pc_va, pc_te


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    print(f"Clean Pure-3D CoFold v2: {len(b2_emb_keys)} Boltz-2 + {len(c1_emb_keys)} Chai-1 (ZERO gnina/prolif/c6a/OneADMET!)", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    oof_k, te_k = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_k_o, pr_k_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    oof_c, te_c = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_c_o, pr_c_t = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)
    kumo_cache: dict = {}

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        vk, tk_p, pkv, pkt, vc, tc_p, pcv, pct = _fit_one_split(
            tr_idx, va_idx, te_idx, feats, b2_emb_keys, c1_emb_keys, y_eval, kumo_cache, seed=42 + k
        )
        oof_k[va_idx], te_k = vk, te_k + tk_p / n_folds
        pr_k_o[va_idx], pr_k_t = pkv, pr_k_t + pkt / n_folds
        oof_c[va_idx], te_c = vc, te_c + tc_p / n_folds
        pr_c_o[va_idx], pr_c_t = pcv, pr_c_t + pct / n_folds
        print(f"  [Clean Pure3D v2] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    # 100% Full-Data Refit (all 6,509 train molecules!)
    tk = time.monotonic()
    all_tr = np.arange(n_tr, dtype=np.int64)
    _, te_k_full, _, pr_k_full, _, te_c_full, _, pr_c_full = _fit_one_split(
        all_tr, np.array([0], dtype=np.int64), te_idx, feats, b2_emb_keys, c1_emb_keys, y_eval, kumo_cache, seed=777
    )
    print(f"  [Clean Pure3D v2] 100% full-data refit done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    print(f"\n=== Clean Pure-3D CoFold v2 Results ({dt:.1f}s) ===", flush=True)
    for nm, oo, te_cv, te_fl, po, pt_cv, pt_fl in (
        ("ckpt3_pure3d_clean_kumo", oof_k, te_k, te_k_full, pr_k_o, pr_k_t, pr_k_full),
        ("ckpt3_pure3d_clean_causilo", oof_c, te_c, te_c_full, pr_c_o, pr_c_t, pr_c_full),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        pn = np.clip(po[nov_idx][mhn], 1e-6, 1.0)
        pn /= pn.sum(axis=1, keepdims=True)
        ll = float(log_loss(ht_n[mhn].astype(int), pn, labels=[0, 1, 2]))
        bm = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(pn)))
        tc = np.bincount(bayes_expected_mcc_decode(pt_fl), minlength=3).tolist()
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q LL={ll:.4f} BayesMCC={bm:.4f} | full_tiers={tc}", flush=True)
        np.savez_compressed(
            PREDS_DIR / f"{nm}.npz",
            oof_novel=oo[nov_idx].astype(np.float32),
            test_pred=te_cv.astype(np.float32),
            test_pred_full=te_fl.astype(np.float32),
            herg_probs_novel=po[nov_idx].astype(np.float32),
            herg_probs_test=pt_cv.astype(np.float32),
            herg_probs_test_full=pt_fl.astype(np.float32),
        )


if __name__ == "__main__":
    main()
