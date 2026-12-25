"""Checkpoint #3 Upgrade — Pillar 2: Clean De-Memorized `cf85` Full-View Non-QT (`ckpt3_full_cf85_clean_{causilo,kumo}`).

Brings ALL never-submitted Wave-F/G breakthroughs onto Checkpoint #3's winning `98.2%` 7F-Butina -> `100%` Full-Data Refit:
  1. Strictly `cf85` external transfer (`503k Mega-OA` + `76.9k x 490 ext_adme_plus` + `3D Uni-Mol2 1.1B cf85` + `281k hERG`)
     — ZERO 1,883-train-clone memorization bias!
  2. Per-backbone external SVDs (NO heterogeneous 10,752->80 crushing!) + dedicated 1-to-1 `boltz2` & `chai1` (5/5) pocket SVDs.
  3. Capped `P_topK = 50` on hERG (stops 160 HepG2/tox proxies from starving 3D `hERG_KCNH2`!) and `P_topK = 180` on Track 1.
  4. RAW linear `RPTEC` (`[0, 99]`, recovers `causilo_mega`'s `0.8489` linear-RPTEC edge!) & RAW linear `hERG 999-Q (30, 70)`
     (ZERO QT distortion on hERG or RPTEC!), inside-fold `QT(normal)` on HLM/MDCK (`-0.020` HLM), raw `log10` on PPB.
  5. ZERO inner-OOF Joint-L1, ZERO inner-OOF TabM, ZERO `c6a`, ZERO `local_sar`, ZERO `gnina/prolif/drugclip/sand`.
  6. Evaluates on 7F pure-novel Butina (`98.2%`) AND saves a `100%` Full-Data Refit (`6,509` rows) for test!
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
from sklearn.preprocessing import QuantileTransformer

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
    load_all_wave_g_transfer_pool,
    select_fold_topk_transfer,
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


def _tfm_y(y: np.ndarray, j: int, seed: int):
    if j in (0, 1):
        yc = np.clip(y, -1.6, 1.85) if j == 1 else y.copy()
        qt = QuantileTransformer(n_quantiles=min(600, len(yc)), output_distribution="normal", random_state=seed)
        return np.clip(qt.fit_transform(yc[:, None]).ravel(), -3.8, 3.8).astype(np.float32), qt
    if j == 3:
        return np.clip(y, 0.0, 99.0).astype(np.float32), None
    if j == 4:
        return np.clip(y, -10.0, 105.0).astype(np.float32), None
    return y.astype(np.float32), None


def _inv_y(p: np.ndarray, tfm, j: int) -> np.ndarray:
    if tfm is not None:
        return tfm.inverse_transform(np.clip(p, -3.8, 3.8)[:, None]).ravel().astype(np.float32)
    if j == 3:
        return np.clip(p, 0.0, 99.0).astype(np.float32)
    return p.astype(np.float32)


def _fit_one_split(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    feats: dict[str, np.ndarray],
    P_all: np.ndarray,
    embs: dict[str, np.ndarray],
    mj_all: np.ndarray,
    b2_emb_keys: list[str],
    c1_emb_keys: list[str],
    y_eval: np.ndarray,
    kumo_cache: dict,
    seed: int,
):
    k_feats = (300, 320, 320, 220, 320)
    va_k, te_k = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((len(te_idx), 5), dtype=np.float32)
    va_c, te_c = np.zeros((len(va_idx), 5), dtype=np.float32), np.zeros((len(te_idx), 5), dtype=np.float32)
    pk_va, pk_te = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((len(te_idx), 3), 1 / 3, dtype=np.float32)
    pc_va, pc_te = np.full((len(va_idx), 3), 1 / 3, dtype=np.float32), np.full((len(te_idx), 3), 1 / 3, dtype=np.float32)

    # Clean per-backbone SVDs (NO heterogeneous crushing!)
    fp_tr, fp_va, fp_te = _svd_std_block(feats["fp_ecfp4"], tr_idx, va_idx, te_idx, nc=32, seed=seed + 1)
    ch_tr, ch_va, ch_te = _svd_std_block(feats["chemeleon"], tr_idx, va_idx, te_idx, nc=32, seed=seed + 2)
    uv_tr, uv_va, uv_te = _svd_std_block(feats["u2_vac_mean_boltz"], tr_idx, va_idx, te_idx, nc=32, seed=seed + 3)
    mj_tr, mj_va, mj_te = _svd_std_block(mj_all, tr_idx, va_idx, te_idx, nc=32, seed=seed + 4)

    eo_tr, eo_va, eo_te = _svd_std_block(embs["oa_mega_emb"], tr_idx, va_idx, te_idx, nc=24, seed=seed + 11)
    ec_tr, ec_va, ec_te = _svd_std_block(embs["ext_ch_emb"], tr_idx, va_idx, te_idx, nc=24, seed=seed + 12)
    em_tr, em_va, em_te = _svd_std_block(embs["ext_mf_emb"], tr_idx, va_idx, te_idx, nc=24, seed=seed + 13)
    eg_tr, eg_va, eg_te = _svd_std_block(embs["ext_gps_emb"], tr_idx, va_idx, te_idx, nc=24, seed=seed + 14)
    eu_tr, eu_va, eu_te = _svd_std_block(embs["ext_u2_emb"], tr_idx, va_idx, te_idx, nc=24, seed=seed + 15)
    eh_tr, eh_va, eh_te = _svd_std_block(embs["ext_herg_emb"], tr_idx, va_idx, te_idx, nc=32, seed=seed + 16)

    base_scal = np.hstack([
        feats["rdkit_2d"], feats["boltz2_scores_all"], feats["chai1_scores_all"],
        feats["adme_domain"], feats["adme_domain_v2"],
        feats["adme_domain_3d_conf"], feats["adme_domain_3d_dock"],
    ]).astype(np.float32)

    for j, tgt in enumerate(ALL_REG_TARGETS):
        b2_pks = B2_TARGET_PK[tgt]
        c1_pk = C1_TARGET_PK[tgt]
        u2_key = TARGET_U2_DOCK[tgt]

        tgt_b2 = np.hstack([feats[f"boltz2_emb_{pk}"] for pk in b2_pks if f"boltz2_emb_{pk}" in feats]).astype(np.float32)
        tb2_tr, tb2_va, tb2_te = _svd_std_block(tgt_b2, tr_idx, va_idx, te_idx, nc=48, seed=seed + 100 + j)
        tc1_tr, tc1_va, tc1_te = _svd_std_block(feats[f"chai1_emb_{c1_pk}"].astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=seed + 120 + j)
        ud_tr, ud_va, ud_te = _svd_std_block(feats[u2_key], tr_idx, va_idx, te_idx, nc=48, seed=seed + 140 + j)

        # Cap P_topK = 50 on hERG to prevent 150 proxy columns from starving 3D hERG_KCNH2!
        k_ext = 50 if j == 4 else 180
        top_ext = select_fold_topk_transfer(P_all, y_eval[tr_idx, j], tr_idx, k_top=k_ext)

        xtr = np.hstack([base_scal[tr_idx], fp_tr, ch_tr, uv_tr, mj_tr, tb2_tr, tc1_tr, ud_tr, P_all[tr_idx][:, top_ext], eo_tr, ec_tr, em_tr, eg_tr, eu_tr, eh_tr]).astype(np.float32)
        xva = np.hstack([base_scal[va_idx], fp_va, ch_va, uv_va, mj_va, tb2_va, tc1_va, ud_va, P_all[va_idx][:, top_ext], eo_va, ec_va, em_va, eg_va, eu_va, eh_va]).astype(np.float32)
        xte = np.hstack([base_scal[te_idx], fp_te, ch_te, uv_te, mj_te, tb2_te, tc1_te, ud_te, P_all[te_idx][:, top_ext], eo_te, ec_te, em_te, eg_te, eu_te, eh_te]).astype(np.float32)
        xtr = np.where(np.isfinite(xtr), xtr, np.nan).astype(np.float32)
        xva = np.where(np.isfinite(xva), xva, np.nan).astype(np.float32)
        xte = np.where(np.isfinite(xte), xte, np.nan).astype(np.float32)

        mj = np.isfinite(y_eval[tr_idx, j])
        yt, tfm = _tfm_y(y_eval[tr_idx, j][mj], j=j, seed=seed + j)

        m_sel = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=260, learning_rate=0.045, num_leaves=27,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=seed + j, verbose=-1,
        )
        m_sel.fit(xtr[mj], yt)
        cols = np.sort(np.argsort(-m_sel.booster_.feature_importance(importance_type="gain"))[: min(k_feats[j], xtr.shape[1])])

        if j == 4:
            kv, kt, pk_va, pk_te = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yt, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=seed, num_estimators=16)
            cv, ct, pc_va, pc_te = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yt, xva[:, cols], xte[:, cols], seed=seed, lo_cut=30.0, hi_cut=70.0)
        else:
            kv, kt = _predict_kumo_n(xtr[mj][:, cols], yt, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=seed, num_estimators=16)
            cv, ct = _predict_causilo(xtr[mj][:, cols], yt, xva[:, cols], xte[:, cols], is_clf=False, seed=seed)

        va_k[:, j], te_k[:, j] = _inv_y(kv, tfm, j), _inv_y(kt, tfm, j)
        va_c[:, j], te_c[:, j] = _inv_y(cv, tfm, j), _inv_y(ct, tfm, j)

    return va_k, te_k, pk_va, pk_te, va_c, te_c, pc_va, pc_te


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)
    P_all, embs = load_all_wave_g_transfer_pool()
    mj_all = np.hstack([feats[f"moljepa_{m}"] for m in ("ecfp", "cls", "bioxmol", "pcba_targets", "graph", "uma", "moe", "tdc_targets")]).astype(np.float32)
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    print(f"Clean Full-View cf85 Non-QT: P_all={P_all.shape}, {len(b2_emb_keys)} Boltz-2 + {len(c1_emb_keys)} Chai-1", flush=True)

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
            tr_idx, va_idx, te_idx, feats, P_all, embs, mj_all, b2_emb_keys, c1_emb_keys, y_eval, kumo_cache, seed=242 + k
        )
        oof_k[va_idx], te_k = vk, te_k + tk_p / n_folds
        pr_k_o[va_idx], pr_k_t = pkv, pr_k_t + pkt / n_folds
        oof_c[va_idx], te_c = vc, te_c + tc_p / n_folds
        pr_c_o[va_idx], pr_c_t = pcv, pr_c_t + pct / n_folds
        print(f"  [Clean Full cf85] fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    # 100% Full-Data Refit (all 6,509 train molecules!)
    tk = time.monotonic()
    all_tr = np.arange(n_tr, dtype=np.int64)
    _, te_k_full, _, pr_k_full, _, te_c_full, _, pr_c_full = _fit_one_split(
        all_tr, np.array([0], dtype=np.int64), te_idx, feats, P_all, embs, mj_all, b2_emb_keys, c1_emb_keys, y_eval, kumo_cache, seed=888
    )
    print(f"  [Clean Full cf85] 100% full-data refit done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    print(f"\n=== Clean Full-View cf85 Non-QT Results ({dt:.1f}s) ===", flush=True)
    for nm, oo, te_cv, te_fl, po, pt_cv, pt_fl in (
        ("ckpt3_full_cf85_clean_kumo", oof_k, te_k, te_k_full, pr_k_o, pr_k_t, pr_k_full),
        ("ckpt3_full_cf85_clean_causilo", oof_c, te_c, te_c_full, pr_c_o, pr_c_t, pr_c_full),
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
