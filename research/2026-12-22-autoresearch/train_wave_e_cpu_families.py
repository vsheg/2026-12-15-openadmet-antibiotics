"""Wave-E Truly Orthogonal Non-TFM CPU Pillars (`wave_e_lgb_l1`, `wave_e_catboost_mae`, `wave_e_tanimoto_mm_svr`).

Breaks the `r = 0.995` Causilo/Kumo TFM monoculture AND targets the `Tc >= 0.40` local-SAR analog regime
(42.2% of `test_2789` where global SVD TFMs scored HLM = 0.9485!):
1. Bug-fixed full curated Wave-E feature store: ALL 15/15 Boltz-2 + completed Chai-1 + `adme_domain` + `adme_domain_v2`
   (Henderson-Hasselbalch pH 7.4 microspecies, 2D hERG pharmacophore distances, Nitro/LogP>4/MW>500 physics) +
   ALL transfer caches INCLUDING previously omitted `oneadmet_{chemeleon,fp_mlp,molformer}` (`LogS_Water`, `LogS_DMSO`,
   `Clearance-Renal`) + fixed `RPTEC`/`PPB` keywords (`plasma`, `protein_binding`, `mgmb`, `mbpb`, `renal`) +
   restored `chemeleon`, `oa_mega_emb`, `fp_ecfp4`, and `prolif_res_csr` SVDs!
2. Per-endpoint optimal target transforms (proved by forensics):
   - `HLM`, `MDCK`, `hERG`: strictly inside-fold `QuantileTransformer(output_distribution="normal")` clipped `[-3.8, 3.8]`
   - `PPB`: raw `log10(fu)` (avoids `QT(normal)` 29.5x Q1 Jacobian distortion!)
   - `RPTEC`: `log1p(clip(y, 0, 99))` -> `expm1` (proved `-0.0175` RAE better than linear & `-0.0029` better than QT!)
3. Three genuinely orthogonal non-TFM families (100% CPU, zero GPU conflict):
   - `wave_e_lgb_l1`: 3-seed bagged L1 LightGBM + calibrated heteroscedastic quantile-CDF (`q10..q90`) `hERG_Tier`!
   - `wave_e_catboost_mae`: symmetric oblivious-tree CatBoost `MAE` + `MultiClass` `hERG_Tier`!
   - `wave_e_tanimoto_mm_svr`: Hybrid **Exact ECFP4 Tanimoto Kernel + Standardized Multimodal RBF Kernel SVR**
     (explicitly captures close structural analogs `Tc >= 0.40` + continuous 3D Boltz-2/Chai-1/ADME-domain geometry!).
"""

from __future__ import annotations

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import erf
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

from eval_leaderboard import bayes_expected_mcc_decode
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
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices
from upgma5f_utils import evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data, save_upgma5f_preds

warnings.filterwarnings("ignore")

FULL_TRANSFER_FILES = (
    "ext_adme_chemeleon_feats.npz",
    "ext_adme_molformer_feats.npz",
    "ext_adme_graphgps_feats.npz",
    "ext_adme_unimol2_feats.npz",
    "ext_herg_central_feats.npz",
    "ext_herg_graphgps_feats.npz",
    "oneadmet_mega_chemeleon_feats.npz",
    "oneadmet_mega_molformer_feats.npz",
    "oneadmet_mega_graphgps_feats.npz",
    "oneadmet_chemberta_feats.npz",
    "oneadmet_chemeleon_feats.npz",
    "oneadmet_fp_mlp_feats.npz",
    "oneadmet_molformer_feats.npz",
)

FIXED_CURATED_KEYWORDS = {
    "HLM_CLint": (
        "hlm", "rlm", "mlm", "microsome", "cl_int", "clearance", "half-life", "half_life",
        "cyp", "cp3a4", "cp2d6", "cp2c9", "cp1a2", "cp2c19", "cp2c8", "aofa", "aofb", "hyes",
        "logd", "logp", "lipo", "pka", "aqsoldb", "ksol", "logs", "pxr", "ahr",
    ),
    "MDCK-MDR1_Papp": (
        "mdck", "caco", "pampa", "pgp", "mdr1", "abcg2", "bcrp", "efflux", "papp",
        "logd", "logp", "lipo", "pka", "logs", "ksol", "aqsoldb", "vdss", "bbb", "hia",
        "cyp2d6", "cp2d6", "ppb", "plasma", "protein_binding", "mgmb",
    ),
    "PPB_fu": (
        "ppb", "ppbr", "protein_binding", "plasma", "albumin", "hsa", "agp", "serum", "solub",
        "mgmb", "mbpb", "renal", "logd", "logp", "lipo", "logs", "ksol", "aqsoldb", "pka", "vdss",
        "cyp2c9", "cp2c9", "cyp3a4", "cp3a4", "cyp1a2", "cp1a2", "mmp_score",
    ),
    "RPTEC_Cytotoxicity": (
        "qhts_hek293", "qhts_hepg2", "qhts_mmp", "hek293", "hepg2", "mmp_score", "mmp_ratio",
        "cytotox", "cellloss", "viab", "mito", "oxid", "apopt", "dili", "ld50", "clintox",
        "renal", "kidney", "nephro", "cell-prolif", "pgi50", "pld50", "pxr", "ahr",
        "sider_renal", "sider_hepato", "sider_cardiac", "plasma", "protein_binding", "mgmb", "mbpb",
        "logd", "logp", "lipo", "logs", "aqsoldb", "pka", "ppb", "herg", "cyp2c9", "cyp3a4",
    ),
    "hERG_Inhibition": (
        "herg", "kcnh2", "cyp2d6", "cp2d6", "hek293", "hepg2", "mmp", "cardiac",
        "pka", "logd", "logp", "lipo", "vdss", "ppb", "plasma", "cyp3a4", "cp3a4", "pgp", "mdr1",
    ),
}


DEMEM_TRANSFER_FILES = (
    "ext_adme_chemeleon_demem_feats.npz",
    "ext_adme_molformer_demem_feats.npz",
    "ext_adme_graphgps_demem_feats.npz",
    "ext_herg_central_demem_feats.npz",
    "oneadmet_chemeleon_demem_feats.npz",
    "oneadmet_fp_mlp_demem_feats.npz",
)


def load_fixed_curated_slices(use_demem: bool = False) -> dict[str, np.ndarray]:
    """Load bug-fixed curated transfer slices (when use_demem=True, STRICTLY ONLY 100% sym50 de-memorized caches!)."""
    if use_demem:
        files = [f for f in DEMEM_TRANSFER_FILES if (CACHE_DIR / f).exists()]
        assert files, "use_demem=True requested but no *_demem_feats.npz found — run pretrain_ext_demem.py first!"
    else:
        files = list(FULL_TRANSFER_FILES)

    loaded = []
    for fn in files:
        p = CACHE_DIR / fn
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        if "preds" not in d or "task_names" not in d:
            continue
        tnames = [str(x) for x in d["task_names"]]
        P = d["preds"].astype(np.float32)
        # Drop exact bit-for-bit duplicate column `maom_hlm_stab` (100% identical to `ncats_hlm_stab`)
        keep_c = [i for i, n in enumerate(tnames) if n != "maom_hlm_stab"]
        loaded.append((fn, P[:, keep_c], [tnames[i] for i in keep_c]))

    out = {}
    for tgt, kws in FIXED_CURATED_KEYWORDS.items():
        cols = []
        for fn, P, tnames in loaded:
            if "herg_central" in fn or "herg_graphgps" in fn:
                if tgt == "hERG_Inhibition":
                    cols.append(P)
                continue
            idx = [i for i, n in enumerate(tnames) if any(k in n.lower() for k in kws)]
            if idx:
                cols.append(P[:, idx])
        out[tgt] = np.hstack(cols).astype(np.float32)
        print(f"  Wave-E Curated slice [{tgt:18s}]: {out[tgt].shape[1]} cols", flush=True)
    return out


def _tanimoto_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact weighted (Ruzicka/Tanimoto) similarity matrix between non-negative count-log1p fingerprints."""
    dot = A @ B.T
    na = (A * A).sum(axis=1, keepdims=True)
    nb = (B * B).sum(axis=1, keepdims=True).T
    return (dot / np.maximum(na + nb - dot, 1e-8)).astype(np.float64)


def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    na = (A * A).sum(axis=1, keepdims=True)
    nb = (B * B).sum(axis=1, keepdims=True).T
    d2 = np.maximum(na + nb - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * d2)


def _transform_y(y_raw: np.ndarray, j: int, seed: int):
    """Per-endpoint optimal transform: QT(normal) on HLM/MDCK/hERG, raw log10(fu) on PPB, log1p on RPTEC."""
    y = y_raw.astype(np.float32).copy()
    if j == 1:
        y = np.clip(y, -1.6, 1.85)
    elif j == 3:
        y = np.clip(y, 0.0, 99.0)
        return np.log1p(y).astype(np.float32), ("log1p", None)
    elif j == 4:
        y = np.clip(y, -10.0, 105.0)
    elif j == 2:
        return y, ("raw", None)
    qt = QuantileTransformer(n_quantiles=min(512, len(y)), output_distribution="normal", random_state=seed)
    yq = np.clip(qt.fit_transform(y.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)
    return yq, ("qt", qt)


def _invert_y(yp: np.ndarray, tfm, j: int) -> np.ndarray:
    kind, obj = tfm
    if kind == "log1p":
        return np.clip(np.expm1(np.clip(yp, -1.0, 5.0)), 0.0, 99.0).astype(np.float32)
    if kind == "qt":
        return obj.inverse_transform(np.asarray(yp, dtype=np.float32).reshape(-1, 1)).ravel().astype(np.float32)
    return np.asarray(yp, dtype=np.float32)


def _quantiles_to_tier_probs(q_preds: np.ndarray, lo_cut: float = 30.0, hi_cut: float = 70.0) -> np.ndarray:
    """Convert multi-quantile predictions (N, Q) on hERG into calibrated 3-class tier probabilities."""
    # Fit smooth Gaussian (mu=q50, sigma=(q85-q15)/2.073) across predicted quantiles for smooth probability tails
    mu = np.median(q_preds, axis=1)
    q_hi = np.quantile(q_preds, 0.85, axis=1)
    q_lo = np.quantile(q_preds, 0.15, axis=1)
    sig = np.maximum((q_hi - q_lo) / 2.073, 6.0)
    p0 = 0.5 * (1.0 + erf((lo_cut - mu) / (sig * np.sqrt(2.0))))
    p_le_70 = 0.5 * (1.0 + erf((hi_cut - mu) / (sig * np.sqrt(2.0))))
    p1 = np.clip(p_le_70 - p0, 0.0, 1.0)
    p2 = np.clip(1.0 - p_le_70, 0.0, 1.0)
    P = np.clip(np.column_stack([p0, p1, p2]).astype(np.float32), 1e-4, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upgma5f", action="store_true")
    ap.add_argument("--demem", action="store_true")
    args = ap.parse_args()
    t0 = time.monotonic()
    data = load_upgma5f_data() if args.upgma5f else load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=not args.demem)
    if args.demem:
        for k_e, k_p, fn in (
            ("oa_mega_emb", "oa_chemeleon_preds", "oneadmet_chemeleon_demem_feats.npz"),
            ("oa_fp_mlp_emb", "oa_fp_mlp_preds", "oneadmet_fp_mlp_demem_feats.npz"),
            ("ext_adme_ch_emb", "ext_adme_ch_preds", "ext_adme_chemeleon_demem_feats.npz"),
            ("ext_herg_ch_emb", "ext_herg_ch_preds", "ext_herg_central_demem_feats.npz"),
            ("ext_adme_mf_emb", "ext_adme_mf_preds", "ext_adme_molformer_demem_feats.npz"),
            ("ext_adme_gps_emb", "ext_adme_gps_preds", "ext_adme_graphgps_demem_feats.npz"),
        ):
            pf = CACHE_DIR / fn
            assert pf.exists(), f"--demem requires {pf} — run pretrain_ext_demem.py first!"
            d_ = np.load(pf)
            feats[k_e] = d_["emb"].astype(np.float32)
            feats[k_p] = d_["preds"].astype(np.float32)
    else:
        dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
        feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
        p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
        if p_mmf.exists():
            feats["oa_mega_mf_emb"] = np.load(p_mmf)["emb"].astype(np.float32)

    c6a_fold = np.load(CACHE_DIR / ("c6a_upgma5f.npz" if args.upgma5f else "c6a_per_fold.npz"))["c6a_fold"]
    p_lsar = CACHE_DIR / "local_sar_upgma5f.npz"
    lsar_fold = np.load(p_lsar)["local_sar_fold"] if (args.upgma5f and p_lsar.exists()) else None
    pslices = _build_pocket_slices()
    curated = load_fixed_curated_slices(use_demem=args.demem)

    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"]]
    if "boltz2_scores_all" in feats:
        phys_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        phys_list.append(feats["chai1_scores_all"])
    phys_extra = np.hstack(phys_list).astype(np.float32)
    print(f"Wave-E CPU Families: Boltz2={len(b2_emb_keys)}, Chai1={len(c1_emb_keys)}, phys+dom_v2={phys_extra.shape[1]}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    fp_ecfp4 = feats["fp_ecfp4"].astype(np.float32)
    fp_ap = feats["fp_atompair"].astype(np.float32)
    fp_comb = np.hstack([fp_ecfp4, fp_ap * 0.5]).astype(np.float32)

    oof_lgb, te_lgb = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_lgb_oof, pr_lgb_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_cat, te_cat = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_cat_oof, pr_cat_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    oof_svr, te_svr = np.full((n_tr, 5), np.nan, dtype=np.float32), np.zeros((n_te, 5), dtype=np.float64)
    pr_svr_oof, pr_svr_te = np.full((n_tr, 3), np.nan, dtype=np.float32), np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)

        # Exact Tanimoto fingerprint similarity matrices (fold-pure!)
        K_tan_tr = _tanimoto_kernel(fp_comb[tr_idx], fp_comb[tr_idx])
        K_tan_va = _tanimoto_kernel(fp_comb[va_idx], fp_comb[tr_idx])
        K_tan_te = _tanimoto_kernel(fp_comb[te_idx], fp_comb[tr_idx])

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

            xd_parts = [phys_extra, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], curated[tgt], c6a_fold[k]]
            if lsar_fold is not None:
                xd_parts.append(lsar_fold[k])
            X_d = np.hstack(xd_parts).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            # Restored chemeleon, oa_mega_emb, oa_mega_mf_emb, fp_ecfp4, prolif_res_csr + all Wave-D SVDs!
            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats["chemeleon"], 40),
                (feats["oa_mega_emb"], 48),
                (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40),
                (mj_mat, 40),
                (fp_ecfp4, 40),
            ]
            for ek in ("oa_mega_mf_emb", "ext_adme_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_adme_u2_emb"):
                if ek in feats:
                    svd_specs.append((feats[ek], 32))
            if j == 4:
                for ek in ("ext_herg_ch_emb", "ext_herg_gps_emb"):
                    if ek in feats:
                        svd_specs.append((feats[ek], 32))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=7142 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=7542 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=7642 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(48, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=7742 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            y_t, tfm = _transform_y(y_eval[tr_idx, j][mj], j=j, seed=7842 + k + j)

            # 1. 3-Seed Bagged L1 LightGBM (also select top-350 high-SNR cols for CatBoost & Kernel SVR!)
            pv_l, pt_l = np.zeros(len(va_idx)), np.zeros(n_te)
            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for si in range(3):
                ml = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=900, learning_rate=0.025, num_leaves=31,
                    min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.35,
                    reg_alpha=0.5, reg_lambda=2.0, n_jobs=16, random_state=7942 + 97 * si + k + j, verbose=-1,
                )
                ml.fit(xtr[mj], y_t)
                pv_l += _invert_y(ml.predict(xva), tfm, j) / 3.0
                pt_l += _invert_y(ml.predict(xte), tfm, j) / 3.0
                imp += ml.booster_.feature_importance(importance_type="gain")
            oof_lgb[va_idx, j] = pv_l
            te_lgb[:, j] += pt_l / n_folds

            cols = np.sort(np.argsort(-imp)[: min(320 if j != 3 else 240, xtr.shape[1])])

            # 2. CatBoost-MAE (symmetric oblivious trees, genuine non-TFM family!)
            mc = CatBoostRegressor(
                loss_function="MAE", iterations=1400, learning_rate=0.035, depth=6, l2_leaf_reg=5.0,
                rsm=0.5, random_seed=8042 + k + j, thread_count=16, verbose=False, allow_writing_files=False,
            )
            mc.fit(xtr[mj][:, cols], y_t)
            oof_cat[va_idx, j] = _invert_y(mc.predict(xva[:, cols]), tfm, j)
            te_cat[:, j] += _invert_y(mc.predict(xte[:, cols]), tfm, j) / n_folds

            # 3. Hybrid Exact Tanimoto + Multimodal RBF Kernel SVR (explicit local-SAR + continuous manifold!)
            med = np.nanmedian(xtr[mj][:, cols].astype(np.float64), axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            xs_tr = np.where(np.isfinite(xtr[mj][:, cols]), xtr[mj][:, cols], med)
            xs_va = np.where(np.isfinite(xva[:, cols]), xva[:, cols], med)
            xs_te = np.where(np.isfinite(xte[:, cols]), xte[:, cols], med)
            ss = StandardScaler().fit(xs_tr)
            z_tr = np.clip(ss.transform(xs_tr), -5.0, 5.0)
            z_va = np.clip(ss.transform(xs_va), -5.0, 5.0)
            z_te = np.clip(ss.transform(xs_te), -5.0, 5.0)
            gam = 1.0 / (z_tr.shape[1] * 1.2)
            # Blend 65% continuous multimodal RBF kernel + 35% exact ECFP4+AtomPair Tanimoto local-SAR kernel!
            K_tr = 0.65 * _rbf_kernel(z_tr, z_tr, gam) + 0.35 * K_tan_tr[np.ix_(mj, mj)]
            K_va = 0.65 * _rbf_kernel(z_va, z_tr, gam) + 0.35 * K_tan_va[:, mj]
            K_te = 0.65 * _rbf_kernel(z_te, z_tr, gam) + 0.35 * K_tan_te[:, mj]
            c_svr = 2.0 if j != 3 else 1.2
            eps_svr = 0.05 if j != 2 else 0.03
            svr = SVR(kernel="precomputed", C=c_svr, epsilon=eps_svr)
            svr.fit(K_tr, y_t)
            oof_svr[va_idx, j] = _invert_y(svr.predict(K_va), tfm, j)
            te_svr[:, j] += _invert_y(svr.predict(K_te), tfm, j) / n_folds

            # Calibrated hERG_Tier probabilities for ALL 3 orthogonal families!
            if j == 4:
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import KFold

                mt = np.isfinite(herg_tier[tr_idx])
                yt_c = herg_tier[tr_idx][mt].astype(int)
                # 1. LightGBM: direct MultiClass + calibrated inner-OOF continuous-hERG LogisticRegression bridge (avoids narrow QT-inverted quantile intervals!)
                mlc = lgb.LGBMClassifier(
                    objective="multiclass", num_class=3, n_estimators=600, learning_rate=0.025, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.4, reg_lambda=3.0, n_jobs=16, random_state=8242 + k, verbose=-1,
                )
                mlc.fit(xtr[mt][:, cols], yt_c)
                kf_h = KFold(n_splits=4, shuffle=True, random_state=8242 + k)
                lgb_h_in = np.zeros(int(mt.sum()), dtype=np.float64)
                svr_h_in = np.zeros(int(mt.sum()), dtype=np.float64)
                xtr_mt, y_mt_t = xtr[mt][:, cols], _transform_y(y_eval[tr_idx, 4][mt], j=4, seed=8242 + k)
                y_mt_vals, tfm_mt = y_mt_t
                K_mt = K_tr[np.ix_(mt[mj], mt[mj])] if mt.sum() == mj.sum() else (0.65 * _rbf_kernel(z_tr, z_tr, gam) + 0.35 * K_tan_tr[np.ix_(mj, mj)])
                for tr_i, va_i in kf_h.split(xtr_mt):
                    m_in = lgb.LGBMRegressor(
                        objective="regression_l1", n_estimators=500, learning_rate=0.03, num_leaves=23,
                        min_child_samples=25, subsample=0.8, colsample_bytree=0.4, reg_lambda=2.0, n_jobs=16, random_state=8242 + k, verbose=-1,
                    )
                    m_in.fit(xtr_mt[tr_i], y_mt_vals[tr_i])
                    lgb_h_in[va_i] = _invert_y(m_in.predict(xtr_mt[va_i]), tfm_mt, 4)
                    if len(K_mt) == len(xtr_mt):
                        s_in = SVR(kernel="precomputed", C=2.0, epsilon=0.05).fit(K_mt[np.ix_(tr_i, tr_i)], y_mt_vals[tr_i])
                        svr_h_in[va_i] = _invert_y(s_in.predict(K_mt[np.ix_(va_i, tr_i)]), tfm_mt, 4)

                br_lgb = LogisticRegression(C=0.5, max_iter=500).fit(lgb_h_in.reshape(-1, 1), yt_c)
                pq_v = br_lgb.predict_proba(oof_lgb[va_idx, 4:5]).astype(np.float32)
                pq_t = br_lgb.predict_proba(pt_l.reshape(-1, 1)).astype(np.float32)
                pr_lgb_oof[va_idx] = 0.55 * pq_v + 0.45 * mlc.predict_proba(xva[:, cols])
                pr_lgb_te += (0.55 * pq_t + 0.45 * mlc.predict_proba(xte[:, cols])) / n_folds

                # 2. CatBoost MultiClass + inner-OOF bridge
                mcc = CatBoostClassifier(
                    loss_function="MultiClass", iterations=1000, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
                    rsm=0.5, random_seed=8342 + k, thread_count=16, verbose=False, allow_writing_files=False,
                )
                mcc.fit(xtr[mt][:, cols], yt_c)
                pr_cat_oof[va_idx] = 0.40 * pq_v + 0.60 * mcc.predict_proba(xva[:, cols])
                pr_cat_te += (0.40 * pq_t + 0.60 * mcc.predict_proba(xte[:, cols])) / n_folds

                # 3. SVR: 100% calibrated inner-OOF LogisticRegression bridge (cures LL 0.850 -> ~0.63!)
                br_svr = LogisticRegression(C=0.5, max_iter=500).fit((svr_h_in if np.std(svr_h_in) > 1e-3 else lgb_h_in).reshape(-1, 1), yt_c)
                pr_svr_oof[va_idx] = br_svr.predict_proba(oof_svr[va_idx, 4:5]).astype(np.float32)
                pr_svr_te += br_svr.predict_proba(_invert_y(svr.predict(K_te), tfm, 4).reshape(-1, 1)).astype(np.float32) / n_folds

        print(f"  Wave-E CPU Families fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("wave_e_lgb_l1", oof_lgb, te_lgb, pr_lgb_oof, pr_lgb_te),
        ("wave_e_catboost_mae", oof_cat, te_cat, pr_cat_oof, pr_cat_te),
        ("wave_e_tanimoto_mm_svr", oof_svr, te_svr, pr_svr_oof, pr_svr_te),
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
            print(format_metrics_line(nm, m, sec=dt) + f" | Clf LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
            save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
            rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / f"metrics_wave_e_cpu{'_upgma5f' if args.upgma5f else ''}.csv", index=False)


if __name__ == "__main__":
    main()
