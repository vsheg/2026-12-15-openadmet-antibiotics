"""Mechanistically Curated Zero-Bloat Target Specialists (`mech_causilo_expert`, `mech_kumo_expert`).

Diagnosed why `l2_causilo_adme_v2` (0.7237) suffered on RPTEC (0.8727 vs compact `causilo_mega` 0.8489):
feeding 1,927 mostly irrelevant BindingDB kinase/GPCR columns into a single GBDT gain selector drowns out
true mechanistic signals on lower-SNR targets (`RPTEC`, `HLM`, `MDCK`).

Fix (strictly 7-fold pure-novel Butina CV, ZERO outer val peeking):
- Surgically filters ALL 12 leak-free external transfer caches by exact `task_names` so EACH endpoint ONLY sees
  biologically matched mechanistic tasks (e.g. HLM sees NCATS/Biogen/ExpansionRx/ASAP HLM/RLM/MLM + CYP direct/TDI/Emax;
  RPTEC sees HEK293/HepG2/MMP/ToxCast/PXR/AhR cytotoxicity + renal/pKa/logD; MDCK sees Caco-2/MDCK/PAMPA/Pgp/BCRP;
  PPB sees HPPB/RPPB/MPPB/pKa/LogD/LogS; hERG sees 283k hERG_Central/Karim/TDC + HEK293 + CYP2D6 + pKa)!
- Pairs each mechanistic transfer slice with ALL 15 Boltz-2 pockets + Chai-1 + matched 3D Uni-Mol2 docked +
  ProLIF + ADME-domain physics + RDKit 2D + C6a + compact fold-pure SVD!
- Outputs exact L1 medians (Causilo 1.5 + Kumo-Tabular Large E=16) and pure 999-quantile continuous->tier `hERG_Tier`!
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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss, matthews_corrcoef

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
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier
from train_target_specific import TARGET_MOLJEPA, TARGET_U2_DOCK, _build_pocket_slices

warnings.filterwarnings("ignore")

MECH_TASK_KEYWORDS = {
    "HLM_CLint": (
        "hlm", "rlm", "mlm", "microsome", "cl_int", "clearance", "half-life", "half_life",
        "cyp", "cp3a4", "cp2d6", "cp2c9", "cp1a2", "cp2c19", "cp2c8", "aofa", "aofb", "hyes",
        "logd", "logp", "lipo", "pka", "aqsoldb", "ksol", "logs", "pxr", "ahr",
    ),
    "MDCK-MDR1_Papp": (
        "mdck", "caco", "pampa", "pgp", "mdr1", "abcg2", "bcrp", "efflux", "papp",
        "logd", "logp", "lipo", "pka", "logs", "ksol", "aqsoldb", "vdss", "bbb", "hia",
        "cyp2d6", "cp2d6", "ppb",
    ),
    "PPB_fu": (
        "ppb", "ppbr", "protein_binding", "albumin", "agp", "logd", "logp", "lipo",
        "logs", "ksol", "aqsoldb", "pka", "vdss", "cyp2c9", "cp2c9", "cyp3a4", "cp3a4",
        "mmp_score",
    ),
    "RPTEC_Cytotoxicity": (
        "qhts_", "hek293", "hepg2", "mmp", "cytotox", "cellloss", "viab", "mito", "oxid", "apopt",
        "tox21", "dili", "ld50", "clintox", "renal", "kidney", "nephro", "cell-prolif", "pgi50",
        "pld50", "pxr", "ahr", "sider_renal", "sider_hepato", "sider_cardiac",
        "logd", "logp", "lipo", "logs", "aqsoldb", "pka", "ppb", "herg", "cyp2c9", "cyp3a4",
    ),
    "hERG_Inhibition": (
        "herg", "kcnh2", "cyp2d6", "cp2d6", "hek293", "hepg2", "mmp", "cardiac",
        "pka", "logd", "logp", "lipo", "vdss", "ppb", "cyp3a4", "cp3a4", "pgp", "mdr1",
    ),
}

TRANSFER_FILES = (
    "ext_adme_chemeleon_feats.npz",
    "ext_adme_molformer_feats.npz",
    "ext_adme_graphgps_feats.npz",
    "ext_herg_central_feats.npz",
    "ext_herg_graphgps_feats.npz",
    "oneadmet_mega_chemeleon_feats.npz",
    "oneadmet_mega_molformer_feats.npz",
    "oneadmet_mega_graphgps_feats.npz",
    "oneadmet_chemberta_feats.npz",
    "ext_adme_unimol2_feats.npz",
)


def _load_mechanistic_slices() -> dict[str, np.ndarray]:
    loaded = []
    for fn in TRANSFER_FILES:
        p = CACHE_DIR / fn
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        if "preds" not in d or "task_names" not in d:
            continue
        loaded.append((fn, d["preds"].astype(np.float32), [str(x) for x in d["task_names"]]))

    out = {}
    for tgt, kws in MECH_TASK_KEYWORDS.items():
        cols = []
        for fn, P, tnames in loaded:
            # Always keep ALL 5 columns of dedicated hERG_Central caches on hERG; keyword-match all others!
            if "herg_central" in fn or "herg_graphgps" in fn:
                if tgt == "hERG_Inhibition":
                    cols.append(P)
                continue
            idx = [i for i, n in enumerate(tnames) if any(k in n.lower() for k in kws)]
            if idx:
                cols.append(P[:, idx])
        out[tgt] = np.hstack(cols).astype(np.float32)
        print(f"  Mechanistic transfer slice [{tgt:18s}]: {out[tgt].shape[1]} curated cols", flush=True)
    return out


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    c6a_fold = np.load(CACHE_DIR / "c6a_per_fold.npz")["c6a_fold"]
    pslices = _build_pocket_slices()

    dm = np.load(CACHE_DIR / "oneadmet_mega_chemeleon_feats.npz")
    feats["oa_mega_emb"] = dm["emb"].astype(np.float32)
    p_mmf = CACHE_DIR / "oneadmet_mega_molformer_feats.npz"
    if p_mmf.exists():
        feats["oa_mega_mf_emb"] = np.load(p_mmf)["emb"].astype(np.float32)

    mech_slices = _load_mechanistic_slices()
    b2_emb_keys = sorted(k for k in feats if k.startswith("boltz2_emb_"))
    c1_emb_keys = sorted(k for k in feats if k.startswith("chai1_emb_"))
    phys_list = [feats["adme_domain"]]
    if "boltz2_scores_all" in feats:
        phys_list.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        phys_list.append(feats["chai1_scores_all"])
    phys_extra = np.hstack(phys_list).astype(np.float32)
    print(f"Mech Specialists: Boltz2_pks={len(b2_emb_keys)} | Chai1_pks={len(c1_emb_keys)} | phys+cofold={phys_extra.shape[1]}", flush=True)

    n_tr, n_te = len(data["train_ids"]), len(data["test_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    nov_idx = data["novel_idx"]
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    y_eval, herg_tier = data["y_eval"], data["herg_tier"]

    # Crisp per-target feature budgets (compact k=160 on RPTEC to maximize SNR!)
    k_budget = (240, 280, 280, 160, 280)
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

            X_d = np.hstack([phys_extra, pocket_phys, pr_act[:, : min(120, pr_act.shape[1])], feats["rdkit_2d"], mech_slices[tgt], c6a_fold[k]]).astype(np.float32)
            X_d = np.where(np.isfinite(X_d), X_d, np.nan)

            s_tr, s_va, s_te = [], [], []
            svd_specs = [
                (feats[u2_key], 40),
                (feats["u2_vac_mean_boltz"], 40),
                (mj_mat, 40),
            ]
            for ek in ("ext_adme_ch_emb", "ext_adme_mf_emb", "ext_adme_gps_emb", "ext_adme_u2_emb"):
                if ek in feats:
                    svd_specs.append((feats[ek], 32))
            if j == 4:
                for ek in ("ext_herg_ch_emb", "ext_herg_gps_emb"):
                    if ek in feats:
                        svd_specs.append((feats[ek], 32))
            for si, (src, nc) in enumerate(svd_specs):
                a, b, c = _svd_std_block(src, tr_idx, va_idx, te_idx, nc=nc, seed=842 + 13 * si + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            b2_tgt = [feats[f"boltz2_emb_{pk}"] for pk in B2_TARGET_PK[tgt] if f"boltz2_emb_{pk}" in feats]
            if b2_tgt:
                a, b, c = _svd_std_block(np.hstack(b2_tgt).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=942 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if len(b2_emb_keys) >= 2:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in b2_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=48, seed=1042 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)
            if c1_emb_keys:
                a, b, c = _svd_std_block(np.hstack([feats[ek] for ek in c1_emb_keys]).astype(np.float32), tr_idx, va_idx, te_idx, nc=min(48, sum(feats[ek].shape[1] for ek in c1_emb_keys) - 1), seed=1142 + k + j)
                s_tr.append(a); s_va.append(b); s_te.append(c)

            xtr = np.hstack([X_d[tr_idx], *s_tr]).astype(np.float32)
            xva = np.hstack([X_d[va_idx], *s_va]).astype(np.float32)
            xte = np.hstack([X_d[te_idx], *s_te]).astype(np.float32)

            mj = np.isfinite(y_eval[tr_idx, j])
            yj = y_eval[tr_idx, j][mj]
            # Strictly inside-fold training target winsorization (prevents Kumo/Causilo 999-Q bar-distribution stretching from -276%/+231% hERG & -3.03 MDCK artifacts; NEVER touches val targets!)
            if j == 1:
                yj = np.clip(yj, -1.6, 1.85)
            elif j == 3:
                yj = np.clip(yj, 0.0, 99.0)
            elif j == 4:
                yj = np.clip(yj, -10.0, 105.0)

            # Stability-bagged 2-seed L1 LightGBM feature selection strictly inside tr_idx!
            imp = np.zeros(xtr.shape[1], dtype=np.float64)
            for s_lgb in (0, 1):
                m_sel = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=280, learning_rate=0.04, num_leaves=23,
                    min_child_samples=30, subsample=0.8, colsample_bytree=0.45, n_jobs=16,
                    random_state=842 + 37 * s_lgb + k + j, verbose=-1,
                )
                m_sel.fit(xtr[mj], yj)
                imp += m_sel.booster_.feature_importance(importance_type="gain")
            cols = np.sort(np.argsort(-imp)[: min(k_budget[j], xtr.shape[1])])

            if j == 4:
                pc_v, pc_t, qcv, qct = _predict_causilo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], seed=842 + k)
                pk_v, pk_t, qkv, qkt = _predict_kumo_reg_with_qtier(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], model_cache=kumo_cache, seed=842 + k, num_estimators=16)
                pr_c_oof[va_idx] = qcv
                pr_c_te += qct / n_folds
                pr_k_oof[va_idx] = qkv
                pr_k_te += qkt / n_folds
            else:
                pc_v, pc_t = _predict_causilo(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, seed=842 + k)
                pk_v, pk_t = _predict_kumo_n(xtr[mj][:, cols], yj, xva[:, cols], xte[:, cols], is_clf=False, model_cache=kumo_cache, seed=842 + k, num_estimators=16)
            if j == 3:
                pc_v, pc_t = np.clip(pc_v, 0.0, 99.0), np.clip(pc_t, 0.0, 99.0)
                pk_v, pk_t = np.clip(pk_v, 0.0, 99.0), np.clip(pk_t, 0.0, 99.0)
            oof_c[va_idx, j] = pc_v
            te_c[:, j] += pc_t / n_folds
            oof_k[va_idx, j] = pk_v
            te_k[:, j] += pk_t / n_folds

        print(f"  Mech-Specialists fold {k}/{n_folds-1} done ({time.monotonic()-tk:.1f}s)", flush=True)

    dt = time.monotonic() - t0
    ht_n = herg_tier[nov_idx]
    mhn = np.isfinite(ht_n)
    rows = []
    for nm, oo, te, po, pt in (
        ("mech_causilo_expert", oof_c, te_c, pr_c_oof, pr_c_te),
        ("mech_kumo_expert", oof_k, te_k, pr_k_oof, pr_k_te),
    ):
        m = evaluate_novel_oof(oo[nov_idx], data)
        ll = float(log_loss(ht_n[mhn].astype(int), np.clip(po[nov_idx][mhn], 1e-6, 1.0)))
        bmcc = float(matthews_corrcoef(ht_n[mhn].astype(int), bayes_expected_mcc_decode(po[nov_idx][mhn])))
        print(format_metrics_line(nm, m, sec=dt) + f" | 999Q LL={ll:.4f} BayesMCC={bmcc:.4f}", flush=True)
        save_model_preds(nm, oo[nov_idx], te.astype(np.float32), herg_probs_novel=po[nov_idx], herg_probs_test=pt.astype(np.float32))
        rows.append({"model": nm, **m, "clf_logloss": ll, "clf_bayes_mcc": bmcc})
    pd.DataFrame(rows).sort_values("MA_RAE").to_csv(EXP_DIR / "metrics_mech_experts.csv", index=False)


if __name__ == "__main__":
    main()
