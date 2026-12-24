"""Strictly-Nested Tabular Foundation Model (Causilo 1.5 / Kumo-Tabular Large / Shallow GBDT) Level-2 Meta-Aggregator!

Tests non-linear tabular final aggregation vs our linear `Sparse_PerTarget + TL-1p` baseline on the canonical
7-fold pure-novel Taylor-Butina split (`nov_824`, ZERO outer-val peeking):
- Strictly inside outer fold `k`, applies fold-pure `TL-1p` to HLM predictions, computes orthogonal pillar summaries
  (`tfm_mean`, `e2e_mol_mean`, `struct3d_mean`, `disagreement_std`), cross-endpoint ensemble context (other 4 targets),
  and compact chemical regime descriptors (`MW, MolLogP, TPSA, NumHDonors, QED, MaxRingSize, NumBasicN`) so the
  tabular meta-model can dynamically gate between 2D/3D/TFM pillars by chemical regime (e.g. macrocycles, high-MW)!
- Benchmarks head-to-head on Track-1 (MA-RAE) AND Track-2 (`hERG_Tier` LL + BayesMCC):
  1. Linear `Sparse_PerTarget + TL-1p` baseline
  2. `Causilo 1.5` L2 Meta-Aggregator (`preds_only` vs `+regime_cross_endpoint`)
  3. `Kumo-Tabular Large` L2 Meta-Aggregator (`preds_only` vs `+regime_cross_endpoint`)
  4. Ultra-shallow regularized `LightGBM-L1` (`max_depth=2, num_leaves=4`) L2 Meta-Aggregator
  5. Strictly nested `Linear + TabFM` Hybrid Meta-Aggregator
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

from eval_leaderboard import (
    _norm_probs,
    _tl1p_transform,
    bayes_expected_mcc_decode,
    fit_sparse_pertarget_ensemble,
)
from eval_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    PREDS_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)
from train_causilo_kumo_v2 import _predict_kumo_n
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

E2E_KW = ("molformer", "graphgps", "atom_attn", "gnn_cotrain", "unimol2", "pure_atom", "chemprop")
STRUCT_KW = ("boltz2", "unimol2", "pure_atom")


def _compute_regime_descriptors(smis: list[str]) -> np.ndarray:
    """Compact 8-d chemical regime descriptors for dynamic pillar gating (100% molecule-intrinsic, zero leakage)."""
    out = np.zeros((len(smis), 8), dtype=np.float32)
    basic_smarts = Chem.MolFromSmarts("[#7;+,$([NX3;H2,H1;!$(NC=O)]),$([NX3;H0;!$(NC=O);!$([n])]);!$([N+](=O)[O-])]")
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ri = m.GetRingInfo()
        max_ring = max((len(r) for r in ri.AtomRings()), default=0)
        n_basic = len(m.GetSubstructMatches(basic_smarts)) if basic_smarts is not None else 0
        out[i] = [
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            Descriptors.NumHDonors(m),
            Descriptors.NumRotatableBonds(m),
            QED.qed(m),
            float(max_ring),
            float(n_basic),
        ]
    return out


def _build_fold_meta_features(
    oof_raw: np.ndarray,
    te_raw: np.ndarray,
    names: list[str],
    y_nov: np.ndarray,
    tr_m: np.ndarray,
    va_m: np.ndarray,
    reg_nov: np.ndarray,
    reg_te: np.ndarray,
    j: int,
    include_regime: bool,
    probs_oof_dict: dict[str, np.ndarray] | None = None,
    probs_te_dict: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly fold-pure Level-2 meta-features for target j."""
    n_m = len(names)
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    # Fold-pure TL-1p alignment on HLM (j=0) for ALL models strictly on tr_m!
    X_tr_all = np.zeros((int(tr_m.sum()), n_m, 5), dtype=np.float32)
    X_va_all = np.zeros((int(va_m.sum()), n_m, 5), dtype=np.float32)
    X_te_all = np.zeros((len(te_raw), n_m, 5), dtype=np.float32)

    m_hlm_tr = tr_m & np.isfinite(y_nov[:, 0])
    for mi in range(n_m):
        res = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_nov[m_hlm_tr, 0] - _tl1p_transform(oof_raw[m_hlm_tr, mi, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5), method="bounded",
        )
        bk = float(res.x)
        X_tr_all[:, mi, 0] = _tl1p_transform(oof_raw[tr_m, mi, 0], bk, lo_hlm, hi_hlm)
        X_va_all[:, mi, 0] = _tl1p_transform(oof_raw[va_m, mi, 0], bk, lo_hlm, hi_hlm)
        X_te_all[:, mi, 0] = _tl1p_transform(te_raw[:, mi, 0], bk, lo_hlm, hi_hlm)
        for jj in range(1, 5):
            X_tr_all[:, mi, jj] = oof_raw[tr_m, mi, jj]
            X_va_all[:, mi, jj] = oof_raw[va_m, mi, jj]
            X_te_all[:, mi, jj] = te_raw[:, mi, jj]

    # Select top-12 models for target j strictly on tr_m MAE so TabFM attention stays razor-sharp!
    maes_j = np.nanmean(np.abs(X_tr_all[:, :, j] - y_nov[tr_m, j][:, None]), axis=0)
    top_idx = np.argsort(maes_j)[: min(12, n_m)]

    e2e_idx = [i for i, n in enumerate(names) if any(k in n for k in E2E_KW)]
    tfm_idx = [i for i in range(n_m) if i not in e2e_idx]
    st_idx = [i for i, n in enumerate(names) if any(k in n for k in STRUCT_KW)]

    def _pack(X3: np.ndarray, reg_d: np.ndarray, p_dict: dict[str, np.ndarray] | None, mask: np.ndarray | None):
        cols = [X3[:, top_idx, j]]
        # Pillar aggregates & uncertainty/disagreement for target j
        agg = [
            np.mean(X3[:, top_idx, j], axis=1, keepdims=True),
            np.median(X3[:, top_idx, j], axis=1, keepdims=True),
            np.std(X3[:, top_idx, j], axis=1, keepdims=True),
        ]
        if e2e_idx:
            agg.append(np.mean(X3[:, e2e_idx, j], axis=1, keepdims=True))
        if tfm_idx:
            agg.append(np.mean(X3[:, tfm_idx, j], axis=1, keepdims=True))
        if st_idx:
            agg.append(np.mean(X3[:, st_idx, j], axis=1, keepdims=True))
        if e2e_idx and tfm_idx:
            agg.append(np.mean(X3[:, e2e_idx, j], axis=1, keepdims=True) - np.mean(X3[:, tfm_idx, j], axis=1, keepdims=True))
        cols.extend(agg)

        if include_regime:
            # Cross-endpoint consensus predictions (other 4 targets!) + 8 chemical regime descriptors
            for jj in range(5):
                if jj != j:
                    cols.append(np.median(X3[:, :, jj], axis=1, keepdims=True))
            cols.append(reg_d)

        # On hERG (j=4), also include pillar expected-tier summaries from calibrated probabilities!
        if j == 4 and p_dict is not None:
            p_e2e = [_norm_probs(p_dict[names[i]][mask] if mask is not None else p_dict[names[i]]) for i in e2e_idx if names[i] in p_dict]
            p_tfm = [_norm_probs(p_dict[names[i]][mask] if mask is not None else p_dict[names[i]]) for i in tfm_idx if names[i] in p_dict]
            if p_e2e:
                pe = np.mean(p_e2e, axis=0)
                cols.append(pe)
            if p_tfm:
                pt = np.mean(p_tfm, axis=0)
                cols.append(pt)
        return np.hstack(cols).astype(np.float32)

    return (
        _pack(X_tr_all, reg_nov[tr_m], probs_oof_dict, tr_m),
        _pack(X_va_all, reg_nov[va_m], probs_oof_dict, va_m),
        _pack(X_te_all, reg_te, probs_te_dict, None),
    )


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov, n_te = len(nov_idx), len(data["test_ids"])
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    nov_smis = data["train_df"]["SMILES"].astype(str).iloc[nov_idx].tolist()
    te_smis = data["test_df"]["SMILES"].astype(str).tolist()
    reg_nov = _compute_regime_descriptors(nov_smis)
    reg_te = _compute_regime_descriptors(te_smis)

    files = sorted(p for p in PREDS_DIR.glob("*.npz") if not p.name.startswith("ablate_"))
    names = [p.stem for p in files]
    oof_list, te_list = [], []
    probs_oof_dict, probs_te_dict = {}, {}
    for p in files:
        d = np.load(p)
        oof_list.append(d["oof_novel"].astype(np.float64))
        te_list.append(d["test_pred"].astype(np.float64))
        if "herg_probs_novel" in d and "herg_probs_test" in d:
            probs_oof_dict[p.stem] = d["herg_probs_novel"].astype(np.float64)
            probs_te_dict[p.stem] = d["herg_probs_test"].astype(np.float64)
    oof_raw = np.stack(oof_list, axis=1)
    te_raw = np.stack(te_list, axis=1)
    print(f"Loaded {len(names)} active models for Strictly-Nested Tabular Meta-Aggregation Benchmark", flush=True)

    # 1. Linear Baseline
    lin_oof, lin_te, _ = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds, te_raw=te_raw)
    print(format_metrics_line("Linear Sparse_PerTarget (base)", evaluate_novel_oof(lin_oof, data)), flush=True)

    kumo_cache: dict = {}
    results = {}

    for mode_name, inc_reg in (("preds_only", False), ("preds+regime+cross", True)):
        c_oof, c_te = np.zeros((n_nov, 5)), np.zeros((n_te, 5))
        k_oof, k_te = np.zeros((n_nov, 5)), np.zeros((n_te, 5))
        g_oof, g_te = np.zeros((n_nov, 5)), np.zeros((n_te, 5))
        pc_oof, pc_te = np.zeros((n_nov, 3)), np.zeros((n_te, 3))
        pk_oof, pk_te = np.zeros((n_nov, 3)), np.zeros((n_te, 3))
        pcc_oof, pcc_te = np.zeros((n_nov, 3)), np.zeros((n_te, 3))

        for j in range(5):
            for k in range(n_folds):
                tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
                va_m = fold_ids == k
                xtr, xva, xte = _build_fold_meta_features(
                    oof_raw, te_raw, names, y_nov, tr_m, va_m, reg_nov, reg_te, j=j,
                    include_regime=inc_reg, probs_oof_dict=probs_oof_dict, probs_te_dict=probs_te_dict,
                )
                yj = y_nov[tr_m, j].astype(np.float32)
                if j == 3:
                    yj = np.clip(yj, 0.0, 99.0)
                elif j == 4:
                    yj = np.clip(yj, -10.0, 105.0)

                # Ultra-shallow L1 GBDT meta baseline
                mg = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=120, learning_rate=0.03, max_depth=2, num_leaves=4,
                    min_child_samples=35, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=8, random_state=42 + k + j, verbose=-1,
                )
                mg.fit(xtr, yj)
                pv_g, pt_g = mg.predict(xva), mg.predict(xte)

                if j == 4:
                    pv_c, pt_c, qcv, qct = _predict_causilo_reg_with_qtier(xtr, yj, xva, xte, seed=42 + k)
                    pv_k, pt_k, qkv, qkt = _predict_kumo_reg_with_qtier(xtr, yj, xva, xte, model_cache=kumo_cache, seed=42 + k, num_estimators=16)
                    pc_oof[va_m] = qcv
                    pc_te += qct / n_folds
                    pk_oof[va_m] = qkv
                    pk_te += qkt / n_folds
                    # Direct 3-class CausiloClassifier on the meta features!
                    mt_c = (fold_ids != k) & mh
                    xtr_c, xva_c, xte_c = _build_fold_meta_features(
                        oof_raw, te_raw, names, y_nov, mt_c, va_m, reg_nov, reg_te, j=4,
                        include_regime=inc_reg, probs_oof_dict=probs_oof_dict, probs_te_dict=probs_te_dict,
                    )
                    ccv, cct = _predict_causilo(xtr_c, ht_nov[mt_c].astype(np.int64), xva_c, xte_c, is_clf=True, seed=42 + k)
                    pcc_oof[va_m] = ccv
                    pcc_te += cct / n_folds
                else:
                    pv_c, pt_c = _predict_causilo(xtr, yj, xva, xte, is_clf=False, seed=42 + k)
                    pv_k, pt_k = _predict_kumo_n(xtr, yj, xva, xte, is_clf=False, model_cache=kumo_cache, seed=42 + k, num_estimators=16)

                if j == 3:
                    pv_c, pt_c = np.clip(pv_c, 0.0, 99.0), np.clip(pt_c, 0.0, 99.0)
                    pv_k, pt_k = np.clip(pv_k, 0.0, 99.0), np.clip(pt_k, 0.0, 99.0)
                    pv_g, pt_g = np.clip(pv_g, 0.0, 99.0), np.clip(pt_g, 0.0, 99.0)

                c_oof[va_m, j], c_te[:, j] = pv_c, c_te[:, j] + pt_c / n_folds
                k_oof[va_m, j], k_te[:, j] = pv_k, k_te[:, j] + pt_k / n_folds
                g_oof[va_m, j], g_te[:, j] = pv_g, g_te[:, j] + pt_g / n_folds

        print(f"\n=== Mode: {mode_name} ===")
        for lbl, oo in (
            (f"L2_Causilo ({mode_name})", c_oof),
            (f"L2_Kumo ({mode_name})", k_oof),
            (f"L2_ShallowLGB ({mode_name})", g_oof),
            (f"L2_TabFM_Avg ({mode_name})", 0.5 * c_oof + 0.5 * k_oof),
            (f"Hybrid 50/50 Lin+TabFM ({mode_name})", 0.5 * lin_oof + 0.25 * c_oof + 0.25 * k_oof),
            (f"Hybrid 65/35 Lin+TabFM ({mode_name})", 0.65 * lin_oof + 0.175 * c_oof + 0.175 * k_oof),
        ):
            print(format_metrics_line(lbl, evaluate_novel_oof(oo, data)), flush=True)

        for lbl, po in (
            (f"T2_L2_Causilo_999Q ({mode_name})", pc_oof),
            (f"T2_L2_Kumo_999Q ({mode_name})", pk_oof),
            (f"T2_L2_Causilo_Clf ({mode_name})", pcc_oof),
            (f"T2_L2_TabFM_Blend ({mode_name})", _norm_probs(0.35 * pc_oof + 0.35 * pk_oof + 0.30 * pcc_oof)),
        ):
            p_n = _norm_probs(po)
            ll = float(log_loss(yt, p_n[mh]))
            bmcc = float(matthews_corrcoef(yt, bayes_expected_mcc_decode(p_n)[mh]))
            f1 = float(f1_score(yt, bayes_expected_mcc_decode(p_n)[mh], average="macro"))
            print(f"  {lbl:42s} | LL={ll:.4f} | BayesMCC={bmcc:.4f} | MacroF1={f1:.4f}", flush=True)
        results[mode_name] = (c_oof, k_oof, pc_oof, pk_oof, pcc_oof)

    print(f"\nDone in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
