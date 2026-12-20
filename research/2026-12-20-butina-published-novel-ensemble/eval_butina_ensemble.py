"""Nested 5-fold Taylor-Butina (Tc>=0.35) cluster-disjoint simple ensemble benchmark & submission export."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
_PREV_DIR = ROOT / "research" / "2026-12-19-positive-linear-ensemble-censoring"
for _p in (str(ROOT), str(_PREV_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    CENSORED_TARGETS,
    compute_rae,
    load_aligned_datasets,
)
from eval_simple_ensembles import (
    _model_family,
    benchmark_classification_ensembles,
    benchmark_regression_ensembles,
)

from src.config import ID_COL, LOG10_TARGETS, SMILES_COL, SUBMISSION_REGRESSION_TARGETS
from src.metrics import evaluate_oof, print_metrics_summary
from src.submission import save_and_verify_submissions

warnings.filterwarnings("ignore")

SPLIT_JSON = ROOT / "data" / "processed" / "butina_tc35_novel_5fold_splits.json"
PREDS_DIR = _THIS_DIR / "preds" / "base"


def load_butina_regression_zoo(target: str, novel_mask: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load all Butina-trained base models for a regression target, restricted to novel_mask rows for OOF."""
    names, oofs, tests = [], [], []
    for p in sorted(PREDS_DIR.glob(f"{target}__*.npz")):
        mname = p.stem.split("__", 1)[1]
        z = np.load(p)
        oof_full = z["oof"].astype(np.float64)
        te = z["test"].astype(np.float64)
        oof_nov = oof_full[novel_mask]
        if np.isfinite(oof_nov).all() and np.isfinite(te).all():
            names.append(mname)
            oofs.append(oof_nov)
            tests.append(te)
    return names, np.column_stack(oofs), np.column_stack(tests)


def load_butina_classification_zoo(
    hi_oof_nov: np.ndarray,
    hi_te: np.ndarray,
    y_tier_nov: np.ndarray,
    eq_nov: np.ndarray,
    fold_nov: np.ndarray,
    novel_mask: np.ndarray,
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Load all Butina-trained smooth log-loss hERG_Tier base classifiers + fold-pure hERG_Inh bridge."""
    names, oofs, tests = [], [], []
    for p in sorted(PREDS_DIR.glob("hERG_Tier__*.npz")):
        mname = p.stem.split("__", 1)[1]
        z = np.load(p)
        oof_nov = np.clip(z["oof"].astype(np.float64)[novel_mask], 1e-6, 1.0 - 1e-6)
        oof_nov /= oof_nov.sum(axis=1, keepdims=True)
        te = np.clip(z["test"].astype(np.float64), 1e-6, 1.0 - 1e-6)
        te /= te.sum(axis=1, keepdims=True)
        if np.isfinite(oof_nov).all() and np.isfinite(te).all():
            names.append(mname)
            oofs.append(oof_nov)
            tests.append(te)

    # Fold-pure continuous hERG_Inhibition -> 3-class probability bridge on Butina novel folds
    bridge_oof = np.zeros((len(y_tier_nov), 3), dtype=np.float64)
    bridge_te = np.zeros((len(hi_te), 3), dtype=np.float64)
    for k in range(5):
        tr_m = (fold_nov != k) & eq_nov
        va_all = fold_nov == k
        lr = LogisticRegression(C=1.0, max_iter=500)
        x_tr_b = np.column_stack([hi_oof_nov[tr_m], hi_oof_nov[tr_m] ** 2 / 100.0])
        x_va_b = np.column_stack([hi_oof_nov[va_all], hi_oof_nov[va_all] ** 2 / 100.0])
        x_te_b = np.column_stack([hi_te, hi_te**2 / 100.0])
        lr.fit(x_tr_b, y_tier_nov[tr_m].astype(int))
        bridge_oof[va_all] = np.clip(lr.predict_proba(x_va_b), 1e-6, 1.0 - 1e-6)
        bridge_te += np.clip(lr.predict_proba(x_te_b), 1e-6, 1.0 - 1e-6) / 5.0
    names.append("hERG_Inh_PosLin_Bridge")
    oofs.append(bridge_oof)
    tests.append(bridge_te)
    return names, oofs, tests


def main() -> None:
    data = load_aligned_datasets()
    tr, y_eval, censor, herg_tier = data["train"], data["y_eval"], data["censor"], data["herg_tier"]

    sp = json.loads(SPLIT_JSON.read_text())
    fold_id_full = np.array(sp["fold_id"], dtype=int)
    novel_mask = fold_id_full >= 0
    nov_idx = np.where(novel_mask)[0]
    fold_nov = fold_id_full[novel_mask]

    print(
        f"=== Stage 3: Nested 5-Fold Butina Tc>=0.35 Simple Ensembles "
        f"(Evaluating on {len(nov_idx):,} Strictly Novel Out-of-Cluster Compounds) ===",
        flush=True,
    )

    all_reg_dfs: list[pd.DataFrame] = []
    all_reg_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    all_reg_weights: dict[str, dict[str, dict]] = {}
    base_rows: list[dict] = []

    for tgt in ALL_REG_TARGETS:
        cd = censor[tgt]
        y_nov = cd["y"][novel_mask]
        eq_nov = cd["eq"][novel_mask]
        names, X_oof, X_test = load_butina_regression_zoo(tgt, novel_mask)
        print(f"\n--- {tgt} ({len(names)} base models across {len({_model_family(n) for n in names})} families; N_novel_eq={int(eq_nov.sum())}) ---", flush=True)
        for j, nm in enumerate(names):
            base_rows.append(
                {
                    "target": tgt,
                    "model": nm,
                    "family": _model_family(nm),
                    "butina_novel_oof_rae": round(compute_rae(y_nov[eq_nov], X_oof[eq_nov, j]), 5),
                }
            )
        df_t, pmap, wmap = benchmark_regression_ensembles(tgt, names, X_oof, X_test, y_nov, eq_nov, fold_nov)
        all_reg_dfs.append(df_t)
        all_reg_preds[tgt] = pmap
        all_reg_weights[tgt] = wmap
        print(df_t.sort_values("nested_oof_rae").head(8).to_string(index=False), flush=True)

    reg_df = pd.concat(all_reg_dfs, ignore_index=True)
    reg_df.to_csv(_THIS_DIR / "simple_ensembles_reg.csv", index=False)
    pd.DataFrame(base_rows).to_csv(_THIS_DIR / "base_zoo_leaderboard.csv", index=False)

    t1_df = (
        reg_df[reg_df["target"].isin(SUBMISSION_REGRESSION_TARGETS)]
        .groupby("method", as_index=False)[["nested_oof_rae", "insample_rae", "overfit_gap", "n_active_pos", "n_active_neg", "eff_n_models"]]
        .mean()
        .sort_values("nested_oof_rae")
    )
    t1_df.to_csv(_THIS_DIR / "simple_ensembles_track1_summary.csv", index=False)
    print("\n=== TRACK 1 MACRO 4-ENDPOINT MA-RAE (STRICT NESTED 5-FOLD BUTINA Tc>=0.35 NOVEL CV) ===", flush=True)
    print(t1_df.to_string(index=False), flush=True)

    pos_only = t1_df[t1_df["n_active_neg"] == 0]
    best_t1_method = str(pos_only.iloc[0]["method"])
    best_t1_marae = float(pos_only.iloc[0]["nested_oof_rae"])
    print(f"\n>>> BEST STRICTLY POSITIVE LINEAR TRACK 1 ENSEMBLE (BUTINA): {best_t1_method} (MA-RAE = {best_t1_marae:.4f}) <<<", flush=True)

    # ── Stage 3B: Track 2 hERG_Tier on Butina Novel Folds ────────────────────
    print("\n=== Stage 3B: 13 Simple Probability Ensembles on hERG_Tier (Butina Novel CV) ===", flush=True)
    # Pick best positive hERG_Inh ensemble for bridge
    hi_pos_df = reg_df[(reg_df["target"] == "hERG_Inhibition") & (reg_df["n_active_neg"] == 0)].sort_values("nested_oof_rae")
    best_hi_method = str(hi_pos_df.iloc[0]["method"])
    hi_oof_nov, hi_te = all_reg_preds["hERG_Inhibition"][best_hi_method]
    print(f"Using {best_hi_method} (RAE={hi_pos_df.iloc[0]['nested_oof_rae']:.4f}) for hERG_Inh_PosLin_Bridge.", flush=True)

    y_tier_nov = herg_tier[novel_mask]
    ht_eq_nov = np.isfinite(y_tier_nov)
    c_names, c_oofs, c_tests = load_butina_classification_zoo(hi_oof_nov, hi_te, y_tier_nov, ht_eq_nov, fold_nov, novel_mask)
    for nm, op in zip(c_names, c_oofs, strict=True):
        yt = y_tier_nov[ht_eq_nov].astype(int)
        print(
            f"  [CLF BASE {nm:26s}] Novel-LL={log_loss(yt, op[ht_eq_nov], labels=[0,1,2]):.4f} | "
            f"Novel-MCC(argmax)={matthews_corrcoef(yt, np.argmax(op[ht_eq_nov], axis=1)):.4f}",
            flush=True,
        )

    clf_df, clf_pmap, clf_wmap = benchmark_classification_ensembles(c_names, c_oofs, c_tests, y_tier_nov, ht_eq_nov, fold_nov)
    clf_df.to_csv(_THIS_DIR / "simple_ensembles_herg.csv", index=False)
    print("\n=== TRACK 2 hERG_Tier SIMPLE PROBABILITY ENSEMBLES (BUTINA Tc>=0.35 NOVEL CV) ===", flush=True)
    print(clf_df.to_string(index=False), flush=True)

    best_t2_row = clf_df.iloc[0]
    best_t2_method = str(best_t2_row["method"])
    best_t2_mcc = float(best_t2_row["nested_mcc_best"])
    print(f"\n>>> BEST STRICTLY POSITIVE TRACK 2 ENSEMBLE (BUTINA): {best_t2_method} (MCC = {best_t2_mcc:.4f}) <<<", flush=True)

    # ── Export Winning OOF (novel rows), Weights, Weight-Shift Audit & Submissions
    oof_out = pd.DataFrame({ID_COL: tr.iloc[nov_idx][ID_COL].values, SMILES_COL: tr.iloc[nov_idx][SMILES_COL].values})
    adme_test: dict[str, np.ndarray] = {}
    win_weights: dict[str, dict] = {}
    for tgt in ALL_REG_TARGETS:
        oof_t, te_t = all_reg_preds[tgt][best_t1_method]
        oof_out[tgt] = oof_t
        win_weights[tgt] = all_reg_weights[tgt][best_t1_method]
        if tgt in SUBMISSION_REGRESSION_TARGETS:
            lo, hi = ASSAY_BOUNDS[tgt]
            te_c = np.clip(te_t, lo, hi) if tgt in CENSORED_TARGETS else te_t
            adme_test[tgt] = np.power(10.0, te_c) if tgt in LOG10_TARGETS else te_c

    ht_oof_pred, ht_te_pred, ht_oof_probs, _ = clf_pmap[best_t2_method]
    oof_out["hERG_Tier"] = ht_oof_pred
    for c in range(3):
        oof_out[f"hERG_Tier_p{c}"] = ht_oof_probs[:, c]
    win_weights["hERG_Tier"] = clf_wmap[best_t2_method]

    oof_out.to_csv(_THIS_DIR / "oof_predictions.csv", index=False)
    (_THIS_DIR / "winning_positive_weights.json").write_text(
        json.dumps(
            {
                "best_track1_method": best_t1_method,
                "best_track2_method": best_t2_method,
                "best_herg_inh_bridge_method": best_hi_method,
                "weights": win_weights,
            },
            indent=2,
        )
    )

    # Evaluate via official src.metrics.evaluate_oof on the novel out-of-cluster split!
    y_eval_nov = y_eval.iloc[nov_idx].reset_index(drop=True)
    butina_splits_local = [
        {
            "train": np.where(fold_nov != k)[0].tolist(),
            "val": [],
            "test": np.where(fold_nov == k)[0].tolist(),
        }
        for k in range(5)
    ]
    metrics_df, _ = evaluate_oof(y_eval_nov, oof_out, butina_splits_local)
    metrics_df.to_csv(_THIS_DIR / "metrics.csv", index=False)
    print("\n=== Official Challenge Metric Evaluation (Butina Tc>=0.35 Novel Out-of-Cluster CV) ===", flush=True)
    print_metrics_summary(metrics_df)

    # Compare Family Weight Shifts: Prior Murcko Scaffold Ensemble vs New Butina Extrapolation Ensemble!
    prev_w_path = _PREV_DIR / "winning_positive_weights.json"
    if prev_w_path.exists():
        prev_w = json.loads(prev_w_path.read_text())["weights"]
        shift_rows = []
        for ep in [*SUBMISSION_REGRESSION_TARGETS, "hERG_Inhibition", "hERG_Tier"]:
            p_ep, b_ep = prev_w.get(ep, {}), win_weights.get(ep, {})
            p_tot = max(sum(max(v, 0.0) for v in p_ep.values()), 1e-9)
            b_tot = max(sum(max(v, 0.0) for v in b_ep.values()), 1e-9)
            fams = sorted({_model_family(k) for k in p_ep} | {_model_family(k) for k in b_ep})
            for f in fams:
                pw = sum(max(v, 0.0) for k, v in p_ep.items() if _model_family(k) == f) / p_tot
                bw = sum(max(v, 0.0) for k, v in b_ep.items() if _model_family(k) == f) / b_tot
                shift_rows.append(
                    {"endpoint": ep, "family": f, "murcko_share": round(pw, 4), "butina_share": round(bw, 4), "delta_share": round(bw - pw, 4)}
                )
        sdf = pd.DataFrame(shift_rows)
        sdf.to_csv(_THIS_DIR / "murcko_vs_butina_weight_shift.csv", index=False)
        print("\n=== Family Weight Shift: Murcko Scaffold -> Butina Tc>=0.35 Extrapolation (Mean across Track 1) ===", flush=True)
        t1_s = sdf[sdf["endpoint"].isin(SUBMISSION_REGRESSION_TARGETS)].groupby("family")[["murcko_share", "butina_share", "delta_share"]].mean()
        print(t1_s.sort_values("butina_share", ascending=False).round(4).to_string(), flush=True)

    adme_path, herg_path = save_and_verify_submissions(_THIS_DIR / "submission", adme_test, ht_te_pred.astype(int))
    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print("\nVerified submissions:")
    for col in SUBMISSION_REGRESSION_TARGETS:
        print(f"  {col:20s}: min={adme_df[col].min():.4f}, med={adme_df[col].median():.4f}, max={adme_df[col].max():.4f}")
    dist = herg_df["hERG_Tier"].value_counts().sort_index().to_dict()
    pct = {k: f"{100 * v / len(herg_df):.1f}%" for k, v in dist.items()}
    print(f"  hERG_Tier dist      : {dist} ({pct})")


if __name__ == "__main__":
    main()
