"""Exact nested 5-fold Murcko scaffold CV ablation of censoring-aware models in the winning positive linear ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from data_utils import ASSAY_BOUNDS, CENSORED_TARGETS, compute_rae, load_aligned_datasets
from eval_simple_ensembles import load_regression_zoo, solve_l1_simplex

from src.config import SUBMISSION_REGRESSION_TARGETS


def _is_censor_model(name: str) -> bool:
    tokens = ("_C2", "_C5", "_C6a", "_C6b", "_C1", "_C3", "_C4", "Tobit", "Bounded_MAE", "Hurdle")
    return any(t in name for t in tokens)


def _eval_subset(
    tgt: str,
    names: list[str],
    X_oof: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
    keep_mask: list[bool],
) -> float:
    cols = [i for i, k in enumerate(keep_mask) if k]
    X = X_oof[:, cols]
    lo, hi = ASSAY_BOUNDS.get(tgt, (-1e9, 1e9))
    nested = np.zeros(len(y_all), dtype=np.float64)
    for k in range(5):
        tr_m = (fold_id != k) & eq_m
        va_all = fold_id == k
        raes = np.array([compute_rae(y_all[tr_m], X[tr_m, j]) for j in range(X.shape[1])])
        idx = np.argsort(raes)[: min(12, X.shape[1])]
        w, b = solve_l1_simplex(X[tr_m][:, idx], y_all[tr_m], w_min=0.0, l2_shrink=0.02, allow_intercept=True)
        pred = X[va_all][:, idx] @ w + b
        nested[va_all] = np.clip(pred, lo, hi) if tgt in CENSORED_TARGETS else pred
    return compute_rae(y_all[eq_m], nested[eq_m])


def main() -> None:
    data = load_aligned_datasets()
    fold_id, censor = data["fold_id"], data["censor"]

    per_ep: dict[str, dict[str, float]] = {}
    with_list, without_list = [], []
    for tgt in SUBMISSION_REGRESSION_TARGETS:
        cd = censor[tgt]
        names, X_oof, _ = load_regression_zoo(tgt, censor)
        r_with = _eval_subset(tgt, names, X_oof, cd["y"], cd["eq"], fold_id, [True] * len(names))
        r_without = _eval_subset(tgt, names, X_oof, cd["y"], cd["eq"], fold_id, [not _is_censor_model(n) for n in names])
        per_ep[tgt] = {
            "without_censoring": round(r_without, 5),
            "with_censoring": round(r_with, 5),
            "delta": round(r_with - r_without, 5),
        }
        with_list.append(r_with)
        without_list.append(r_without)
        print(f"  {tgt:20s}: without={r_without:.4f} -> with={r_with:.4f} (delta={r_with - r_without:+.4f})")

    out = {
        "without_censoring_marae": round(float(np.mean(without_list)), 5),
        "with_censoring_marae": round(float(np.mean(with_list)), 5),
        "delta_marae": round(float(np.mean(with_list) - np.mean(without_list)), 5),
        "per_endpoint": per_ep,
    }
    (_THIS_DIR / "censoring_ablation.json").write_text(json.dumps(out, indent=2))
    print(f"Macro MA-RAE: without={out['without_censoring_marae']:.4f} -> with={out['with_censoring_marae']:.4f} (delta={out['delta_marae']:+.4f})")


if __name__ == "__main__":
    main()
