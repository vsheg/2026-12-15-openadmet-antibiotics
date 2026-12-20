"""Reproducible submission inference entrypoint for the Butina Tc>=0.35 cluster-disjoint positive linear ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
_PREV_DIR = ROOT / "research" / "2026-12-19-positive-linear-ensemble-censoring"
for _p in (str(ROOT), str(_PREV_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import ASSAY_BOUNDS, CENSORED_TARGETS, load_aligned_datasets
from eval_butina_ensemble import load_butina_classification_zoo, load_butina_regression_zoo
from eval_simple_ensembles import (
    benchmark_classification_ensembles,
    benchmark_regression_ensembles,
)

from src.config import LOG10_TARGETS, SUBMISSION_REGRESSION_TARGETS
from src.submission import save_and_verify_submissions

SPLIT_JSON = ROOT / "data" / "processed" / "butina_tc35_novel_5fold_splits.json"


def main() -> None:
    w_path = _THIS_DIR / "winning_positive_weights.json"
    if not w_path.exists():
        msg = f"Missing {w_path}; run eval_butina_ensemble.py first."
        raise FileNotFoundError(msg)

    wdata = json.loads(w_path.read_text())
    best_t1 = str(wdata["best_track1_method"])
    best_t2 = str(wdata["best_track2_method"])
    best_hi = str(wdata["best_herg_inh_bridge_method"])
    print(f"Reproducing verified Butina submissions: T1={best_t1}, T2={best_t2}, Bridge={best_hi}")

    data = load_aligned_datasets()
    censor, herg_tier = data["censor"], data["herg_tier"]
    sp = json.loads(SPLIT_JSON.read_text())
    fold_full = np.array(sp["fold_id"], dtype=int)
    novel_mask = fold_full >= 0
    fold_nov = fold_full[novel_mask]

    adme_test: dict[str, np.ndarray] = {}
    hi_oof_nov, hi_te = None, None
    for tgt in ["hERG_Inhibition", *SUBMISSION_REGRESSION_TARGETS]:
        cd = censor[tgt]
        names, X_oof, X_test = load_butina_regression_zoo(tgt, novel_mask)
        _, pmap, _ = benchmark_regression_ensembles(tgt, names, X_oof, X_test, cd["y"][novel_mask], cd["eq"][novel_mask], fold_nov)
        if tgt == "hERG_Inhibition":
            hi_oof_nov, hi_te = pmap[best_hi]
        else:
            _, te_pred = pmap[best_t1]
            lo, hi = ASSAY_BOUNDS[tgt]
            te_c = np.clip(te_pred, lo, hi) if tgt in CENSORED_TARGETS else te_pred
            adme_test[tgt] = np.power(10.0, te_c) if tgt in LOG10_TARGETS else te_c

    assert hi_oof_nov is not None and hi_te is not None
    y_tier_nov = herg_tier[novel_mask]
    ht_eq_nov = np.isfinite(y_tier_nov)
    c_names, c_oofs, c_tests = load_butina_classification_zoo(hi_oof_nov, hi_te, y_tier_nov, ht_eq_nov, fold_nov, novel_mask)
    _, clf_pmap, _ = benchmark_classification_ensembles(c_names, c_oofs, c_tests, y_tier_nov, ht_eq_nov, fold_nov)
    _, ht_te_pred, _, _ = clf_pmap[best_t2]

    adme_path, herg_path = save_and_verify_submissions(_THIS_DIR / "submission", adme_test, ht_te_pred.astype(int))
    print(f"Verified {adme_path.name} ({len(pd.read_csv(adme_path))} rows) & {herg_path.name} ({len(pd.read_csv(herg_path))} rows).")


if __name__ == "__main__":
    main()
