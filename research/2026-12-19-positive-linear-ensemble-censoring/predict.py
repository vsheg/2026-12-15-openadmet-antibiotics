"""Reproducible submission inference entrypoint for the winning strictly positive linear ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from data_utils import ASSAY_BOUNDS, CENSORED_TARGETS, load_aligned_datasets
from eval_simple_ensembles import (
    benchmark_classification_ensembles,
    benchmark_regression_ensembles,
    load_classification_zoo,
    load_regression_zoo,
)

from src.config import LOG10_TARGETS, SUBMISSION_REGRESSION_TARGETS
from src.submission import save_and_verify_submissions


def main() -> None:
    w_path = _THIS_DIR / "winning_positive_weights.json"
    if not w_path.exists():
        msg = f"Missing {w_path}; run eval_simple_ensembles.py first."
        raise FileNotFoundError(msg)

    wdata = json.loads(w_path.read_text())
    best_t1 = str(wdata["best_track1_method"])
    best_t2 = str(wdata["best_track2_method"])
    print(f"Reproducing verified submissions for Track 1={best_t1}, Track 2={best_t2}")

    data = load_aligned_datasets()
    fold_id, censor, herg_tier = data["fold_id"], data["censor"], data["herg_tier"]

    adme_test: dict[str, np.ndarray] = {}
    hi_oof, hi_te = None, None
    for tgt in ["hERG_Inhibition", *SUBMISSION_REGRESSION_TARGETS]:
        cd = censor[tgt]
        names, X_oof, X_test = load_regression_zoo(tgt, censor)
        _, pmap, _ = benchmark_regression_ensembles(tgt, names, X_oof, X_test, cd["y"], cd["eq"], fold_id)
        if tgt == "hERG_Inhibition":
            hi_oof, hi_te = pmap["15c_PosLinear_L1_Intercept_All"]
        else:
            _, te_pred = pmap[best_t1]
            lo, hi = ASSAY_BOUNDS[tgt]
            te_pred = np.clip(te_pred, lo, hi) if tgt in CENSORED_TARGETS else te_pred
            adme_test[tgt] = np.power(10.0, te_pred) if tgt in LOG10_TARGETS else te_pred

    assert hi_oof is not None and hi_te is not None
    ht_eq = np.isfinite(herg_tier)
    c_names, c_oofs, c_tests = load_classification_zoo(hi_oof, hi_te, herg_tier, ht_eq, fold_id)
    _, clf_pmap, _ = benchmark_classification_ensembles(c_names, c_oofs, c_tests, herg_tier, ht_eq, fold_id)
    _, ht_te_pred, _, _ = clf_pmap[best_t2]

    adme_path, herg_path = save_and_verify_submissions(_THIS_DIR / "submission", adme_test, ht_te_pred.astype(int))
    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print(f"Verified {adme_path.name} ({len(adme_df)} rows) & {herg_path.name} ({len(herg_df)} rows).")


if __name__ == "__main__":
    main()
