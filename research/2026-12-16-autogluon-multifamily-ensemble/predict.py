"""Export and verify Track 1 and Track 2 submissions from the trained AutoGluon ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LOG10_TARGETS, MODELS_DIR, SUBMISSION_REGRESSION_TARGETS
from src.submission import save_and_verify_submissions

EXP_DIR = Path(__file__).resolve().parent
BEST_DIR = MODELS_DIR / "autogluon_multifamily_ensemble/best"


def predict() -> tuple[Path, Path]:
    z = np.load(BEST_DIR / "final_test_preds.npz")
    adme_preds: dict[str, np.ndarray] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        vals = z[f"reg__{col}"].astype(np.float64)
        adme_preds[col] = np.power(10.0, vals) if col in LOG10_TARGETS else vals

    herg_tiers = z["herg_tier"].astype(int)
    adme_path, herg_path = save_and_verify_submissions(
        EXP_DIR / "submission", adme_preds, herg_tiers
    )

    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print("\nTest submission medians:")
    for col in SUBMISSION_REGRESSION_TARGETS:
        print(
            f"  {col:20s}: min={adme_df[col].min():.4f}, med={adme_df[col].median():.4f}, max={adme_df[col].max():.4f}"
        )
    dist = herg_df["hERG_Tier"].value_counts().sort_index().to_dict()
    pct = {k: f"{100 * v / len(herg_df):.1f}%" for k, v in dist.items()}
    print(f"  hERG_Tier dist      : {dist} ({pct})")
    return adme_path, herg_path


if __name__ == "__main__":
    predict()
