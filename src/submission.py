from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    RAW_DATA_DIR,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)

ADME_COLS = [SMILES_COL, ID_COL, *SUBMISSION_REGRESSION_TARGETS]
HERG_COLS = [SMILES_COL, ID_COL, "hERG_Tier"]


def save_and_verify_submissions(
    sub_dir: Path,
    adme_preds: dict[str, np.ndarray] | pd.DataFrame,
    herg_tiers: np.ndarray | pd.Series,
    test_csv: Path = RAW_DATA_DIR / "pharebio_test.csv",
) -> tuple[Path, Path]:
    """Export and strictly verify Track 1 (ADME & RPTEC) and Track 2 (hERG) CSVs per AGENTS.md."""
    test_df = pd.read_csv(test_csv)[[SMILES_COL, ID_COL]].copy()
    n = len(test_df)
    assert n == 2789, f"Expected 2789 test rows, got {n}"

    adme_df = test_df.copy()
    for col in SUBMISSION_REGRESSION_TARGETS:
        vals = np.asarray(adme_preds[col], dtype=float)
        assert len(vals) == n, f"Length mismatch for {col}: {len(vals)} vs {n}"
        if col == "PPB_fu":
            vals = np.clip(vals, 1e-6, 1.0)
        elif col in LOG10_TARGETS:
            vals = np.maximum(vals, 1e-6)
        adme_df[col] = vals

    herg_df = test_df.copy()
    tiers = np.asarray(herg_tiers, dtype=int)
    assert len(tiers) == n, f"Length mismatch for hERG_Tier: {len(tiers)} vs {n}"
    herg_df["hERG_Tier"] = tiers

    # Strict validation checks
    adme_df = adme_df[ADME_COLS]
    herg_df = herg_df[HERG_COLS]
    assert adme_df.isna().sum().sum() == 0, "NaNs found in ADME submission!"
    assert herg_df.isna().sum().sum() == 0, "NaNs found in hERG submission!"
    assert np.isfinite(adme_df[SUBMISSION_REGRESSION_TARGETS].to_numpy()).all(), "Inf in ADME!"
    for col in LOG10_TARGETS:
        assert (adme_df[col] > 0).all(), f"Non-positive values in {col}!"
    assert set(herg_df["hERG_Tier"].unique()).issubset({0, 1, 2}), "Invalid hERG_Tier labels!"

    sub_dir.mkdir(parents=True, exist_ok=True)
    adme_path = sub_dir / "adme_rptec.csv"
    herg_path = sub_dir / "herg.csv"
    adme_df.to_csv(adme_path, index=False)
    herg_df.to_csv(herg_path, index=False)
    print(
        f"Verified & saved {adme_path} ({len(adme_df)} rows) and {herg_path} ({len(herg_df)} rows)"
    )
    return adme_path, herg_path
