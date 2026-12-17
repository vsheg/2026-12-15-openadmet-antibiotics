"""Direct inference from saved AutoGluon MultilabelPredictor (with SAND + DrugCLIP featurizers) on raw SMILES."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import custom_models  # noqa: F401 - required to unpickle custom AbstractModels
import numpy as np
import pandas as pd
import protein_featurizers  # noqa: F401 - required to unpickle SAND/DrugCLIP FeatureGenerators

import src.ag_featurizers  # noqa: F401 - required to unpickle base FeatureGenerators
from src.ag_multilabel import MultilabelPredictor
from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.submission import save_and_verify_submissions

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "protein_similarity_sand_drugclip"


def predict() -> tuple[Path, Path]:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[[SMILES_COL]]
    preds = MultilabelPredictor.load(MODEL_DIR).predict(test_df)

    adme_preds = {
        col: np.power(10.0, preds[col].to_numpy(dtype=float))
        if col in LOG10_TARGETS
        else preds[col].to_numpy(dtype=float)
        for col in SUBMISSION_REGRESSION_TARGETS
    }
    herg_tiers = preds["hERG_Tier"].to_numpy(dtype=int)

    adme_path, herg_path = save_and_verify_submissions(
        EXP_DIR / "submission", adme_preds, herg_tiers
    )
    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print("\nVerified submissions:")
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
