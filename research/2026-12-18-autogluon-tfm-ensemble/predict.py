"""Direct inference from saved AutoGluon TFM + GNINA/Uni-Mol2/DrugCLIP MultilabelPredictor."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)

# Configure offline workspace caches before importing AutoGluon / TFMs
_EXT_ROOT = (MODELS_DIR / "external").resolve()
os.environ["HF_HOME"] = str(_EXT_ROOT / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_EXT_ROOT / "hf_cache" / "hub")
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(_EXT_ROOT / "tabpfn_cache")
os.environ["XDG_CACHE_HOME"] = str(_EXT_ROOT / "xdg_cache")
os.environ["TABICL_CACHE_DIR"] = str(_EXT_ROOT / "xdg_cache" / "tabicl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["HOME"] = "/tmp"

import numpy as np
import pandas as pd

_EXP_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    "2026-12-18-gnina-docking-poses-ensemble",
    "2026-12-16-protein-similarity-sand-drugclip",
    "2026-12-17-unimol2-1b",
    "2026-12-17-autogluon-scaffold-cv-5h",
):
    _p = str(_EXP_ROOT / _sub)
    if _p not in sys.path:
        sys.path.append(_p)

import custom_models  # noqa: F401
import docking_featurizers  # noqa: F401
import protein_featurizers  # noqa: F401
import unimol2_featurizer  # noqa: F401
import unimol2_mlp_model  # noqa: F401

import src.ag_featurizers  # noqa: F401
from src.ag_multilabel import MultilabelPredictor
from src.submission import save_and_verify_submissions

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "autogluon_tfm_ensemble"


def predict() -> tuple[Path, Path]:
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
