"""Generate and strictly verify test submissions from the best 5-fold Chemprop ensemble."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier
from src.submission import save_and_verify_submissions

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from descriptors import ensure_descriptors

BEST_MODEL_DIR = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon" / "best"
FOUNDATION_HOME = MODELS_DIR / "foundation"


def predict() -> tuple[Path, Path]:
    cfg_path = BEST_MODEL_DIR / "best_config.json"
    assert cfg_path.exists(), f"Missing best_config.json at {cfg_path}. Run train.py first."
    cfg = json.loads(cfg_path.read_text())

    test_path = RAW_DATA_DIR / "pharebio_test.csv"
    sub_dir = EXP_DIR / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)
    raw_preds_path = sub_dir / "_raw_preds.csv"

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "predict",
        "--test-path",
        str(test_path),
        "--smiles-columns",
        SMILES_COL,
        "--model-paths",
        str(BEST_MODEL_DIR),
        "--num-workers",
        "0",
        "--output",
        str(raw_preds_path),
    ]
    feature_set = cfg.get("feature_set", "none")
    if feature_set != "none":
        _, te_desc = ensure_descriptors(feature_set, n_workers=4)
        cmd.extend(["--descriptors-path", str(te_desc)])

    env = {
        **os.environ,
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "HOME": str(FOUNDATION_HOME),
    }
    subprocess.run(cmd, check=True, env=env)

    preds = pd.read_csv(raw_preds_path)
    adme_preds: dict[str, np.ndarray] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        vals = preds[col].to_numpy(dtype=float)
        if col in LOG10_TARGETS:
            vals = np.power(10.0, vals)
        adme_preds[col] = vals

    t1 = float(cfg.get("herg_t1", 30.0))
    t2 = float(cfg.get("herg_t2", 70.0))
    herg_tiers = derive_herg_tier(preds["hERG_Inhibition"].to_numpy(dtype=float), t1=t1, t2=t2)

    adme_path, herg_path = save_and_verify_submissions(sub_dir, adme_preds, herg_tiers, test_path)

    raw_preds_path.unlink(missing_ok=True)
    raw_preds_path.with_stem(f"{raw_preds_path.stem}_individual").unlink(missing_ok=True)
    print(
        f"Predicted using {cfg['trial_id']} (feature_set={feature_set}, "
        f"herg_thresholds=({t1:.1f}, {t2:.1f}))"
    )
    return adme_path, herg_path


if __name__ == "__main__":
    predict()
