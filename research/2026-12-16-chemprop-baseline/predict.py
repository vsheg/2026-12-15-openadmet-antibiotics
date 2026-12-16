import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier

EXP_DIR = Path(__file__).resolve().parent
EXPERIMENT_NAME = "chemprop_baseline"
ADME_SUBMISSION_COLS = [SMILES_COL, ID_COL, *SUBMISSION_REGRESSION_TARGETS]
HERG_SUBMISSION_COLS = [SMILES_COL, ID_COL, "hERG_Tier"]


def predict() -> tuple[Path, Path]:
    model_dir = MODELS_DIR / EXPERIMENT_NAME
    test_path = RAW_DATA_DIR / "pharebio_test.csv"
    sub_dir = EXP_DIR / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)
    raw_preds_path = sub_dir / "_raw_preds.csv"
    adme_path = sub_dir / "adme_rptec.csv"
    herg_path = sub_dir / "herg.csv"

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "predict",
        "--test-path",
        str(test_path),
        "--smiles-columns",
        SMILES_COL,
        "--model-paths",
        str(model_dir),
        "--output",
        str(raw_preds_path),
    ]
    env = {**os.environ, "MPLCONFIGDIR": "/tmp/matplotlib"}
    subprocess.run(cmd, check=True, env=env)

    preds = pd.read_csv(raw_preds_path)
    for col in LOG10_TARGETS:
        preds[col] = np.power(10.0, preds[col])
    preds["PPB_fu"] = preds["PPB_fu"].clip(1e-6, 1.0)
    preds["hERG_Tier"] = derive_herg_tier(preds["hERG_Inhibition"].to_numpy()).astype(int)

    adme_df = preds[ADME_SUBMISSION_COLS]
    herg_df = preds[HERG_SUBMISSION_COLS]
    adme_df.to_csv(adme_path, index=False)
    herg_df.to_csv(herg_path, index=False)

    raw_preds_path.unlink(missing_ok=True)
    raw_preds_path.with_stem(f"{raw_preds_path.stem}_individual").unlink(missing_ok=True)
    print(f"Saved {adme_path} ({len(adme_df)} rows)")
    print(f"Saved {herg_path} ({len(herg_df)} rows)")
    return adme_path, herg_path


if __name__ == "__main__":
    predict()
