import numpy as np
import pandas as pd
from datasets import load_dataset

from src.config import (
    HF_DATASET_REPO,
    LOG10_TARGETS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
)


def download_dataset() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for config_name, suffix in [(None, ""), ("raw", "_raw")]:
        ds = (
            load_dataset(HF_DATASET_REPO, config_name)
            if config_name
            else load_dataset(HF_DATASET_REPO)
        )
        for split, table in ds.items():
            path = RAW_DATA_DIR / f"pharebio_{split}{suffix}.csv"
            df = table.to_pandas()
            df.to_csv(path, index=False)
            print(f"Saved {path} ({len(df)} rows, {len(df.columns)} cols)")


def prepare_dataset():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    out = df[[SMILES_COL, *REGRESSION_TARGETS]].copy()
    for col in LOG10_TARGETS:
        out[col] = np.log10(out[col])
    out_path = PROCESSED_DATA_DIR / "train_multitask.csv"
    out.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    download_dataset()
    path = prepare_dataset()
    print(f"Prepared {path}")
