import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
)
from src.dataset import prepare_dataset
from src.metrics import (
    derive_herg_tier,
    herg_tier_metrics,
    print_metrics_summary,
    regression_metrics,
)

EXP_DIR = Path(__file__).resolve().parent
EXPERIMENT_NAME = "chemprop_baseline"


def evaluate_experiment(model_dir: Path) -> pd.DataFrame:
    rows = []
    for rep_dir in sorted(model_dir.glob("replicate_*")):
        preds_path = rep_dir / "model_0" / "test_predictions.csv"
        truth_path = rep_dir / "test.csv"
        if not (preds_path.exists() and truth_path.exists()):
            continue

        y_pred_df = pd.read_csv(preds_path)
        y_true_df = pd.read_csv(truth_path)
        fold = rep_dir.name

        for col in REGRESSION_TARGETS:
            mask = y_true_df[col].notna() & y_pred_df[col].notna()
            yt = y_true_df.loc[mask, col].to_numpy()
            yp = y_pred_df.loc[mask, col].to_numpy()
            rows.append({"fold": fold, **regression_metrics(yt, yp, col)})

        mask = y_true_df["hERG_Inhibition"].notna() & y_pred_df["hERG_Inhibition"].notna()
        yt_cls = derive_herg_tier(y_true_df.loc[mask, "hERG_Inhibition"].to_numpy())
        yp_cls = derive_herg_tier(y_pred_df.loc[mask, "hERG_Inhibition"].to_numpy())
        rows.append({"fold": fold, **herg_tier_metrics(yt_cls, yp_cls)})

    return pd.DataFrame(rows)


def train(
    epochs: int = 30,
    patience: int = 10,
    batch_size: int = 64,
    num_replicates: int = 5,
    seed: int = 42,
) -> Path:
    data_path = PROCESSED_DATA_DIR / "train_multitask.csv"
    if not data_path.exists():
        data_path = prepare_dataset()

    output_dir = MODELS_DIR / EXPERIMENT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "train",
        "--data-path",
        str(data_path),
        "--smiles-columns",
        SMILES_COL,
        "--target-columns",
        *REGRESSION_TARGETS,
        "--task-type",
        "regression",
        "--metrics",
        "mae",
        "rmse",
        "r2",
        "--show-individual-scores",
        "--split",
        "SCAFFOLD_BALANCED",
        "--split-sizes",
        "0.8",
        "0.1",
        "0.1",
        "--num-replicates",
        str(num_replicates),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--batch-size",
        str(batch_size),
        "--data-seed",
        str(seed),
        "--pytorch-seed",
        str(seed),
        "--save-data-splits",
        "--output-dir",
        str(output_dir),
    ]
    env = {**os.environ, "MPLCONFIGDIR": "/tmp/matplotlib"}
    subprocess.run(cmd, check=True, env=env)

    metrics = evaluate_experiment(output_dir)
    if not metrics.empty:
        metrics_path = EXP_DIR / "metrics.csv"
        metrics.to_csv(metrics_path, index=False)
        print_metrics_summary(metrics)
        print(f"Saved per-fold metrics -> {metrics_path}")

    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline multitask Chemprop model.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-replicates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(**vars(args))
