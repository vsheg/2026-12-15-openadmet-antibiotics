import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import LOG10_TARGETS, SUBMISSION_REGRESSION_TARGETS


def derive_herg_tier(inhibition: np.ndarray) -> np.ndarray:
    return np.where(inhibition < 30.0, 0, np.where(inhibition < 70.0, 1, 2))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target: str) -> dict:
    rae = float(np.abs(y_true - y_pred).sum() / np.abs(y_true - y_true.mean()).sum())
    return {
        "target": target,
        "scale": "log10" if target in LOG10_TARGETS else "linear",
        "n": len(y_true),
        "rae": rae,
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "spearman": spearmanr(y_true, y_pred).statistic,
    }


def herg_tier_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "target": "hERG_Tier",
        "scale": "3-class",
        "n": len(y_true),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def print_metrics_summary(metrics: pd.DataFrame) -> None:
    summary = metrics.groupby(["target", "scale"], dropna=False).mean(numeric_only=True)
    ma_rae = (
        metrics[metrics["target"].isin(SUBMISSION_REGRESSION_TARGETS)]
        .groupby("fold")["rae"]
        .mean()
    )
    herg_mcc = metrics[metrics["target"] == "hERG_Tier"]["mcc"]
    print("\n=== Mean Validation Metrics ===")
    print(summary.round(4).to_string())
    print(f"\nTrack 1 (ADME & RPTEC) MA-RAE: {ma_rae.mean():.4f} ± {ma_rae.std():.4f}")
    print(f"Track 2 (hERG_Tier)    MCC:    {herg_mcc.mean():.4f} ± {herg_mcc.std():.4f}")
