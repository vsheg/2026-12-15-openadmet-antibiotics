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

from src.config import LOG10_TARGETS, REGRESSION_TARGETS, SUBMISSION_REGRESSION_TARGETS


def derive_herg_tier(inhibition: np.ndarray, t1: float = 30.0, t2: float = 70.0) -> np.ndarray:
    return np.where(inhibition < t1, 0, np.where(inhibition < t2, 1, 2)).astype(int)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target: str) -> dict:
    rae = float(np.abs(y_true - y_pred).sum() / np.abs(y_true - y_true.mean()).sum())
    return {
        "target": target,
        "scale": "log10" if target in LOG10_TARGETS else "linear",
        "n": len(y_true),
        "rae": rae,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


def herg_tier_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "target": "hERG_Tier",
        "scale": "3-class",
        "n": len(y_true),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def evaluate_oof(
    y_true_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    splits: list[dict[str, list[int]]] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate full non-overlapping OOF predictions (plus optional per-fold breakdown).

    Expects log10-transformed values in both y_true_df and oof_df for LOG10_TARGETS.
    """
    rows: list[dict] = []

    def _eval_subset(label: str, idx: np.ndarray) -> None:
        yt_sub = y_true_df.iloc[idx]
        yp_sub = oof_df.iloc[idx]
        for col in REGRESSION_TARGETS:
            if col not in yp_sub.columns:
                continue
            mask = yt_sub[col].notna() & yp_sub[col].notna()
            if mask.sum() == 0:
                continue
            rows.append(
                {
                    "fold": label,
                    **regression_metrics(
                        yt_sub.loc[mask, col].to_numpy(),
                        yp_sub.loc[mask, col].to_numpy(),
                        col,
                    ),
                }
            )
        if "hERG_Tier" in yp_sub.columns and "hERG_Tier" in yt_sub.columns:
            mask = yt_sub["hERG_Tier"].notna() & yp_sub["hERG_Tier"].notna()
            if mask.sum() > 0:
                rows.append(
                    {
                        "fold": label,
                        **herg_tier_metrics(
                            yt_sub.loc[mask, "hERG_Tier"].astype(int).to_numpy(),
                            yp_sub.loc[mask, "hERG_Tier"].astype(int).to_numpy(),
                        ),
                    }
                )

    _eval_subset("oof", np.arange(len(y_true_df)))
    if splits is not None:
        for k, s in enumerate(splits):
            _eval_subset(f"fold_{k}", np.asarray(s["test"]))

    df = pd.DataFrame(rows)
    oof_rows = df[df["fold"] == "oof"]
    reg_oof = oof_rows[oof_rows["target"].isin(SUBMISSION_REGRESSION_TARGETS)]
    herg_oof = oof_rows[oof_rows["target"] == "hERG_Tier"]
    headline = {
        "oof_ma_rae": float(reg_oof["rae"].mean()) if len(reg_oof) else np.nan,
        "oof_herg_mcc": float(herg_oof["mcc"].iloc[0]) if len(herg_oof) else np.nan,
    }
    return df, headline


def print_metrics_summary(metrics: pd.DataFrame) -> None:
    if "oof" in set(metrics["fold"]):
        oof = metrics[metrics["fold"] == "oof"].set_index(["target", "scale"])
        folds = metrics[metrics["fold"] != "oof"]
        print("\n=== Full OOF Validation Metrics ===")
        print(oof.drop(columns=["fold"]).round(4).to_string())
        ma_rae_oof = oof.loc[
            oof.index.get_level_values(0).isin(SUBMISSION_REGRESSION_TARGETS), "rae"
        ].mean()
        fold_ma_rae = (
            folds[folds["target"].isin(SUBMISSION_REGRESSION_TARGETS)]
            .groupby("fold")["rae"]
            .mean()
        )
        herg_oof = oof.loc[oof.index.get_level_values(0) == "hERG_Tier", "mcc"]
        fold_mcc = folds[folds["target"] == "hERG_Tier"]["mcc"]
        if pd.notna(ma_rae_oof):
            std_s = (
                f" (fold mean {fold_ma_rae.mean():.4f} ± {fold_ma_rae.std():.4f})"
                if len(fold_ma_rae)
                else ""
            )
            print(f"\nTrack 1 (ADME & RPTEC) OOF MA-RAE: {ma_rae_oof:.4f}{std_s}")
        if len(herg_oof):
            std_s = (
                f" (fold mean {fold_mcc.mean():.4f} ± {fold_mcc.std():.4f})"
                if len(fold_mcc)
                else ""
            )
            print(f"Track 2 (hERG_Tier)    OOF MCC:    {herg_oof.iloc[0]:.4f}{std_s}")
        return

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
