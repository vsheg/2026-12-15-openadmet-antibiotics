"""Ablations and HPO for Chemprop (MAE + RDKit2D + CheMeleon) on frozen 5-fold scaffold CV."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary
from src.resources import wait_for_resources
from src.splits import SPLITS_PATH, load_splits

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from descriptors import ensure_descriptors

EXPERIMENT_MODEL_DIR = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon"
BEST_MODEL_DIR = EXPERIMENT_MODEL_DIR / "best"
FOUNDATION_HOME = MODELS_DIR / "foundation"
HPO_RESULTS_PATH = EXP_DIR / "hpo_results.csv"


@dataclass
class TrialConfig:
    trial_id: str
    from_foundation: str | None = None
    feature_set: str = "none"
    loss_function: str = "mae"
    ffn_hidden_dim: int = 300
    ffn_num_layers: int = 1
    dropout: float = 0.0
    batch_norm: bool = False
    max_lr: float = 1e-3
    init_lr: float | None = None
    final_lr: float | None = None
    batch_size: int = 64
    epochs: int = 40
    patience: int = 12
    warmup_epochs: int = 2
    no_descriptor_scaling: bool = False
    seed: int = 42


def _chemprop_env() -> dict[str, str]:
    return {
        **os.environ,
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "HOME": str(FOUNDATION_HOME),
    }


def _load_ground_truth() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DATA_DIR / "train_multitask.csv")
    raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    assert (df[SMILES_COL].to_numpy() == raw[SMILES_COL].to_numpy()).all(), (
        "SMILES mismatch between train_multitask.csv and pharebio_train.csv"
    )
    df["hERG_Tier"] = raw["hERG_Tier"]
    return df


def _fit_herg_thresholds(y_true_tier: np.ndarray, y_pred_inh: np.ndarray) -> tuple[float, float]:
    """Grid-search (t1, t2) maximizing 3-class MCC."""
    best_mcc = -2.0
    best_pair = (30.0, 70.0)
    t1_grid = np.arange(18.0, 44.0, 1.0)
    t2_grid = np.arange(48.0, 82.0, 1.0)
    for t1 in t1_grid:
        for t2 in t2_grid:
            if t2 <= t1 + 5.0:
                continue
            preds = derive_herg_tier(y_pred_inh, float(t1), float(t2))
            mcc = float(matthews_corrcoef(y_true_tier, preds))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(t1), float(t2))
    return best_pair


def evaluate_nested_herg_thresholds(
    y_true_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> dict[str, float | list[list[float]]]:
    """Nested 5-fold CV for hERG_Tier MCC thresholds to verify generalization."""
    y_true = y_true_df["hERG_Tier"].to_numpy()
    y_pred_inh = oof_df["hERG_Inhibition"].to_numpy()
    valid = np.isfinite(y_true) & np.isfinite(y_pred_inh)

    fixed_preds = derive_herg_tier(y_pred_inh[valid], 30.0, 70.0)
    fixed_mcc = float(matthews_corrcoef(y_true[valid].astype(int), fixed_preds))

    nested_preds = np.full(len(y_true_df), -1, dtype=int)
    fold_thresholds: list[list[float]] = []
    all_idx = np.arange(len(y_true_df))
    for s in splits:
        te_idx = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(len(y_true_df), dtype=bool)
        tr_mask[te_idx] = False
        fit_mask = tr_mask & valid
        t1, t2 = _fit_herg_thresholds(y_true[fit_mask].astype(int), y_pred_inh[fit_mask])
        fold_thresholds.append([t1, t2])
        nested_preds[te_idx] = derive_herg_tier(y_pred_inh[te_idx], t1, t2)

    nested_mcc = float(matthews_corrcoef(y_true[valid].astype(int), nested_preds[valid]))
    full_t1, full_t2 = _fit_herg_thresholds(y_true[valid].astype(int), y_pred_inh[valid])
    mean_t1 = float(np.mean([p[0] for p in fold_thresholds]))
    mean_t2 = float(np.mean([p[1] for p in fold_thresholds]))
    _ = all_idx
    return {
        "fixed_mcc": fixed_mcc,
        "nested_cv_mcc": nested_mcc,
        "full_oof_t1": full_t1,
        "full_oof_t2": full_t2,
        "mean_fold_t1": mean_t1,
        "mean_fold_t2": mean_t2,
        "fold_thresholds": fold_thresholds,
    }


def _assemble_oof(
    tmp_dir: Path,
    y_true_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> pd.DataFrame:
    oof_df = pd.DataFrame(index=np.arange(len(y_true_df)))
    oof_df[SMILES_COL] = y_true_df[SMILES_COL].to_numpy()
    for col in REGRESSION_TARGETS:
        oof_df[col] = np.nan

    for k, s in enumerate(splits):
        pred_path = tmp_dir / f"replicate_{k}" / "model_0" / "test_predictions.csv"
        assert pred_path.exists(), f"Missing predictions file: {pred_path}"
        fp = pd.read_csv(pred_path)
        te_idx = np.asarray(s["test"], dtype=int)
        assert len(fp) == len(te_idx), f"Fold {k} length mismatch: {len(fp)} vs {len(te_idx)}"
        assert (
            fp[SMILES_COL].to_numpy() == y_true_df.iloc[te_idx][SMILES_COL].to_numpy()
        ).all(), f"Fold {k} SMILES alignment mismatch!"
        for col in REGRESSION_TARGETS:
            vals = fp[col].to_numpy(dtype=float)
            assert np.isfinite(vals).all(), f"Non-finite OOF predictions in fold {k} col {col}"
            oof_df.loc[te_idx, col] = vals

    oof_df["hERG_Tier"] = derive_herg_tier(oof_df["hERG_Inhibition"].to_numpy())
    return oof_df


def _current_best_ma_rae() -> float:
    cfg_path = BEST_MODEL_DIR / "best_config.json"
    if not cfg_path.exists():
        return float("inf")
    return float(json.loads(cfg_path.read_text()).get("oof_ma_rae", float("inf")))


def _promote_best(
    tmp_dir: Path,
    cfg: TrialConfig,
    oof_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    headline: dict[str, float],
    herg_info: dict[str, float | list[list[float]]],
    n_folds: int,
) -> None:
    if BEST_MODEL_DIR.exists():
        shutil.rmtree(BEST_MODEL_DIR)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for k in range(n_folds):
        src_pt = tmp_dir / f"replicate_{k}" / "model_0" / "best.pt"
        dst_pt = BEST_MODEL_DIR / f"fold_{k}" / "best.pt"
        dst_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_pt, dst_pt)

    use_tuned = float(herg_info["nested_cv_mcc"]) > float(herg_info["fixed_mcc"]) + 1e-4
    herg_t1 = float(herg_info["mean_fold_t1"]) if use_tuned else 30.0
    herg_t2 = float(herg_info["mean_fold_t2"]) if use_tuned else 70.0

    best_meta = {
        **asdict(cfg),
        "oof_ma_rae": headline["oof_ma_rae"],
        "oof_herg_mcc_fixed": headline["oof_herg_mcc"],
        "oof_herg_mcc_nested": float(herg_info["nested_cv_mcc"]),
        "use_tuned_herg_thresholds": use_tuned,
        "herg_t1": herg_t1,
        "herg_t2": herg_t2,
        "herg_threshold_analysis": herg_info,
    }
    (BEST_MODEL_DIR / "best_config.json").write_text(json.dumps(best_meta, indent=2))
    oof_df.to_csv(EXP_DIR / "oof_predictions.csv", index=False)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)
    print(
        f"*** Promoted {cfg.trial_id} to {BEST_MODEL_DIR} (OOF MA-RAE={headline['oof_ma_rae']:.4f}) ***"
    )


def run_trial(cfg: TrialConfig) -> dict:
    """Execute one 5-fold scaffold CV trial, score full OOF, update best, clean up temp files."""
    y_true_df = _load_ground_truth()
    splits = load_splits(SPLITS_PATH)

    res = wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=80.0)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"\n[{ts}] Starting {cfg.trial_id} | "
        f"CPU={res['cpu_pct']:.1f}% RAM={res['ram_pct']:.1f}% "
        f"GPU_VRAM={res['gpu_vram_used_gb']:.2f}/{res['gpu_vram_total_gb']:.1f}GB "
        f"({res['gpu_vram_pct']:.1f}%) GPU_Util={res['gpu_util_pct']:.0f}%"
    )

    tmp_dir = EXPERIMENT_MODEL_DIR / f"_tmp_{cfg.trial_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    init_lr = cfg.init_lr if cfg.init_lr is not None else cfg.max_lr / 10.0
    final_lr = cfg.final_lr if cfg.final_lr is not None else cfg.max_lr / 10.0

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "train",
        "--data-path",
        str(PROCESSED_DATA_DIR / "train_multitask.csv"),
        "--smiles-columns",
        SMILES_COL,
        "--target-columns",
        *REGRESSION_TARGETS,
        "--task-type",
        "regression",
        "--loss-function",
        cfg.loss_function,
        "--metrics",
        "mae",
        "rmse",
        "r2",
        "--splits-file",
        str(SPLITS_PATH),
        "--num-workers",
        "0",
        "--ffn-hidden-dim",
        str(cfg.ffn_hidden_dim),
        "--ffn-num-layers",
        str(cfg.ffn_num_layers),
        "--dropout",
        str(cfg.dropout),
        "--max-lr",
        str(cfg.max_lr),
        "--init-lr",
        str(init_lr),
        "--final-lr",
        str(final_lr),
        "--warmup-epochs",
        str(cfg.warmup_epochs),
        "--batch-size",
        str(cfg.batch_size),
        "--epochs",
        str(cfg.epochs),
        "--patience",
        str(cfg.patience),
        "--data-seed",
        str(cfg.seed),
        "--pytorch-seed",
        str(cfg.seed),
        "--remove-checkpoints",
        "--output-dir",
        str(tmp_dir),
    ]

    if cfg.from_foundation is not None:
        cmd.extend(["--from-foundation", cfg.from_foundation])
    if cfg.batch_norm:
        cmd.append("--batch-norm")
    if cfg.feature_set != "none":
        tr_desc, _ = ensure_descriptors(cfg.feature_set, n_workers=4)
        cmd.extend(["--descriptors-path", str(tr_desc)])
        if cfg.no_descriptor_scaling:
            cmd.append("--no-descriptor-scaling")

    t0 = time.monotonic()
    try:
        subprocess.run(cmd, check=True, env=_chemprop_env())
        elapsed_s = time.monotonic() - t0

        oof_df = _assemble_oof(tmp_dir, y_true_df, splits)
        metrics_df, headline = evaluate_oof(y_true_df, oof_df, splits)
        herg_info = evaluate_nested_herg_thresholds(y_true_df, oof_df, splits)
        print_metrics_summary(metrics_df)
        print(
            f"hERG_Tier MCC: fixed(30/70)={herg_info['fixed_mcc']:.4f} | "
            f"nested-CV={herg_info['nested_cv_mcc']:.4f} "
            f"(mean thresholds {herg_info['mean_fold_t1']:.1f}/{herg_info['mean_fold_t2']:.1f}) | "
            f"elapsed={elapsed_s:.1f}s"
        )

        oof_rows = metrics_df[metrics_df["fold"] == "oof"].set_index("target")
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **asdict(cfg),
            "elapsed_s": round(elapsed_s, 1),
            "oof_ma_rae": round(headline["oof_ma_rae"], 5),
            "oof_herg_mcc_fixed": round(headline["oof_herg_mcc"], 5),
            "oof_herg_mcc_nested": round(float(herg_info["nested_cv_mcc"]), 5),
            "herg_t1_mean": round(float(herg_info["mean_fold_t1"]), 2),
            "herg_t2_mean": round(float(herg_info["mean_fold_t2"]), 2),
            "gpu_vram_start_gb": round(res["gpu_vram_used_gb"], 2),
            "ram_start_pct": round(res["ram_pct"], 1),
        }
        for col in [*SUBMISSION_REGRESSION_TARGETS, "hERG_Inhibition"]:
            row[f"rae_{col}"] = round(float(oof_rows.loc[col, "rae"]), 5)

        prev_best = _current_best_ma_rae()
        if headline["oof_ma_rae"] < prev_best:
            _promote_best(tmp_dir, cfg, oof_df, metrics_df, headline, herg_info, len(splits))

        # Append / update hpo_results.csv
        if HPO_RESULTS_PATH.exists():
            hist = pd.read_csv(HPO_RESULTS_PATH)
            hist = hist[hist["trial_id"] != cfg.trial_id]
            hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
        else:
            hist = pd.DataFrame([row])
        hist.to_csv(HPO_RESULTS_PATH, index=False)
        return row
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


# Ordered registry of ablations (t01-t04) and HPO trials (t05-t10)
TRIALS: dict[str, TrialConfig] = {
    # --- Core Ablations on exact frozen 5-fold scaffold CV ---
    "t01_dmpnn_mae": TrialConfig(
        trial_id="t01_dmpnn_mae",
        from_foundation=None,
        feature_set="none",
        ffn_hidden_dim=300,
        ffn_num_layers=1,
        dropout=0.0,
        max_lr=1e-3,
        batch_size=64,
        epochs=40,
        patience=12,
    ),
    "t02_dmpnn_mae_rdkit2d": TrialConfig(
        trial_id="t02_dmpnn_mae_rdkit2d",
        from_foundation=None,
        feature_set="v1_rdkit_2d_normalized",
        ffn_hidden_dim=300,
        ffn_num_layers=1,
        dropout=0.0,
        max_lr=1e-3,
        batch_size=64,
        epochs=40,
        patience=12,
    ),
    "t03_chemeleon_mae_rdkit2d": TrialConfig(
        trial_id="t03_chemeleon_mae_rdkit2d",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        ffn_hidden_dim=300,
        ffn_num_layers=1,
        dropout=0.0,
        max_lr=1e-3,
        batch_size=64,
        epochs=40,
        patience=12,
    ),
    "t04_chemeleon_mae": TrialConfig(
        trial_id="t04_chemeleon_mae",
        from_foundation="CheMeleon",
        feature_set="none",
        ffn_hidden_dim=300,
        ffn_num_layers=1,
        dropout=0.0,
        max_lr=1e-3,
        batch_size=64,
        epochs=40,
        patience=12,
    ),
    # --- HPO Wave 1 (t05-t07): Regularized CheMeleon + lower LR + wider FFN + feature comparison ---
    "t05_chemeleon_rdkit2d_lr3e4_drop02_ffn512x2": TrialConfig(
        trial_id="t05_chemeleon_rdkit2d_lr3e4_drop02_ffn512x2",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        ffn_hidden_dim=512,
        ffn_num_layers=2,
        dropout=0.2,
        batch_norm=True,
        max_lr=3e-4,
        init_lr=3e-5,
        final_lr=1e-5,
        warmup_epochs=3,
        batch_size=64,
        epochs=50,
        patience=12,
    ),
    "t06_chemeleon_rdkit2d_lr5e4_drop03_ffn1024x2_bs32": TrialConfig(
        trial_id="t06_chemeleon_rdkit2d_lr5e4_drop03_ffn1024x2_bs32",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        ffn_hidden_dim=1024,
        ffn_num_layers=2,
        dropout=0.3,
        batch_norm=True,
        max_lr=5e-4,
        init_lr=5e-5,
        final_lr=2e-5,
        warmup_epochs=3,
        batch_size=32,
        epochs=50,
        patience=12,
    ),
    "t07_chemeleon_rdkit2d_morgan_lr3e4_drop02_ffn512x2": TrialConfig(
        trial_id="t07_chemeleon_rdkit2d_morgan_lr3e4_drop02_ffn512x2",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_norm_morgan_count",
        ffn_hidden_dim=512,
        ffn_num_layers=2,
        dropout=0.2,
        batch_norm=True,
        max_lr=3e-4,
        init_lr=3e-5,
        final_lr=1e-5,
        warmup_epochs=3,
        batch_size=64,
        epochs=50,
        patience=12,
    ),
    # --- HPO Wave 2 (t08-t09): Fix StandardScaler 67-sigma blowup + drop BatchNorm on CheMeleon ---
    "t08_chemeleon_rdkit2d_noscale_drop01_ffn512x2_lr5e4": TrialConfig(
        trial_id="t08_chemeleon_rdkit2d_noscale_drop01_ffn512x2_lr5e4",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        no_descriptor_scaling=True,
        ffn_hidden_dim=512,
        ffn_num_layers=2,
        dropout=0.1,
        batch_norm=False,
        max_lr=5e-4,
        init_lr=5e-5,
        final_lr=2e-5,
        warmup_epochs=3,
        batch_size=64,
        epochs=50,
        patience=12,
    ),
    "t09_chemeleon_rdkit2d_noscale_drop02_ffn512x1_lr1e3_bs128": TrialConfig(
        trial_id="t09_chemeleon_rdkit2d_noscale_drop02_ffn512x1_lr1e3_bs128",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        no_descriptor_scaling=True,
        ffn_hidden_dim=512,
        ffn_num_layers=1,
        dropout=0.2,
        batch_norm=False,
        max_lr=1e-3,
        init_lr=1e-4,
        final_lr=5e-5,
        warmup_epochs=3,
        batch_size=128,
        epochs=50,
        patience=12,
    ),
    # --- HPO Final Round (t10): Precision polish around t08 sweet spot ---
    "t10_chemeleon_rdkit2d_noscale_drop02_ffn1024x2_lr3e4_bs32": TrialConfig(
        trial_id="t10_chemeleon_rdkit2d_noscale_drop02_ffn1024x2_lr3e4_bs32",
        from_foundation="CheMeleon",
        feature_set="v1_rdkit_2d_normalized",
        no_descriptor_scaling=True,
        ffn_hidden_dim=1024,
        ffn_num_layers=2,
        dropout=0.2,
        batch_norm=False,
        max_lr=3e-4,
        init_lr=3e-5,
        final_lr=1e-5,
        warmup_epochs=4,
        batch_size=32,
        epochs=50,
        patience=12,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chemprop MAE + RDKit2D + CheMeleon trials.")
    parser.add_argument(
        "--trials",
        nargs="+",
        default=list(TRIALS.keys()),
        help="Trial IDs to run from TRIALS registry.",
    )
    args = parser.parse_args()
    _ = PROJ_ROOT

    for tid in args.trials:
        if tid not in TRIALS:
            raise ValueError(f"Unknown trial_id '{tid}'. Available: {list(TRIALS.keys())}")
        run_trial(TRIALS[tid])


if __name__ == "__main__":
    main()
