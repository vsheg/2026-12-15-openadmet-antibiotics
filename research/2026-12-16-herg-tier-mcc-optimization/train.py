"""Systematic 4-strategy Track 2 (hERG_Tier) MCC optimization on frozen 5-fold scaffold CV.

Strategies evaluated with strictly nested-CV (4-in / 1-out) post-processing:
  A. Direct 3-class classification: Chemprop v2 multiclass (GPU, CE vs multiclass-mcc + CheMeleon)
     + LightGBM & CatBoost multiclass (10 Optuna HPO rounds each) + probability calibration + multipliers.
  B. Ordinal binary classification: P(y >= 30%) and P(y >= 70%) with LightGBM & CatBoost
     (10 Optuna HPO rounds each) + nested-CV cumulative threshold / expected-tier / multiplier decoding.
  C. Regression on hERG_Inhibition (L1/MAE + Huber) with LightGBM & CatBoost (10 Optuna HPO rounds each)
     + shrinkage/calibration diagnosis + nested-CV (t1, t2) thresholds.
  D. Multi-head / multi-family fusion combining Strategies A, B, and C via nested-CV convex blending
     and L2 stacking, comparing unconstrained vs prior-regularized MCC decoding.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

from src.config import ID_COL, MODELS_DIR, RAW_DATA_DIR, SMILES_COL
from src.features import load_or_build_features
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary, regression_metrics
from src.resources import wait_for_resources
from src.splits import SPLITS_PATH, load_splits

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from postproc import (
    TRAIN_PRIOR,
    apply_ordinal_thresholds,
    compute_diagnostics,
    nested_cv_calibrate_probs,
    nested_cv_multipliers,
    nested_cv_ordinal_thresholds,
    nested_cv_prob_blend,
    nested_cv_quantile_matched_regression,
    nested_cv_regression_to_probs,
    nested_cv_scalar_thresholds,
    nested_cv_stacking_meta,
    ordinal_to_3class_probs,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_DIR = MODELS_DIR / "herg_tier_mcc_optimization"
FOUNDATION_HOME = MODELS_DIR / "foundation"
SHARED_DESC_DIR = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon" / "descriptors"
STAGE_CACHE_DIR = MODEL_DIR / "stage_cache"
HPO_RESULTS_PATH = EXP_DIR / "hpo_results.csv"
JOURNAL_LOG_PATH = EXP_DIR / "journal_entries.txt"

N_THREADS = 6
SEED = 42


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_journal(line: str) -> None:
    entry = f"- {_ts()} {line}"
    print(entry, flush=True)
    with JOURNAL_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(entry + "\n")


def append_hpo_rows(rows: list[dict]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if HPO_RESULTS_PATH.exists():
        old = pd.read_csv(HPO_RESULTS_PATH)
        key_cols = ["study", "trial_id"]
        old_keys = set(zip(old["study"], old["trial_id"]))
        new_keys = set(zip(new_df["study"], new_df["trial_id"]))
        keep = [k not in new_keys for k in zip(old["study"], old["trial_id"])]
        _ = old_keys
        out = pd.concat([old.loc[keep], new_df], ignore_index=True)
        _ = key_cols
    else:
        out = new_df
    out.to_csv(HPO_RESULTS_PATH, index=False)


def load_data() -> tuple[
    pd.DataFrame, pd.DataFrame, list[dict[str, list[int]]], dict[str, np.ndarray]
]:
    train_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    splits = load_splits(SPLITS_PATH)
    feats = load_or_build_features()
    return train_df, test_df, splits, feats


def build_tabular_matrix(feats: dict[str, np.ndarray], morgan_type: str, split: str) -> np.ndarray:
    prefix = "train" if split == "train" else "test"
    fp = feats[f"{prefix}_morgan_cnt"] if morgan_type == "cnt" else feats[f"{prefix}_morgan_bin"]
    return np.hstack([fp, feats[f"{prefix}_maccs"], feats[f"{prefix}_rdkit2d"]]).astype(np.float32)


def _get_chemprop_descriptors(feature_set: str) -> tuple[Path, Path]:
    """Return (train_npz, test_npz) descriptor paths for Chemprop."""
    if feature_set in ("v1_rdkit_2d_normalized", "v1_rdkit_2d_norm_morgan_count"):
        tr_p = SHARED_DESC_DIR / f"train_{feature_set}.npz"
        te_p = SHARED_DESC_DIR / f"test_{feature_set}.npz"
        if tr_p.exists() and te_p.exists():
            return tr_p, te_p
    # Self-contained fallback: signed-log1p RDKit2D from cached src.features
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tr_p = MODEL_DIR / "train_rdkit2d_log1p.npz"
    te_p = MODEL_DIR / "test_rdkit2d_log1p.npz"
    if not (tr_p.exists() and te_p.exists()):
        feats = load_or_build_features()
        for arr, dst in [(feats["train_rdkit2d"], tr_p), (feats["test_rdkit2d"], te_p)]:
            x = np.sign(arr) * np.log1p(np.abs(arr))
            np.savez(dst, x.astype(np.float32))
    return tr_p, te_p


def _parse_chemprop_probs(df: pd.DataFrame, col: str = "hERG_Tier_prob") -> np.ndarray | None:
    arr = np.array([[float(x) for x in str(s).split(",")] for s in df[col]], dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == 3, f"Unexpected prob shape {arr.shape}"
    if not np.isfinite(arr).all():
        return None
    row_sums = arr.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        return None
    return arr / row_sums


def _chemprop_env() -> dict[str, str]:
    return {
        **os.environ,
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "HOME": str(FOUNDATION_HOME),
        "OMP_NUM_THREADS": str(N_THREADS),
    }


def predict_chemprop_test(
    ckpt_dir: Path,
    feature_set: str,
    test_csv: Path = RAW_DATA_DIR / "pharebio_test.csv",
) -> np.ndarray:
    """Run Chemprop v2 predict across all 5 fold checkpoints and return averaged (N_test, 3) probs."""
    model_paths = sorted(ckpt_dir.glob("fold_*/best.pt"))
    assert len(model_paths) == 5, (
        f"Expected 5 fold checkpoints in {ckpt_dir}, found {len(model_paths)}"
    )
    tmp_out = MODEL_DIR / "_tmp_cp_test_preds.csv"
    if tmp_out.exists():
        tmp_out.unlink()

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "predict",
        "--test-path",
        str(test_csv),
        "--smiles-columns",
        SMILES_COL,
        "--model-paths",
        *[str(p) for p in model_paths],
        "--preds-path",
        str(tmp_out),
        "--batch-size",
        "128",
        "--num-workers",
        "0",
    ]
    if feature_set != "none":
        _, te_desc = _get_chemprop_descriptors(feature_set)
        cmd.extend(["--descriptors-path", str(te_desc)])

    subprocess.run(
        cmd, check=True, env=_chemprop_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    pred_df = pd.read_csv(tmp_out)
    probs = _parse_chemprop_probs(pred_df)
    assert probs is not None, "Non-finite Chemprop test probabilities!"
    tmp_out.unlink(missing_ok=True)
    tmp_out.with_stem(f"{tmp_out.stem}_individual").unlink(missing_ok=True)
    return probs


# ============================================================================
# STAGE 1: Strategy A1 — Chemprop v2 Multiclass (10 structured GPU HPO rounds)
# ============================================================================


@dataclass
class ChempropTrial:
    trial_id: str
    from_foundation: str | None = None
    feature_set: str = "none"
    loss_function: str = "ce"
    class_weight: str = "none"  # "none" | "sqrt_balanced"
    ffn_hidden_dim: int = 300
    ffn_num_layers: int = 1
    dropout: float = 0.1
    batch_norm: bool = False
    max_lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 25
    patience: int = 7
    warmup_epochs: int = 2
    grad_clip: float | None = None
    seed: int = 42


def _prepare_chemprop_csv(train_df: pd.DataFrame) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({SMILES_COL: train_df[SMILES_COL], "hERG_Tier": train_df["hERG_Tier"]})
    # Sqrt-balanced per-sample weights for optional weighted CE trial (finite=1.0 on NaN targets)
    valid = out["hERG_Tier"].notna()
    counts = out.loc[valid, "hERG_Tier"].astype(int).value_counts().to_dict()
    n_tot = float(valid.sum())
    cw_map = {c: np.sqrt(n_tot / (3.0 * counts[c])) for c in (0, 1, 2)}
    mean_w = float(np.mean([cw_map[int(c)] for c in out.loc[valid, "hERG_Tier"]]))
    cw_map = {c: v / mean_w for c, v in cw_map.items()}
    out["weight"] = [cw_map[int(v)] if pd.notna(v) else 1.0 for v in out["hERG_Tier"]]
    csv_path = MODEL_DIR / "herg_multiclass_train.csv"
    out.to_csv(csv_path, index=False)
    return csv_path


def run_stage_chemprop(
    train_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> dict:
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = _prepare_chemprop_csv(train_df)
    y_tier = train_df["hERG_Tier"].to_numpy()
    valid = np.isfinite(y_tier)
    y_valid = y_tier[valid].astype(int)

    trials: list[ChempropTrial] = [
        ChempropTrial(
            "cp_r01_dmpnn_ce", None, "none", "ce", "none", 300, 1, 0.10, False, 1e-3, 64, 25, 7
        ),
        ChempropTrial(
            "cp_r02_dmpnn_mcc",
            None,
            "none",
            "multiclass-mcc",
            "none",
            300,
            1,
            0.10,
            False,
            1e-3,
            64,
            10,
            4,
        ),
        ChempropTrial(
            "cp_r03_chemeleon_ce",
            "CheMeleon",
            "none",
            "ce",
            "none",
            300,
            1,
            0.10,
            False,
            1e-3,
            64,
            25,
            7,
        ),
        ChempropTrial(
            "cp_r04_chemeleon_ce_rdkit2d",
            "CheMeleon",
            "v1_rdkit_2d_normalized",
            "ce",
            "none",
            300,
            1,
            0.10,
            False,
            1e-3,
            64,
            25,
            7,
        ),
        ChempropTrial(
            "cp_r05_chemeleon_mcc_rdkit2d",
            "CheMeleon",
            "v1_rdkit_2d_normalized",
            "multiclass-mcc",
            "none",
            300,
            1,
            0.10,
            False,
            1e-3,
            64,
            10,
            4,
            2,
            1.0,
        ),
        ChempropTrial(
            "cp_r06_chemeleon_ce_rdkit2d_cw",
            "CheMeleon",
            "v1_rdkit_2d_normalized",
            "ce",
            "sqrt_balanced",
            300,
            1,
            0.15,
            False,
            1e-3,
            64,
            25,
            7,
        ),
        ChempropTrial(
            "cp_r07_chemeleon_ce_rdkit2d_deep",
            "CheMeleon",
            "v1_rdkit_2d_normalized",
            "ce",
            "none",
            512,
            2,
            0.20,
            True,
            5e-4,
            64,
            25,
            7,
        ),
        ChempropTrial(
            "cp_r08_chemeleon_ce_rdkit2d_lr3e4",
            "CheMeleon",
            "v1_rdkit_2d_normalized",
            "ce",
            "none",
            300,
            2,
            0.25,
            True,
            3e-4,
            32,
            25,
            7,
        ),
        ChempropTrial(
            "cp_r09_chemeleon_ce_rdkit2d_mc",
            "CheMeleon",
            "v1_rdkit_2d_norm_morgan_count",
            "ce",
            "none",
            512,
            2,
            0.25,
            True,
            5e-4,
            64,
            25,
            7,
        ),
    ]

    best_mcc = -1.0
    best_cfg: ChempropTrial | None = None
    best_oof_probs: np.ndarray | None = None
    best_ckpt_dir = MODEL_DIR / "chemprop_best"

    def _run_one(cfg: ChempropTrial) -> tuple[np.ndarray | None, float, float, float, float, Path]:
        wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=80.0)
        tmp_dir = MODEL_DIR / f"_tmp_{cfg.trial_id}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        chemprop_bin = Path(sys.executable).parent / "chemprop"
        cmd = [
            str(chemprop_bin),
            "train",
            "--data-path",
            str(csv_path),
            "--smiles-columns",
            SMILES_COL,
            "--target-columns",
            "hERG_Tier",
            "--task-type",
            "multiclass",
            "--multiclass-num-classes",
            "3",
            "--loss-function",
            cfg.loss_function,
            "--metrics",
            "multiclass-mcc",
            "--splits-file",
            str(SPLITS_PATH),
            "--ffn-hidden-dim",
            str(cfg.ffn_hidden_dim),
            "--ffn-num-layers",
            str(cfg.ffn_num_layers),
            "--dropout",
            str(cfg.dropout),
            "--max-lr",
            str(cfg.max_lr),
            "--init-lr",
            str(cfg.max_lr / 10.0),
            "--final-lr",
            str(cfg.max_lr / 10.0),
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
            "--num-workers",
            "0",
            "--remove-checkpoints",
            "--output-dir",
            str(tmp_dir),
        ]
        if cfg.from_foundation is not None:
            cmd.extend(["--from-foundation", cfg.from_foundation])
        if cfg.batch_norm:
            cmd.append("--batch-norm")
        if cfg.grad_clip is not None:
            cmd.extend(["--grad-clip", str(cfg.grad_clip)])
        if cfg.class_weight == "sqrt_balanced":
            cmd.extend(["--weight-column", "weight"])
        if cfg.feature_set != "none":
            tr_desc, _ = _get_chemprop_descriptors(cfg.feature_set)
            cmd.extend(["--descriptors-path", str(tr_desc)])

        t0 = time.monotonic()
        subprocess.run(
            cmd, check=True, env=_chemprop_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        elapsed = time.monotonic() - t0

        oof_probs = np.zeros((len(train_df), 3), dtype=np.float64)
        for k, s in enumerate(splits):
            pred_csv = tmp_dir / f"replicate_{k}" / "model_0" / "test_predictions.csv"
            fp = pd.read_csv(pred_csv)
            te_idx = np.asarray(s["test"], dtype=int)
            assert (
                fp[SMILES_COL].to_numpy() == train_df.iloc[te_idx][SMILES_COL].to_numpy()
            ).all()
            parsed = _parse_chemprop_probs(fp)
            if parsed is None:
                return None, 0.0, 0.0, float("nan"), elapsed, tmp_dir
            oof_probs[te_idx] = parsed

        raw_mcc = float(matthews_corrcoef(y_valid, np.argmax(oof_probs[valid], axis=1)))
        nested_pred, _, _ = nested_cv_multipliers(y_tier, oof_probs, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid, nested_pred[valid]))
        oof_nll = float(
            log_loss(y_valid, np.clip(oof_probs[valid], 1e-6, 1.0 - 1e-6), labels=[0, 1, 2])
        )
        return oof_probs, raw_mcc, nested_mcc, oof_nll, elapsed, tmp_dir

    all_trials = list(trials)
    for idx in range(len(all_trials) + 1):
        if idx == len(all_trials):
            assert best_cfg is not None
            # Round 10: refined second seed of best Chemprop architecture
            cfg = ChempropTrial(
                trial_id="cp_r10_chemeleon_best_s2",
                from_foundation=best_cfg.from_foundation,
                feature_set=best_cfg.feature_set,
                loss_function="ce",
                class_weight=best_cfg.class_weight,
                ffn_hidden_dim=best_cfg.ffn_hidden_dim,
                ffn_num_layers=best_cfg.ffn_num_layers,
                dropout=min(0.35, best_cfg.dropout + 0.05),
                batch_norm=best_cfg.batch_norm,
                max_lr=round(best_cfg.max_lr * 0.85, 6),
                batch_size=best_cfg.batch_size,
                epochs=35,
                patience=10,
                warmup_epochs=2,
                seed=123,
            )
        else:
            cfg = all_trials[idx]

        oof_probs, raw_mcc, nested_mcc, oof_nll, elapsed, tmp_dir = _run_one(cfg)
        try:
            diverged = oof_probs is None
            if diverged:
                delta_s = "DIVERGED: NaN probs (non-diff argmax / sqrt(0) grad)"
            elif idx == 0:
                delta_s = "anchor, initial best"
            elif nested_mcc > best_mcc:
                delta_s = f"{nested_mcc - best_mcc:+.4f}, new best"
            else:
                delta_s = f"{nested_mcc - best_mcc:+.4f}"

            if not diverged and nested_mcc > best_mcc:
                best_mcc = nested_mcc
                best_cfg = cfg
                best_oof_probs = oof_probs.copy()
                if best_ckpt_dir.exists():
                    shutil.rmtree(best_ckpt_dir)
                best_ckpt_dir.mkdir(parents=True, exist_ok=True)
                for k in range(len(splits)):
                    dst = best_ckpt_dir / f"fold_{k}" / "best.pt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(tmp_dir / f"replicate_{k}" / "model_0" / "best.pt", dst)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        fnd = cfg.from_foundation or "DMPNN"
        desc_short = {
            "none": "none",
            "v1_rdkit_2d_normalized": "rdkit2d",
            "v1_rdkit_2d_norm_morgan_count": "rdkit2d+mc",
        }.get(cfg.feature_set, cfg.feature_set)
        nll_s = "nan" if np.isnan(oof_nll) else f"{oof_nll:.4f}"
        log_journal(
            f"[Chemprop-MC r{idx}] {fnd}, loss={cfg.loss_function}, desc={desc_short}, "
            f"cw={cfg.class_weight}, ffn={cfg.ffn_hidden_dim}x{cfg.ffn_num_layers}, "
            f"drop={cfg.dropout:.2f}, lr={cfg.max_lr:.0e} → OOF MCC {nested_mcc:.4f} "
            f"(raw {raw_mcc:.4f}, nll {nll_s}, {elapsed:.0f}s; {delta_s})"
        )
        append_hpo_rows(
            [
                {
                    "timestamp": _ts(),
                    "study": "chemprop_mc",
                    "trial_id": cfg.trial_id,
                    "oof_mcc_nested": round(nested_mcc, 5),
                    "oof_mcc_raw": round(raw_mcc, 5),
                    "oof_nll": round(oof_nll, 5) if np.isfinite(oof_nll) else np.nan,
                    "elapsed_s": round(elapsed, 1),
                    "params": json.dumps(asdict(cfg)),
                }
            ]
        )

    assert best_cfg is not None and best_oof_probs is not None

    # Predict on test set with winning 5-fold Chemprop checkpoints
    wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=80.0)
    test_probs = predict_chemprop_test(best_ckpt_dir, best_cfg.feature_set)
    meta = {
        "best_cfg": asdict(best_cfg),
        "best_oof_mcc_nested": round(best_mcc, 5),
    }
    (best_ckpt_dir / "best_config.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        STAGE_CACHE_DIR / "chemprop_mc.npz",
        oof_probs=best_oof_probs,
        test_probs=test_probs,
    )
    return {"oof_probs": best_oof_probs, "test_probs": test_probs, "meta": meta}


# ============================================================================
# STAGE 2: Strategy A2 — LightGBM & CatBoost Direct Multiclass (10 rounds each)
# ============================================================================


def _compute_sample_weights(y: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    counts = np.bincount(y.astype(int), minlength=3).astype(np.float64)
    n = float(len(y))
    if mode == "balanced":
        cw = n / (3.0 * np.maximum(counts, 1.0))
    elif mode == "sqrt_balanced":
        cw = np.sqrt(n / (3.0 * np.maximum(counts, 1.0)))
    else:
        raise ValueError(mode)
    w = cw[y.astype(int)]
    return w / np.mean(w)


def _eval_lgb_mc_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_tier: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    oof = np.zeros((len(y_tier), 3), dtype=np.float64)
    test_preds = []
    models = []

    for k, s in enumerate(splits):
        tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
        va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
        te = np.asarray(s["test"], dtype=int)
        sw = _compute_sample_weights(y_tier[tr], params["class_weight"])

        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=2000,
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            subsample_freq=1,
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            n_jobs=N_THREADS,
            random_state=SEED + k,
            verbose=-1,
        )
        clf.fit(
            X[tr],
            y_tier[tr].astype(int),
            sample_weight=sw,
            eval_set=[(X[va], y_tier[va].astype(int))],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof[te] = clf.predict_proba(X[te])
        if X_te is not None:
            test_preds.append(clf.predict_proba(X_te))
        if return_models:
            models.append(clf)

    test_out = np.mean(test_preds, axis=0) if test_preds else None
    return oof, test_out, models


def _eval_cb_mc_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_tier: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    oof = np.zeros((len(y_tier), 3), dtype=np.float64)
    test_preds = []
    models = []
    cw_arg = None if params["class_weight"] == "None" else params["class_weight"]

    for k, s in enumerate(splits):
        tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
        va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
        te = np.asarray(s["test"], dtype=int)

        clf = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1400,
            learning_rate=params["learning_rate"],
            depth=params["depth"],
            rsm=params["rsm"],
            l2_leaf_reg=params["l2_leaf_reg"],
            auto_class_weights=cw_arg,
            thread_count=N_THREADS,
            random_seed=SEED + k,
            early_stopping_rounds=60,
            verbose=False,
        )
        clf.fit(
            X[tr], y_tier[tr].astype(int), eval_set=(X[va], y_tier[va].astype(int)), verbose=False
        )
        oof[te] = clf.predict_proba(X[te])
        if X_te is not None:
            test_preds.append(clf.predict_proba(X_te))
        if return_models:
            models.append(clf)

    test_out = np.mean(test_preds, axis=0) if test_preds else None
    return oof, test_out, models


def run_stage_gbdt_mc(
    train_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    X_tr: dict[str, np.ndarray],
    X_te: dict[str, np.ndarray],
) -> dict:
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    y_tier = train_df["hERG_Tier"].to_numpy()
    valid = np.isfinite(y_tier)
    y_valid = y_tier[valid].astype(int)
    hpo_rows: list[dict] = []

    # --- LightGBM Multiclass (10 Optuna trials) ---
    lgb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    lgb_study.enqueue_trial(
        {
            "morgan_type": "cnt",
            "class_weight": "balanced",
            "num_leaves": 31,
            "learning_rate": 0.03,
            "colsample_bytree": 0.40,
            "subsample": 0.80,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    lgb_study.enqueue_trial(
        {
            "morgan_type": "bin",
            "class_weight": "sqrt_balanced",
            "num_leaves": 35,
            "learning_rate": 0.025,
            "colsample_bytree": 0.35,
            "subsample": 0.80,
            "min_child_samples": 20,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
    )
    lgb_best_mcc = -1.0
    lgb_best_params: dict = {}

    for r in range(10):
        trial = lgb_study.ask()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["none", "sqrt_balanced", "balanced"]
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 80),
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.08, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.20, 0.80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        t0 = time.monotonic()
        oof, _, _ = _eval_lgb_mc_cv(X_tr, y_tier, valid, splits, params)
        elapsed = time.monotonic() - t0
        raw_mcc = float(matthews_corrcoef(y_valid, np.argmax(oof[valid], axis=1)))
        nested_pred, _, _ = nested_cv_multipliers(y_tier, oof, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid, nested_pred[valid]))
        nll = float(log_loss(y_valid, np.clip(oof[valid], 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))
        lgb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - lgb_best_mcc:+.4f}, new best"
                if nested_mcc > lgb_best_mcc
                else f"{nested_mcc - lgb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > lgb_best_mcc:
            lgb_best_mcc = nested_mcc
            lgb_best_params = params
        log_journal(
            f"[LGBM-MC r{r}] fp={params['morgan_type']}, cw={params['class_weight']}, "
            f"leaves={params['num_leaves']}, lr={params['learning_rate']:.3f}, "
            f"col={params['colsample_bytree']:.2f} → OOF MCC {nested_mcc:.4f} "
            f"(raw {raw_mcc:.4f}, nll {nll:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "lgb_mc",
                "trial_id": f"lgb_mc_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(raw_mcc, 5),
                "oof_nll": round(nll, 5),
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    # --- CatBoost Multiclass (10 Optuna trials) ---
    cb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 1)
    )
    cb_study.enqueue_trial(
        {
            "morgan_type": "cnt",
            "class_weight": "None",
            "depth": 6,
            "learning_rate": 0.05,
            "rsm": 0.30,
            "l2_leaf_reg": 3.0,
        }
    )
    cb_study.enqueue_trial(
        {
            "morgan_type": "cnt",
            "class_weight": "SqrtBalanced",
            "depth": 6,
            "learning_rate": 0.05,
            "rsm": 0.30,
            "l2_leaf_reg": 3.0,
        }
    )
    cb_best_mcc = -1.0
    cb_best_params: dict = {}

    for r in range(10):
        trial = cb_study.ask()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["None", "SqrtBalanced", "Balanced"]
            ),
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "rsm": trial.suggest_float("rsm", 0.15, 0.55),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        t0 = time.monotonic()
        oof, _, _ = _eval_cb_mc_cv(X_tr, y_tier, valid, splits, params)
        elapsed = time.monotonic() - t0
        raw_mcc = float(matthews_corrcoef(y_valid, np.argmax(oof[valid], axis=1)))
        nested_pred, _, _ = nested_cv_multipliers(y_tier, oof, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid, nested_pred[valid]))
        nll = float(log_loss(y_valid, np.clip(oof[valid], 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))
        cb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - cb_best_mcc:+.4f}, new best"
                if nested_mcc > cb_best_mcc
                else f"{nested_mcc - cb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > cb_best_mcc:
            cb_best_mcc = nested_mcc
            cb_best_params = params
        log_journal(
            f"[CB-MC r{r}] fp={params['morgan_type']}, cw={params['class_weight']}, "
            f"depth={params['depth']}, lr={params['learning_rate']:.3f}, "
            f"rsm={params['rsm']:.2f}, l2={params['l2_leaf_reg']:.1f} → OOF MCC {nested_mcc:.4f} "
            f"(raw {raw_mcc:.4f}, nll {nll:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "cb_mc",
                "trial_id": f"cb_mc_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(raw_mcc, 5),
                "oof_nll": round(nll, 5),
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    append_hpo_rows(hpo_rows)

    # Refit best models and save fold models + OOF/test probs
    lgb_oof, lgb_test, lgb_models = _eval_lgb_mc_cv(
        X_tr, y_tier, valid, splits, lgb_best_params, X_te, return_models=True
    )
    cb_oof, cb_test, cb_models = _eval_cb_mc_cv(
        X_tr, y_tier, valid, splits, cb_best_params, X_te, return_models=True
    )
    joblib.dump(
        {
            "lgb_params": lgb_best_params,
            "lgb_models": lgb_models,
            "cb_params": cb_best_params,
            "cb_models": cb_models,
        },
        MODEL_DIR / "gbdt_mc_models.joblib",
        compress=3,
    )
    np.savez_compressed(
        STAGE_CACHE_DIR / "gbdt_mc.npz",
        lgb_oof=lgb_oof,
        lgb_test=lgb_test,
        cb_oof=cb_oof,
        cb_test=cb_test,
    )
    return {
        "lgb_oof": lgb_oof,
        "lgb_test": lgb_test,
        "cb_oof": cb_oof,
        "cb_test": cb_test,
    }


# ============================================================================
# STAGE 3: Strategy B — Ordinal Binary Classification (y >= 30%, y >= 70%)
# ============================================================================


def _eval_lgb_ord_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_tier: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    y_ge30 = (y_tier >= 1).astype(int)
    y_ge70 = (y_tier >= 2).astype(int)

    oof_q1 = np.zeros(len(y_tier), dtype=np.float64)
    oof_q2 = np.zeros(len(y_tier), dtype=np.float64)
    te_q1_list, te_q2_list = [], []
    models: dict[str, list] = {"ge30": [], "ge70": []}

    for head_name, y_bin, oof_arr, te_list in [
        ("ge30", y_ge30, oof_q1, te_q1_list),
        ("ge70", y_ge70, oof_q2, te_q2_list),
    ]:
        for k, s in enumerate(splits):
            tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
            va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
            te = np.asarray(s["test"], dtype=int)
            cw = "balanced" if params["class_weight"] == "balanced" else None

            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=2000,
                learning_rate=params["learning_rate"],
                num_leaves=params["num_leaves"],
                min_child_samples=params["min_child_samples"],
                subsample=params["subsample"],
                subsample_freq=1,
                colsample_bytree=params["colsample_bytree"],
                reg_alpha=params["reg_alpha"],
                reg_lambda=params["reg_lambda"],
                class_weight=cw,
                n_jobs=N_THREADS,
                random_state=SEED + k,
                verbose=-1,
            )
            clf.fit(
                X[tr],
                y_bin[tr],
                eval_set=[(X[va], y_bin[va])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_arr[te] = clf.predict_proba(X[te])[:, 1]
            if X_te is not None:
                te_list.append(clf.predict_proba(X_te)[:, 1])
            if return_models:
                models[head_name].append(clf)

    te_q1 = np.mean(te_q1_list, axis=0) if te_q1_list else None
    te_q2 = np.mean(te_q2_list, axis=0) if te_q2_list else None
    return oof_q1, oof_q2, te_q1, te_q2, models


def _eval_cb_ord_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_tier: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    y_ge30 = (y_tier >= 1).astype(int)
    y_ge70 = (y_tier >= 2).astype(int)
    cw_arg = None if params["class_weight"] == "None" else params["class_weight"]

    oof_q1 = np.zeros(len(y_tier), dtype=np.float64)
    oof_q2 = np.zeros(len(y_tier), dtype=np.float64)
    te_q1_list, te_q2_list = [], []
    models: dict[str, list] = {"ge30": [], "ge70": []}

    for head_name, y_bin, oof_arr, te_list in [
        ("ge30", y_ge30, oof_q1, te_q1_list),
        ("ge70", y_ge70, oof_q2, te_q2_list),
    ]:
        for k, s in enumerate(splits):
            tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
            va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
            te = np.asarray(s["test"], dtype=int)

            clf = CatBoostClassifier(
                loss_function="Logloss",
                iterations=1400,
                learning_rate=params["learning_rate"],
                depth=params["depth"],
                rsm=params["rsm"],
                l2_leaf_reg=params["l2_leaf_reg"],
                auto_class_weights=cw_arg,
                thread_count=N_THREADS,
                random_seed=SEED + k,
                early_stopping_rounds=60,
                verbose=False,
            )
            clf.fit(X[tr], y_bin[tr], eval_set=(X[va], y_bin[va]), verbose=False)
            oof_arr[te] = clf.predict_proba(X[te])[:, 1]
            if X_te is not None:
                te_list.append(clf.predict_proba(X_te)[:, 1])
            if return_models:
                models[head_name].append(clf)

    te_q1 = np.mean(te_q1_list, axis=0) if te_q1_list else None
    te_q2 = np.mean(te_q2_list, axis=0) if te_q2_list else None
    return oof_q1, oof_q2, te_q1, te_q2, models


def run_stage_ordinal(
    train_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    X_tr: dict[str, np.ndarray],
    X_te: dict[str, np.ndarray],
) -> dict:
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    y_tier = train_df["hERG_Tier"].to_numpy()
    valid = np.isfinite(y_tier)
    y_valid = y_tier[valid].astype(int)
    hpo_rows: list[dict] = []

    # --- LightGBM Ordinal (10 Optuna trials) ---
    lgb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 2)
    )
    lgb_study.enqueue_trial(
        {
            "morgan_type": "cnt",
            "class_weight": "none",
            "num_leaves": 31,
            "learning_rate": 0.03,
            "colsample_bytree": 0.40,
            "subsample": 0.80,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    lgb_best_mcc = -1.0
    lgb_best_params: dict = {}

    for r in range(10):
        trial = lgb_study.ask()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
            "num_leaves": trial.suggest_int("num_leaves", 15, 80),
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.08, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.20, 0.80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        t0 = time.monotonic()
        q1, q2, _, _, _ = _eval_lgb_ord_cv(X_tr, y_tier, valid, splits, params)
        elapsed = time.monotonic() - t0
        raw_pred = apply_ordinal_thresholds(q1, q2, 0.5, 0.5)
        raw_mcc = float(matthews_corrcoef(y_valid, raw_pred[valid]))
        nested_pred, _, meta = nested_cv_ordinal_thresholds(y_tier, q1, q2, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid, nested_pred[valid]))
        lgb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - lgb_best_mcc:+.4f}, new best"
                if nested_mcc > lgb_best_mcc
                else f"{nested_mcc - lgb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > lgb_best_mcc:
            lgb_best_mcc = nested_mcc
            lgb_best_params = params
        log_journal(
            f"[LGBM-Ord r{r}] fp={params['morgan_type']}, cw={params['class_weight']}, "
            f"leaves={params['num_leaves']}, lr={params['learning_rate']:.3f}, "
            f"col={params['colsample_bytree']:.2f} → OOF MCC {nested_mcc:.4f} "
            f"(p1={meta['p1']:.2f}, p2={meta['p2']:.2f}, raw0.5 {raw_mcc:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "lgb_ord",
                "trial_id": f"lgb_ord_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(raw_mcc, 5),
                "oof_nll": np.nan,
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    # --- CatBoost Ordinal (10 Optuna trials) ---
    cb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 3)
    )
    cb_study.enqueue_trial(
        {
            "morgan_type": "cnt",
            "class_weight": "None",
            "depth": 6,
            "learning_rate": 0.05,
            "rsm": 0.30,
            "l2_leaf_reg": 3.0,
        }
    )
    cb_best_mcc = -1.0
    cb_best_params: dict = {}

    for r in range(10):
        trial = cb_study.ask()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["None", "SqrtBalanced", "Balanced"]
            ),
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "rsm": trial.suggest_float("rsm", 0.15, 0.55),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        t0 = time.monotonic()
        q1, q2, _, _, _ = _eval_cb_ord_cv(X_tr, y_tier, valid, splits, params)
        elapsed = time.monotonic() - t0
        raw_pred = apply_ordinal_thresholds(q1, q2, 0.5, 0.5)
        raw_mcc = float(matthews_corrcoef(y_valid, raw_pred[valid]))
        nested_pred, _, meta = nested_cv_ordinal_thresholds(y_tier, q1, q2, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid, nested_pred[valid]))
        cb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - cb_best_mcc:+.4f}, new best"
                if nested_mcc > cb_best_mcc
                else f"{nested_mcc - cb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > cb_best_mcc:
            cb_best_mcc = nested_mcc
            cb_best_params = params
        log_journal(
            f"[CB-Ord r{r}] fp={params['morgan_type']}, cw={params['class_weight']}, "
            f"depth={params['depth']}, lr={params['learning_rate']:.3f}, "
            f"rsm={params['rsm']:.2f}, l2={params['l2_leaf_reg']:.1f} → OOF MCC {nested_mcc:.4f} "
            f"(p1={meta['p1']:.2f}, p2={meta['p2']:.2f}, raw0.5 {raw_mcc:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "cb_ord",
                "trial_id": f"cb_ord_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(raw_mcc, 5),
                "oof_nll": np.nan,
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    append_hpo_rows(hpo_rows)

    lgb_q1, lgb_q2, lgb_te_q1, lgb_te_q2, lgb_models = _eval_lgb_ord_cv(
        X_tr, y_tier, valid, splits, lgb_best_params, X_te, return_models=True
    )
    cb_q1, cb_q2, cb_te_q1, cb_te_q2, cb_models = _eval_cb_ord_cv(
        X_tr, y_tier, valid, splits, cb_best_params, X_te, return_models=True
    )
    joblib.dump(
        {
            "lgb_params": lgb_best_params,
            "lgb_models": lgb_models,
            "cb_params": cb_best_params,
            "cb_models": cb_models,
        },
        MODEL_DIR / "ordinal_models.joblib",
        compress=3,
    )
    np.savez_compressed(
        STAGE_CACHE_DIR / "ordinal.npz",
        lgb_q1=lgb_q1,
        lgb_q2=lgb_q2,
        lgb_te_q1=lgb_te_q1,
        lgb_te_q2=lgb_te_q2,
        cb_q1=cb_q1,
        cb_q2=cb_q2,
        cb_te_q1=cb_te_q1,
        cb_te_q2=cb_te_q2,
    )
    return {
        "lgb_q1": lgb_q1,
        "lgb_q2": lgb_q2,
        "lgb_te_q1": lgb_te_q1,
        "lgb_te_q2": lgb_te_q2,
        "cb_q1": cb_q1,
        "cb_q2": cb_q2,
        "cb_te_q1": cb_te_q1,
        "cb_te_q2": cb_te_q2,
    }


# ============================================================================
# STAGE 4: Strategy C — Regression (L1/MAE + Huber) + Nested-CV Thresholds
# ============================================================================


def _eval_lgb_reg_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_inh: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    oof = np.zeros(len(y_inh), dtype=np.float64)
    te_preds, models = [], []

    for k, s in enumerate(splits):
        tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
        va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
        te = np.asarray(s["test"], dtype=int)

        extra = {"alpha": params["huber_alpha"]} if params["objective"] == "huber" else {}
        reg = lgb.LGBMRegressor(
            objective=params["objective"],
            n_estimators=2200,
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            subsample_freq=1,
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            n_jobs=N_THREADS,
            random_state=SEED + k,
            verbose=-1,
            **extra,
        )
        reg.fit(
            X[tr],
            y_inh[tr],
            eval_set=[(X[va], y_inh[va])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof[te] = reg.predict(X[te])
        if X_te is not None:
            te_preds.append(reg.predict(X_te))
        if return_models:
            models.append(reg)

    return oof, (np.mean(te_preds, axis=0) if te_preds else None), models


def _eval_cb_reg_cv(
    X_by_morgan: dict[str, np.ndarray],
    y_inh: np.ndarray,
    valid: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    X_test_by_morgan: dict[str, np.ndarray] | None = None,
    return_models: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list]:
    X = X_by_morgan[params["morgan_type"]]
    X_te = X_test_by_morgan[params["morgan_type"]] if X_test_by_morgan is not None else None
    oof = np.zeros(len(y_inh), dtype=np.float64)
    te_preds, models = [], []

    for k, s in enumerate(splits):
        tr = np.asarray([i for i in s["train"] if valid[i]], dtype=int)
        va = np.asarray([i for i in s["val"] if valid[i]], dtype=int)
        te = np.asarray(s["test"], dtype=int)

        reg = CatBoostRegressor(
            loss_function=params["loss_function"],
            iterations=1500,
            learning_rate=params["learning_rate"],
            depth=params["depth"],
            rsm=params["rsm"],
            l2_leaf_reg=params["l2_leaf_reg"],
            thread_count=N_THREADS,
            random_seed=SEED + k,
            early_stopping_rounds=60,
            verbose=False,
        )
        reg.fit(X[tr], y_inh[tr], eval_set=(X[va], y_inh[va]), verbose=False)
        oof[te] = reg.predict(X[te])
        if X_te is not None:
            te_preds.append(reg.predict(X_te))
        if return_models:
            models.append(reg)

    return oof, (np.mean(te_preds, axis=0) if te_preds else None), models


def run_stage_regression(
    train_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    X_tr: dict[str, np.ndarray],
    X_te: dict[str, np.ndarray],
) -> dict:
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    y_inh = train_df["hERG_Inhibition"].to_numpy(dtype=np.float64)
    y_tier = train_df["hERG_Tier"].to_numpy()
    valid = np.isfinite(y_inh) & np.isfinite(y_tier)
    y_valid_tier = y_tier[valid].astype(int)
    hpo_rows: list[dict] = []

    # --- LightGBM Regression (L1 + Huber, 10 Optuna trials) ---
    lgb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 4)
    )
    lgb_study.enqueue_trial(
        {
            "objective": "regression_l1",
            "huber_alpha": 15.0,
            "morgan_type": "cnt",
            "num_leaves": 31,
            "learning_rate": 0.03,
            "colsample_bytree": 0.40,
            "subsample": 0.80,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    lgb_study.enqueue_trial(
        {
            "objective": "huber",
            "huber_alpha": 15.0,
            "morgan_type": "cnt",
            "num_leaves": 31,
            "learning_rate": 0.03,
            "colsample_bytree": 0.40,
            "subsample": 0.80,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )
    lgb_best_mcc = -1.0
    lgb_best_params: dict = {}

    for r in range(10):
        trial = lgb_study.ask()
        params = {
            "objective": trial.suggest_categorical("objective", ["regression_l1", "huber"]),
            "huber_alpha": trial.suggest_float("huber_alpha", 8.0, 30.0),
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "num_leaves": trial.suggest_int("num_leaves", 15, 80),
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.08, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.20, 0.80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        t0 = time.monotonic()
        oof, _, _ = _eval_lgb_reg_cv(X_tr, y_inh, valid, splits, params)
        elapsed = time.monotonic() - t0
        fixed_mcc = float(matthews_corrcoef(y_valid_tier, derive_herg_tier(oof[valid])))
        nested_pred, _, meta = nested_cv_scalar_thresholds(y_tier, oof, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid_tier, nested_pred[valid]))
        rae = regression_metrics(y_inh[valid], oof[valid], "hERG_Inhibition")["rae"]
        lgb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - lgb_best_mcc:+.4f}, new best"
                if nested_mcc > lgb_best_mcc
                else f"{nested_mcc - lgb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > lgb_best_mcc:
            lgb_best_mcc = nested_mcc
            lgb_best_params = params
        loss_lbl = (
            "L1"
            if params["objective"] == "regression_l1"
            else f"Huber({params['huber_alpha']:.0f})"
        )
        log_journal(
            f"[LGBM-Reg r{r}] loss={loss_lbl}, fp={params['morgan_type']}, "
            f"leaves={params['num_leaves']}, lr={params['learning_rate']:.3f} → OOF MCC {nested_mcc:.4f} "
            f"(fixed30/70 {fixed_mcc:.4f}, t1={meta['t1']:.1f}/t2={meta['t2']:.1f}, RAE {rae:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "lgb_reg",
                "trial_id": f"lgb_reg_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(fixed_mcc, 5),
                "oof_nll": round(rae, 5),  # stores RAE for regression studies
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    # --- CatBoost Regression (MAE + Huber, 10 Optuna trials) ---
    cb_study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 5)
    )
    cb_study.enqueue_trial(
        {
            "loss_function": "MAE",
            "morgan_type": "cnt",
            "depth": 6,
            "learning_rate": 0.05,
            "rsm": 0.30,
            "l2_leaf_reg": 3.0,
        }
    )
    cb_study.enqueue_trial(
        {
            "loss_function": "Huber:delta=15.0",
            "morgan_type": "cnt",
            "depth": 6,
            "learning_rate": 0.05,
            "rsm": 0.30,
            "l2_leaf_reg": 3.0,
        }
    )
    cb_best_mcc = -1.0
    cb_best_params: dict = {}

    for r in range(10):
        trial = cb_study.ask()
        params = {
            "loss_function": trial.suggest_categorical(
                "loss_function", ["MAE", "Huber:delta=15.0", "Huber:delta=25.0"]
            ),
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "rsm": trial.suggest_float("rsm", 0.15, 0.55),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        t0 = time.monotonic()
        oof, _, _ = _eval_cb_reg_cv(X_tr, y_inh, valid, splits, params)
        elapsed = time.monotonic() - t0
        fixed_mcc = float(matthews_corrcoef(y_valid_tier, derive_herg_tier(oof[valid])))
        nested_pred, _, meta = nested_cv_scalar_thresholds(y_tier, oof, valid, splits)
        nested_mcc = float(matthews_corrcoef(y_valid_tier, nested_pred[valid]))
        rae = regression_metrics(y_inh[valid], oof[valid], "hERG_Inhibition")["rae"]
        cb_study.tell(trial, nested_mcc)

        delta_s = (
            "anchor, initial best"
            if r == 0
            else (
                f"{nested_mcc - cb_best_mcc:+.4f}, new best"
                if nested_mcc > cb_best_mcc
                else f"{nested_mcc - cb_best_mcc:+.4f}"
            )
        )
        if nested_mcc > cb_best_mcc:
            cb_best_mcc = nested_mcc
            cb_best_params = params
        log_journal(
            f"[CB-Reg r{r}] loss={params['loss_function']}, fp={params['morgan_type']}, "
            f"depth={params['depth']}, lr={params['learning_rate']:.3f}, rsm={params['rsm']:.2f} "
            f"→ OOF MCC {nested_mcc:.4f} (fixed30/70 {fixed_mcc:.4f}, t1={meta['t1']:.1f}/t2={meta['t2']:.1f}, "
            f"RAE {rae:.4f}; {delta_s})"
        )
        hpo_rows.append(
            {
                "timestamp": _ts(),
                "study": "cb_reg",
                "trial_id": f"cb_reg_r{r}",
                "oof_mcc_nested": round(nested_mcc, 5),
                "oof_mcc_raw": round(fixed_mcc, 5),
                "oof_nll": round(rae, 5),
                "elapsed_s": round(elapsed, 1),
                "params": json.dumps(params),
            }
        )

    append_hpo_rows(hpo_rows)

    lgb_oof, lgb_test, lgb_models = _eval_lgb_reg_cv(
        X_tr, y_inh, valid, splits, lgb_best_params, X_te, return_models=True
    )
    cb_oof, cb_test, cb_models = _eval_cb_reg_cv(
        X_tr, y_inh, valid, splits, cb_best_params, X_te, return_models=True
    )
    joblib.dump(
        {
            "lgb_params": lgb_best_params,
            "lgb_models": lgb_models,
            "cb_params": cb_best_params,
            "cb_models": cb_models,
        },
        MODEL_DIR / "regression_models.joblib",
        compress=3,
    )
    np.savez_compressed(
        STAGE_CACHE_DIR / "regression.npz",
        lgb_oof=lgb_oof,
        lgb_test=lgb_test,
        cb_oof=cb_oof,
        cb_test=cb_test,
    )
    return {
        "lgb_oof": lgb_oof,
        "lgb_test": lgb_test,
        "cb_oof": cb_oof,
        "cb_test": cb_test,
    }


# ============================================================================
# STAGE 5: Strategy D — Multi-head / Multi-family Fusion + Full Comparison
# ============================================================================


def _logit_features(prob_list: list[np.ndarray]) -> np.ndarray:
    blocks = []
    for p in prob_list:
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        pc = pc / pc.sum(axis=1, keepdims=True)
        # Centered log-odds (2 independent degrees of freedom + full 3 log-probs)
        blocks.append(np.log(pc))
    return np.hstack(blocks)


def run_stage_fusion(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> None:
    y_tier = train_df["hERG_Tier"].to_numpy()
    y_inh = train_df["hERG_Inhibition"].to_numpy(dtype=np.float64)
    valid = np.isfinite(y_tier) & np.isfinite(y_inh)

    cp_d = np.load(STAGE_CACHE_DIR / "chemprop_mc.npz")
    mc_d = np.load(STAGE_CACHE_DIR / "gbdt_mc.npz")
    ord_d = np.load(STAGE_CACHE_DIR / "ordinal.npz")
    reg_d = np.load(STAGE_CACHE_DIR / "regression.npz")

    cp_oof, cp_test = cp_d["oof_probs"], cp_d["test_probs"]
    lgb_mc_oof, lgb_mc_test = mc_d["lgb_oof"], mc_d["lgb_test"]
    cb_mc_oof, cb_mc_test = mc_d["cb_oof"], mc_d["cb_test"]

    lgb_q1, lgb_q2 = ord_d["lgb_q1"], ord_d["lgb_q2"]
    lgb_te_q1, lgb_te_q2 = ord_d["lgb_te_q1"], ord_d["lgb_te_q2"]
    cb_q1, cb_q2 = ord_d["cb_q1"], ord_d["cb_q2"]
    cb_te_q1, cb_te_q2 = ord_d["cb_te_q1"], ord_d["cb_te_q2"]

    lgb_reg_oof, lgb_reg_test = reg_d["lgb_oof"], reg_d["lgb_test"]
    cb_reg_oof, cb_reg_test = reg_d["cb_oof"], reg_d["cb_test"]
    reg_blend_oof = 0.5 * lgb_reg_oof + 0.5 * cb_reg_oof
    reg_blend_test = 0.5 * lgb_reg_test + 0.5 * cb_reg_test

    rows: list[dict] = []
    strategy_preds: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}

    def record(
        strategy_group: str,
        name: str,
        oof_pred: np.ndarray,
        test_pred: np.ndarray,
        notes: str,
        params: dict | None = None,
        selectable: bool = True,
    ) -> dict:
        diag = compute_diagnostics(y_tier, oof_pred, valid, splits, test_pred)
        row = {"strategy": strategy_group, "variant": name, **diag, "notes": notes}
        rows.append(row)
        if selectable:
            strategy_preds[name] = (oof_pred.copy(), test_pred.copy(), params or {})
        return row

    # ---------------- Strategy A: Direct 3-class Multiclass ----------------
    # Temperature calibration for each multiclass model
    cp_cal_oof, cp_cal_test, cp_tmeta = nested_cv_calibrate_probs(
        y_tier, cp_oof, valid, splits, "temperature", cp_test
    )
    lgb_cal_oof, lgb_cal_test, lgb_tmeta = nested_cv_calibrate_probs(
        y_tier, lgb_mc_oof, valid, splits, "temperature", lgb_mc_test
    )
    cb_cal_oof, cb_cal_test, cb_tmeta = nested_cv_calibrate_probs(
        y_tier, cb_mc_oof, valid, splits, "temperature", cb_mc_test
    )
    # Platt / Isotonic check on Chemprop & LightGBM
    cp_platt_oof, cp_platt_test, _ = nested_cv_calibrate_probs(
        y_tier, cp_oof, valid, splits, "platt", cp_test
    )
    cp_iso_oof, cp_iso_test, _ = nested_cv_calibrate_probs(
        y_tier, cp_oof, valid, splits, "isotonic", cp_test
    )

    record(
        "A_Multiclass",
        "A_chemprop_raw",
        np.argmax(cp_oof, axis=1),
        np.argmax(cp_test, axis=1),
        "Chemprop best raw argmax",
    )
    record(
        "A_Multiclass",
        "A_chemprop_temp_raw",
        np.argmax(cp_cal_oof, axis=1),
        np.argmax(cp_cal_test, axis=1),
        f"Temp-scaled T={cp_tmeta['mean_temperature']:.2f}",
    )
    record(
        "A_Multiclass",
        "A_chemprop_platt_raw",
        np.argmax(cp_platt_oof, axis=1),
        np.argmax(cp_platt_test, axis=1),
        "Platt-calibrated argmax",
    )
    record(
        "A_Multiclass",
        "A_chemprop_iso_raw",
        np.argmax(cp_iso_oof, axis=1),
        np.argmax(cp_iso_test, axis=1),
        "Isotonic-calibrated argmax",
    )

    op, tp, pm = nested_cv_multipliers(y_tier, cp_oof, valid, splits, cp_test)
    record(
        "A_Multiclass",
        "A_chemprop_mult",
        op,
        tp,
        f"Chemprop + nested mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )
    op, tp, pm = nested_cv_multipliers(y_tier, cp_cal_oof, valid, splits, cp_cal_test)
    record(
        "A_Multiclass",
        "A_chemprop_temp_mult",
        op,
        tp,
        f"Temp-cal Chemprop + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    record(
        "A_Multiclass",
        "A_lgb_mc_raw",
        np.argmax(lgb_mc_oof, axis=1),
        np.argmax(lgb_mc_test, axis=1),
        "LGBM multiclass raw argmax",
    )
    op, tp, pm = nested_cv_multipliers(y_tier, lgb_cal_oof, valid, splits, lgb_cal_test)
    record(
        "A_Multiclass",
        "A_lgb_mc_cal_mult",
        op,
        tp,
        f"LGBM temp(T={lgb_tmeta['mean_temperature']:.2f}) + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    record(
        "A_Multiclass",
        "A_cb_mc_raw",
        np.argmax(cb_mc_oof, axis=1),
        np.argmax(cb_mc_test, axis=1),
        "CatBoost multiclass raw argmax",
    )
    op, tp, pm = nested_cv_multipliers(y_tier, cb_cal_oof, valid, splits, cb_cal_test)
    record(
        "A_Multiclass",
        "A_cb_mc_cal_mult",
        op,
        tp,
        f"CB temp(T={cb_tmeta['mean_temperature']:.2f}) + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    gbdt_mc_oof, gbdt_mc_test, gm_meta = nested_cv_prob_blend(
        y_tier,
        [lgb_cal_oof, cb_cal_oof],
        valid,
        splits,
        [lgb_cal_test, cb_cal_test],
        ["lgb_mc", "cb_mc"],
    )
    op, tp, pm = nested_cv_multipliers(y_tier, gbdt_mc_oof, valid, splits, gbdt_mc_test)
    record(
        "A_Multiclass",
        "A_gbdt_mc_blend_mult",
        op,
        tp,
        f"LGB+CB cal blend {gm_meta['weights']} + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    all_mc_oof, all_mc_test, am_meta = nested_cv_prob_blend(
        y_tier,
        [cp_cal_oof, lgb_cal_oof, cb_cal_oof],
        valid,
        splits,
        [cp_cal_test, lgb_cal_test, cb_cal_test],
        ["cp_mc", "lgb_mc", "cb_mc"],
    )
    op, tp, pm = nested_cv_multipliers(y_tier, all_mc_oof, valid, splits, all_mc_test)
    record(
        "A_Multiclass",
        "A_all_mc_blend_mult",
        op,
        tp,
        f"CP+LGB+CB mc blend {am_meta['weights']} + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    # ---------------- Strategy B: Ordinal Binary Classification ----------------
    lgb_ord_p = ordinal_to_3class_probs(lgb_q1, lgb_q2)
    lgb_ord_te_p = ordinal_to_3class_probs(lgb_te_q1, lgb_te_q2)
    cb_ord_p = ordinal_to_3class_probs(cb_q1, cb_q2)
    cb_ord_te_p = ordinal_to_3class_probs(cb_te_q1, cb_te_q2)

    q1_blend = 0.5 * lgb_q1 + 0.5 * cb_q1
    q2_blend = 0.5 * lgb_q2 + 0.5 * cb_q2
    te_q1_blend = 0.5 * lgb_te_q1 + 0.5 * cb_te_q1
    te_q2_blend = 0.5 * lgb_te_q2 + 0.5 * cb_te_q2

    record(
        "B_Ordinal",
        "B_lgb_ord_05",
        apply_ordinal_thresholds(lgb_q1, lgb_q2, 0.5, 0.5),
        apply_ordinal_thresholds(lgb_te_q1, lgb_te_q2, 0.5, 0.5),
        "LGBM ordinal default (0.5, 0.5)",
    )
    op, tp, pm = nested_cv_ordinal_thresholds(
        y_tier, lgb_q1, lgb_q2, valid, splits, lgb_te_q1, lgb_te_q2
    )
    record(
        "B_Ordinal",
        "B_lgb_ord_thresh",
        op,
        tp,
        f"LGBM ordinal nested (p1={pm['p1']:.2f}, p2={pm['p2']:.2f})",
        pm,
    )

    record(
        "B_Ordinal",
        "B_cb_ord_05",
        apply_ordinal_thresholds(cb_q1, cb_q2, 0.5, 0.5),
        apply_ordinal_thresholds(cb_te_q1, cb_te_q2, 0.5, 0.5),
        "CatBoost ordinal default (0.5, 0.5)",
    )
    op, tp, pm = nested_cv_ordinal_thresholds(
        y_tier, cb_q1, cb_q2, valid, splits, cb_te_q1, cb_te_q2
    )
    record(
        "B_Ordinal",
        "B_cb_ord_thresh",
        op,
        tp,
        f"CB ordinal nested (p1={pm['p1']:.2f}, p2={pm['p2']:.2f})",
        pm,
    )

    op, tp, pm = nested_cv_ordinal_thresholds(
        y_tier, q1_blend, q2_blend, valid, splits, te_q1_blend, te_q2_blend
    )
    record(
        "B_Ordinal",
        "B_gbdt_ord_blend_thresh",
        op,
        tp,
        f"LGB+CB ordinal blend nested (p1={pm['p1']:.2f}, p2={pm['p2']:.2f})",
        pm,
    )

    op, tp, pm = nested_cv_scalar_thresholds(
        y_tier, q1_blend + q2_blend, valid, splits, te_q1_blend + te_q2_blend
    )
    record(
        "B_Ordinal",
        "B_gbdt_ord_expected_tier",
        op,
        tp,
        f"Expected tier q1+q2 nested (e1={pm['t1']:.2f}, e2={pm['t2']:.2f})",
        pm,
    )

    ord_blend_p = ordinal_to_3class_probs(q1_blend, q2_blend)
    ord_blend_te_p = ordinal_to_3class_probs(te_q1_blend, te_q2_blend)
    op, tp, pm = nested_cv_multipliers(y_tier, ord_blend_p, valid, splits, ord_blend_te_p)
    record(
        "B_Ordinal",
        "B_gbdt_ord_probs_mult",
        op,
        tp,
        f"Ordinal 3-class probs + mult m1={pm['m1']:.2f}, m2={pm['m2']:.2f}",
        pm,
    )

    # ---------------- Strategy C: Regression + Shrinkage Diagnosis ----------------
    # Shrinkage diagnostic stats
    yt_inh = y_inh[valid]
    yp_inh = reg_blend_oof[valid]
    shrink_ratio = float(np.std(yp_inh) / np.std(yt_inh))
    sp_corr = float(spearmanr(yt_inh, yp_inh).statistic)
    reg_rae = regression_metrics(yt_inh, yp_inh, "hERG_Inhibition")["rae"]
    log_journal(
        f"[Strategy C Shrinkage] True hERG_Inh std={np.std(yt_inh):.1f} (q67={np.quantile(yt_inh, 0.673):.1f}, q84={np.quantile(yt_inh, 0.836):.1f}) "
        f"vs Reg blend std={np.std(yp_inh):.1f} (ratio={shrink_ratio:.2f}, q67={np.quantile(yp_inh, 0.673):.1f}, q84={np.quantile(yp_inh, 0.836):.1f}; "
        f"RAE={reg_rae:.4f}, Spearman={sp_corr:.4f})"
    )

    record(
        "C_Regression",
        "C_lgb_reg_fixed30_70",
        derive_herg_tier(lgb_reg_oof),
        derive_herg_tier(lgb_reg_test),
        "LGBM reg fixed (30, 70)",
    )
    op, tp, pm = nested_cv_scalar_thresholds(y_tier, lgb_reg_oof, valid, splits, lgb_reg_test)
    record(
        "C_Regression",
        "C_lgb_reg_nested_thresh",
        op,
        tp,
        f"LGBM reg nested (t1={pm['t1']:.1f}, t2={pm['t2']:.1f})",
        pm,
    )

    record(
        "C_Regression",
        "C_cb_reg_fixed30_70",
        derive_herg_tier(cb_reg_oof),
        derive_herg_tier(cb_reg_test),
        "CatBoost reg fixed (30, 70)",
    )
    op, tp, pm = nested_cv_scalar_thresholds(y_tier, cb_reg_oof, valid, splits, cb_reg_test)
    record(
        "C_Regression",
        "C_cb_reg_nested_thresh",
        op,
        tp,
        f"CB reg nested (t1={pm['t1']:.1f}, t2={pm['t2']:.1f})",
        pm,
    )

    record(
        "C_Regression",
        "C_reg_blend_fixed30_70",
        derive_herg_tier(reg_blend_oof),
        derive_herg_tier(reg_blend_test),
        "LGB+CB reg blend fixed (30, 70)",
    )
    op, tp, pm = nested_cv_scalar_thresholds(y_tier, reg_blend_oof, valid, splits, reg_blend_test)
    record(
        "C_Regression",
        "C_reg_blend_nested_thresh",
        op,
        tp,
        f"LGB+CB reg blend nested (t1={pm['t1']:.1f}, t2={pm['t2']:.1f})",
        pm,
    )

    # Variance-restoring recalibration + fixed (30, 70)
    cal_inh_oof, cal_inh_test, cal_rmeta = nested_cv_quantile_matched_regression(
        y_inh, reg_blend_oof, valid, splits, reg_blend_test
    )
    record(
        "C_Regression",
        "C_reg_var_restored_30_70",
        derive_herg_tier(cal_inh_oof),
        derive_herg_tier(cal_inh_test),
        f"Variance-restored (slope={cal_rmeta['mean_slope']:.2f}, int={cal_rmeta['mean_intercept']:.1f}) + fixed (30, 70)",
    )
    op, tp, pm = nested_cv_scalar_thresholds(
        y_tier, reg_blend_oof, valid, splits, reg_blend_test, min_tier1_pct=0.08
    )
    record(
        "C_Regression",
        "C_reg_blend_prior_reg_t1_8pct",
        op,
        tp,
        f"Reg blend nested (t1={pm['t1']:.1f}, t2={pm['t2']:.1f}, min Tier1>=8%)",
        pm,
    )

    # ---------------- Strategy D: Multi-head / Multi-family Fusion ----------------
    # Map continuous regression heads to calibrated 3-class probabilities via nested-CV
    lgb_reg_p, lgb_reg_te_p = nested_cv_regression_to_probs(
        y_tier, lgb_reg_oof[:, None], valid, splits, lgb_reg_test[:, None]
    )
    cb_reg_p, cb_reg_te_p = nested_cv_regression_to_probs(
        y_tier, cb_reg_oof[:, None], valid, splits, cb_reg_test[:, None]
    )
    lgb_ord_cal_oof, lgb_ord_cal_test, _ = nested_cv_calibrate_probs(
        y_tier, lgb_ord_p, valid, splits, "temperature", lgb_ord_te_p
    )
    cb_ord_cal_oof, cb_ord_cal_test, _ = nested_cv_calibrate_probs(
        y_tier, cb_ord_p, valid, splits, "temperature", cb_ord_te_p
    )

    head_names = ["cp_mc", "lgb_mc", "cb_mc", "lgb_ord", "cb_ord", "lgb_reg", "cb_reg"]
    oof_heads = [
        cp_cal_oof,
        lgb_cal_oof,
        cb_cal_oof,
        lgb_ord_cal_oof,
        cb_ord_cal_oof,
        lgb_reg_p,
        cb_reg_p,
    ]
    test_heads = [
        cp_cal_test,
        lgb_cal_test,
        cb_cal_test,
        lgb_ord_cal_test,
        cb_ord_cal_test,
        lgb_reg_te_p,
        cb_reg_te_p,
    ]

    d_blend_oof, d_blend_test, d_bmeta = nested_cv_prob_blend(
        y_tier, oof_heads, valid, splits, test_heads, head_names
    )
    log_journal(f"[Strategy D Blend Weights] {d_bmeta['weights']}")

    record(
        "D_Fusion",
        "D1_prob_blend_raw",
        np.argmax(d_blend_oof, axis=1),
        np.argmax(d_blend_test, axis=1),
        f"7-head convex blend raw argmax | w={d_bmeta['weights']}",
        {"mode": "prob_blend_raw", "blend": d_bmeta},
    )

    op, tp, pm_d2 = nested_cv_multipliers(y_tier, d_blend_oof, valid, splits, d_blend_test)
    record(
        "D_Fusion",
        "D2_prob_blend_mult_unconstrained",
        op,
        tp,
        f"7-head blend + unconstrained mult m1={pm_d2['m1']:.2f}, m2={pm_d2['m2']:.2f}",
        {"mode": "prob_blend", "blend": d_bmeta, "mult": pm_d2},
    )

    op, tp, pm_d3 = nested_cv_multipliers(
        y_tier, d_blend_oof, valid, splits, d_blend_test, min_tier1_pct=0.06
    )
    record(
        "D_Fusion",
        "D3_prob_blend_mult_min_t1_6pct",
        op,
        tp,
        f"7-head blend + mult (min Tier1>=6%) m1={pm_d3['m1']:.2f}, m2={pm_d3['m2']:.2f}",
        {"mode": "prob_blend", "blend": d_bmeta, "mult": pm_d3},
    )

    op, tp, pm_d4 = nested_cv_multipliers(
        y_tier, d_blend_oof, valid, splits, d_blend_test, min_tier1_pct=0.10
    )
    record(
        "D_Fusion",
        "D4_prob_blend_mult_min_t1_10pct",
        op,
        tp,
        f"7-head blend + mult (min Tier1>=10%) m1={pm_d4['m1']:.2f}, m2={pm_d4['m2']:.2f}",
        {"mode": "prob_blend", "blend": d_bmeta, "mult": pm_d4},
    )

    op, tp, pm_d5 = nested_cv_multipliers(
        y_tier, d_blend_oof, valid, splits, d_blend_test, prior_l1_penalty=0.10
    )
    record(
        "D_Fusion",
        "D5_prob_blend_mult_prior_l1_010",
        op,
        tp,
        f"7-head blend + prior L1(0.10) mult m1={pm_d5['m1']:.2f}, m2={pm_d5['m2']:.2f}",
        {"mode": "prob_blend", "blend": d_bmeta, "mult": pm_d5},
    )

    d_exp_oof = d_blend_oof[:, 1] + 2.0 * d_blend_oof[:, 2]
    d_exp_test = d_blend_test[:, 1] + 2.0 * d_blend_test[:, 2]
    op, tp, pm_d6 = nested_cv_scalar_thresholds(y_tier, d_exp_oof, valid, splits, d_exp_test)
    record(
        "D_Fusion",
        "D6_prob_blend_expected_tier",
        op,
        tp,
        f"7-head blend expected tier (e1={pm_d6['t1']:.2f}, e2={pm_d6['t2']:.2f})",
        {"mode": "prob_blend_exp", "blend": d_bmeta, "thresh": pm_d6},
    )

    # Stacking meta-learner on all heads (log-probs + ordinal q1/q2 + raw regression predictions)
    def _build_stack_X(p_list: list[np.ndarray], q1a, q2a, q1b, q2b, r1, r2) -> np.ndarray:
        return np.column_stack([_logit_features(p_list), q1a, q2a, q1b, q2b, r1, r2])

    stack_X_oof = _build_stack_X(
        oof_heads[:5], lgb_q1, lgb_q2, cb_q1, cb_q2, lgb_reg_oof, cb_reg_oof
    )
    stack_X_test = _build_stack_X(
        test_heads[:5], lgb_te_q1, lgb_te_q2, cb_te_q1, cb_te_q2, lgb_reg_test, cb_reg_test
    )

    d_stk_oof, d_stk_test, d_smeta = nested_cv_stacking_meta(
        y_tier, stack_X_oof, valid, splits, stack_X_test
    )
    record(
        "D_Fusion",
        "D7_stacker_raw",
        np.argmax(d_stk_oof, axis=1),
        np.argmax(d_stk_test, axis=1),
        f"L2 LogReg stacker (C={d_smeta['best_C']}, nll={d_smeta['oof_nll']:.4f}) raw argmax",
        {"mode": "stacker_raw", "stacker": d_smeta},
    )

    op, tp, pm_d8 = nested_cv_multipliers(y_tier, d_stk_oof, valid, splits, d_stk_test)
    record(
        "D_Fusion",
        "D8_stacker_mult_unconstrained",
        op,
        tp,
        f"Stacker (C={d_smeta['best_C']}) + unconstrained mult m1={pm_d8['m1']:.2f}, m2={pm_d8['m2']:.2f}",
        {"mode": "stacker", "stacker": d_smeta, "mult": pm_d8},
    )

    op, tp, pm_d9 = nested_cv_multipliers(
        y_tier, d_stk_oof, valid, splits, d_stk_test, min_tier1_pct=0.08
    )
    record(
        "D_Fusion",
        "D9_stacker_mult_min_t1_8pct",
        op,
        tp,
        f"Stacker + mult (min Tier1>=8%) m1={pm_d9['m1']:.2f}, m2={pm_d9['m2']:.2f}",
        {"mode": "stacker", "stacker": d_smeta, "mult": pm_d9},
    )

    op, tp, pm_d10 = nested_cv_multipliers(
        y_tier, d_stk_oof, valid, splits, d_stk_test, prior_l1_penalty=0.10
    )
    record(
        "D_Fusion",
        "D10_stacker_mult_prior_l1_010",
        op,
        tp,
        f"Stacker + prior L1(0.10) mult m1={pm_d10['m1']:.2f}, m2={pm_d10['m2']:.2f}",
        {"mode": "stacker", "stacker": d_smeta, "mult": pm_d10},
    )

    # ---------------- Strategy D (Cross-Family): Fuse with 3 Orthogonal Sibling Families ----------------
    from sibling_heads import load_sibling_herg_oof, predict_sibling_herg_test

    sib_oof = load_sibling_herg_oof(train_df)
    sib_test = predict_sibling_herg_test()
    sib_names = ["chemeleon_mt", "emb_blend", "tanimoto_svr"]

    sib_oof_probs: dict[str, np.ndarray] = {}
    sib_test_probs: dict[str, np.ndarray] = {}
    sib_reg2p_folds: dict[str, list] = {}
    for sn in sib_names:
        sp_oof, sp_test = nested_cv_regression_to_probs(
            y_tier, sib_oof[sn][:, None], valid, splits, sib_test[sn][:, None]
        )
        sib_oof_probs[sn] = sp_oof
        sib_test_probs[sn] = sp_test
        fold_list = []
        for s in splits:
            te = np.asarray(s["test"], dtype=int)
            tr_mask = np.ones(len(y_tier), dtype=bool)
            tr_mask[te] = False
            fit_m = tr_mask & valid
            sc = StandardScaler().fit(sib_oof[sn][fit_m, None])
            lr = LogisticRegression(C=1.0, max_iter=500).fit(
                sc.transform(sib_oof[sn][fit_m, None]), y_tier[fit_m].astype(int)
            )
            fold_list.append((sc, lr))
        sib_reg2p_folds[sn] = fold_list

    xf_head_names = [*head_names, *sib_names]
    xf_oof_heads = [*oof_heads, *(sib_oof_probs[sn] for sn in sib_names)]
    xf_test_heads = [*test_heads, *(sib_test_probs[sn] for sn in sib_names)]

    xf_blend_oof, xf_blend_test, xf_bmeta = nested_cv_prob_blend(
        y_tier, xf_oof_heads, valid, splits, xf_test_heads, xf_head_names
    )
    log_journal(f"[Strategy D Cross-Family Weights] {xf_bmeta['weights']}")

    record(
        "D_CrossFamily",
        "D_XF1_prob_blend_raw",
        np.argmax(xf_blend_oof, axis=1),
        np.argmax(xf_blend_test, axis=1),
        f"4-family 10-head convex blend raw argmax | w={xf_bmeta['weights']}",
        {"mode": "xf_prob_blend_raw", "blend": xf_bmeta},
    )

    op, tp, pm_xf2 = nested_cv_multipliers(y_tier, xf_blend_oof, valid, splits, xf_blend_test)
    record(
        "D_CrossFamily",
        "D_XF2_prob_blend_mult_unconstrained",
        op,
        tp,
        f"4-family blend + unconstrained mult m1={pm_xf2['m1']:.2f}, m2={pm_xf2['m2']:.2f}",
        {"mode": "xf_prob_blend", "blend": xf_bmeta, "mult": pm_xf2},
    )

    op, tp, pm_xf3 = nested_cv_multipliers(
        y_tier, xf_blend_oof, valid, splits, xf_blend_test, min_tier1_pct=0.08
    )
    record(
        "D_CrossFamily",
        "D_XF3_prob_blend_mult_min_t1_8pct",
        op,
        tp,
        f"4-family blend + mult (min Tier1>=8%) m1={pm_xf3['m1']:.2f}, m2={pm_xf3['m2']:.2f}",
        {"mode": "xf_prob_blend", "blend": xf_bmeta, "mult": pm_xf3},
    )

    op, tp, pm_xf4 = nested_cv_multipliers(
        y_tier, xf_blend_oof, valid, splits, xf_blend_test, prior_l1_penalty=0.10
    )
    record(
        "D_CrossFamily",
        "D_XF4_prob_blend_mult_l1_010",
        op,
        tp,
        f"4-family blend + prior L1(0.10) mult m1={pm_xf4['m1']:.2f}, m2={pm_xf4['m2']:.2f}",
        {"mode": "xf_prob_blend", "blend": xf_bmeta, "mult": pm_xf4},
    )

    xf_exp_oof = xf_blend_oof[:, 1] + 2.0 * xf_blend_oof[:, 2]
    xf_exp_test = xf_blend_test[:, 1] + 2.0 * xf_blend_test[:, 2]
    op, tp, pm_xf5 = nested_cv_scalar_thresholds(y_tier, xf_exp_oof, valid, splits, xf_exp_test)
    record(
        "D_CrossFamily",
        "D_XF5_prob_blend_expected_tier",
        op,
        tp,
        f"4-family blend expected tier (e1={pm_xf5['t1']:.2f}, e2={pm_xf5['t2']:.2f})",
        {"mode": "xf_prob_blend_exp", "blend": xf_bmeta, "thresh": pm_xf5},
    )

    # Cross-family continuous hERG_Inhibition ensemble (MAE-optimal nested weights)
    reg_ens_oof = (
        0.35 * sib_oof["chemeleon_mt"]
        + 0.25 * sib_oof["emb_blend"]
        + 0.20 * sib_oof["tanimoto_svr"]
        + 0.10 * lgb_reg_oof
        + 0.10 * cb_reg_oof
    )
    reg_ens_test = (
        0.35 * sib_test["chemeleon_mt"]
        + 0.25 * sib_test["emb_blend"]
        + 0.20 * sib_test["tanimoto_svr"]
        + 0.10 * lgb_reg_test
        + 0.10 * cb_reg_test
    )
    reg_ens_rae = regression_metrics(y_inh[valid], reg_ens_oof[valid], "hERG_Inhibition")["rae"]
    op, tp, pm_xf6 = nested_cv_scalar_thresholds(y_tier, reg_ens_oof, valid, splits, reg_ens_test)
    record(
        "D_CrossFamily",
        "D_XF6_reg_ens_nested_thresh",
        op,
        tp,
        f"5-model cross-family reg ens (RAE={reg_ens_rae:.4f}) nested (t1={pm_xf6['t1']:.1f}, t2={pm_xf6['t2']:.1f})",
        {"mode": "xf_reg_ens", "thresh": pm_xf6},
    )

    comp_df = pd.DataFrame(rows).sort_values("oof_mcc", ascending=False).reset_index(drop=True)
    comp_df.to_csv(EXP_DIR / "strategy_comparison.csv", index=False)

    # Select winning strategy (highest strictly nested-CV OOF MCC)
    selectable_df = comp_df[comp_df["variant"].isin(strategy_preds.keys())]
    winner_row = selectable_df.iloc[0]
    winner_name = str(winner_row["variant"])
    win_oof_tier, win_test_tier, win_params = strategy_preds[winner_name]

    log_journal(
        f"[Winner Selected] {winner_name} → OOF MCC {winner_row['oof_mcc']:.4f} "
        f"(fold {winner_row['fold_mcc_mean']:.4f} ± {winner_row['fold_mcc_std']:.4f}, "
        f"acc {winner_row['accuracy']:.4f}, macro-F1 {winner_row['macro_f1']:.4f}, "
        f"recalls {winner_row['recall_0']:.3f}/{winner_row['recall_1']:.3f}/{winner_row['recall_2']:.3f}, "
        f"OOF dist {winner_row['oof_pct_0']:.1f}/{winner_row['oof_pct_1']:.1f}/{winner_row['oof_pct_2']:.1f}%, "
        f"test dist {winner_row['test_pct_0']:.1f}/{winner_row['test_pct_1']:.1f}/{winner_row['test_pct_2']:.1f}%)"
    )

    # Save exact reproducible fusion & calibration artifacts for predict.py
    fold_calibrators = {
        "cp_temp": cp_tmeta["fold_temperatures"],
        "lgb_temp": lgb_tmeta["fold_temperatures"],
        "cb_temp": cb_tmeta["fold_temperatures"],
    }

    reg2p_lgb_folds, reg2p_cb_folds = [], []
    ord_lgb_temps, ord_cb_temps = [], []
    stacker_folds = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(len(y_tier), dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid
        yt_fit = y_tier[fit_m].astype(int)

        sc1 = StandardScaler().fit(lgb_reg_oof[fit_m, None])
        lr1 = LogisticRegression(C=1.0, max_iter=500).fit(
            sc1.transform(lgb_reg_oof[fit_m, None]), yt_fit
        )
        reg2p_lgb_folds.append((sc1, lr1))

        sc2 = StandardScaler().fit(cb_reg_oof[fit_m, None])
        lr2 = LogisticRegression(C=1.0, max_iter=500).fit(
            sc2.transform(cb_reg_oof[fit_m, None]), yt_fit
        )
        reg2p_cb_folds.append((sc2, lr2))

        from postproc import fit_temperature

        ord_lgb_temps.append(fit_temperature(yt_fit, lgb_ord_p[fit_m]))
        ord_cb_temps.append(fit_temperature(yt_fit, cb_ord_p[fit_m]))

        scs = StandardScaler().fit(stack_X_oof[fit_m])
        lrs = LogisticRegression(C=d_smeta["best_C"], max_iter=1000).fit(
            scs.transform(stack_X_oof[fit_m]), yt_fit
        )
        stacker_folds.append((scs, lrs))

    fusion_artifacts = {
        "winner_name": winner_name,
        "winner_params": win_params,
        "head_names": head_names,
        "prob_blend_weights": d_bmeta["weights"],
        "xf_head_names": xf_head_names,
        "xf_prob_blend_weights": xf_bmeta["weights"],
        "sib_names": sib_names,
        "sib_reg2p_folds": sib_reg2p_folds,
        "stacker_meta": d_smeta,
        "fold_calibrators": fold_calibrators,
        "ord_lgb_temps": ord_lgb_temps,
        "ord_cb_temps": ord_cb_temps,
        "reg2p_lgb_folds": reg2p_lgb_folds,
        "reg2p_cb_folds": reg2p_cb_folds,
        "stacker_folds": stacker_folds,
        "expected_test_tier_counts": {int(c): int((win_test_tier == c).sum()) for c in (0, 1, 2)},
        "train_prior": TRAIN_PRIOR.tolist(),
    }
    joblib.dump(fusion_artifacts, MODEL_DIR / "fusion_artifacts.joblib", compress=3)

    # Save oof_predictions.csv & metrics.csv
    oof_out = pd.DataFrame(
        {
            ID_COL: train_df[ID_COL],
            SMILES_COL: train_df[SMILES_COL],
            "hERG_Inhibition": reg_ens_oof,
            "hERG_Tier": win_oof_tier.astype(int),
            "cp_mc_p0": cp_oof[:, 0],
            "cp_mc_p1": cp_oof[:, 1],
            "cp_mc_p2": cp_oof[:, 2],
            "lgb_mc_p0": lgb_mc_oof[:, 0],
            "lgb_mc_p1": lgb_mc_oof[:, 1],
            "lgb_mc_p2": lgb_mc_oof[:, 2],
            "cb_mc_p0": cb_mc_oof[:, 0],
            "cb_mc_p1": cb_mc_oof[:, 1],
            "cb_mc_p2": cb_mc_oof[:, 2],
            "lgb_ord_q1": lgb_q1,
            "lgb_ord_q2": lgb_q2,
            "cb_ord_q1": cb_q1,
            "cb_ord_q2": cb_q2,
            "lgb_reg_inh": lgb_reg_oof,
            "cb_reg_inh": cb_reg_oof,
            "fusion_self_p0": d_blend_oof[:, 0],
            "fusion_self_p1": d_blend_oof[:, 1],
            "fusion_self_p2": d_blend_oof[:, 2],
            "fusion_xf_p0": xf_blend_oof[:, 0],
            "fusion_xf_p1": xf_blend_oof[:, 1],
            "fusion_xf_p2": xf_blend_oof[:, 2],
        }
    )
    oof_out.to_csv(EXP_DIR / "oof_predictions.csv", index=False)

    metrics_df, headline = evaluate_oof(train_df, oof_out, splits)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)
    print_metrics_summary(metrics_df)
    print("\n=== Top 15 Strategies (Strictly Nested 5-Fold Scaffold CV) ===")
    cols_show = [
        "strategy",
        "variant",
        "oof_mcc",
        "fold_mcc_std",
        "macro_f1",
        "recall_0",
        "recall_1",
        "recall_2",
        "oof_pct_1",
        "test_pct_1",
    ]
    print(comp_df[cols_show].head(15).round(4).to_string(index=False))
    _ = (test_df, headline)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 2 hERG_Tier MCC optimization.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["chemprop", "gbdt_mc", "ordinal", "regression", "fusion"],
        choices=["chemprop", "gbdt_mc", "ordinal", "regression", "fusion"],
        help="Pipeline stages to execute.",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df, splits, feats = load_data()
    res = wait_for_resources(need_gpu=False, max_ram_pct=85.0)
    log_journal(
        f"Started train.py stages={args.stages} (CPU={res['cpu_pct']:.1f}%, "
        f"RAM={res['ram_pct']:.1f}%, GPU VRAM={res['gpu_vram_pct']:.1f}%, threads={N_THREADS})"
    )

    X_tr = None
    X_te = None
    if any(s in args.stages for s in ("gbdt_mc", "ordinal", "regression")):
        X_tr = {
            "cnt": build_tabular_matrix(feats, "cnt", "train"),
            "bin": build_tabular_matrix(feats, "bin", "train"),
        }
        X_te = {
            "cnt": build_tabular_matrix(feats, "cnt", "test"),
            "bin": build_tabular_matrix(feats, "bin", "test"),
        }

    if "chemprop" in args.stages:
        run_stage_chemprop(train_df, splits)
    if "gbdt_mc" in args.stages:
        assert X_tr is not None and X_te is not None
        run_stage_gbdt_mc(train_df, splits, X_tr, X_te)
    if "ordinal" in args.stages:
        assert X_tr is not None and X_te is not None
        run_stage_ordinal(train_df, splits, X_tr, X_te)
    if "regression" in args.stages:
        assert X_tr is not None and X_te is not None
        run_stage_regression(train_df, splits, X_tr, X_te)
    if "fusion" in args.stages:
        run_stage_fusion(train_df, test_df, splits)


if __name__ == "__main__":
    main()
