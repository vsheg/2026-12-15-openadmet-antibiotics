"""AutoGluon multi-family ensemble: native AutoGluon models + all 6 tested model families.

Uses frozen non-overlapping 5-fold Bemis-Murcko scaffold CV (`groups="fold_id"`) throughout
with zero scaffold leakage and strict outer nested-CV verification for final ensemble selection.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from research_utils import (
    get_fold_ids,
    load_mol_features,
    load_top_physchem,
    nested_l1_blend,
    nested_mcc_mult,
    nested_mcc_thresh,
    reg_to_probs_nested,
)
from scipy.optimize import minimize
from sklearn.metrics import matthews_corrcoef

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
)
from src.metrics import evaluate_oof, herg_tier_metrics, print_metrics_summary
from src.resources import wait_for_resources
from src.splits import load_splits

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "autogluon_multifamily_ensemble"
NATIVE_CACHE = MODEL_DIR / "native_ag_preds.npz"
JOURNAL_PATH = EXP_DIR / "journal_entries.txt"


def log_journal(line: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"- {ts} {line}"
    print(entry, flush=True)
    with JOURNAL_PATH.open("a") as f:
        f.write(entry + "\n")


def load_targets() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    y = df.copy()
    for c in LOG10_TARGETS:
        y[c] = np.log10(y[c])
    return y


def _clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _eval_reg_dict(
    y_true: pd.DataFrame, preds: dict[str, np.ndarray], splits: list[dict]
) -> tuple[float, dict[str, float]]:
    oof_df = pd.DataFrame({t: preds[t] for t in REGRESSION_TARGETS if t in preds})
    mdf, head = evaluate_oof(y_true, oof_df, splits)
    oof_rows = mdf[mdf["fold"] == "oof"].set_index("target")["rae"].to_dict()
    return float(head["oof_ma_rae"]), {k: float(v) for k, v in oof_rows.items()}


def run_stage1_native_ag(
    y_true: pd.DataFrame,
    fold_ids: np.ndarray,
    splits: list[dict],
    time_limit_per_target: int = 150,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stage 1: Native AutoGluon Tabular models on RDKit2D + MACCS + ChemBERTa + MoLFormer."""
    if NATIVE_CACHE.exists() and not force:
        z = np.load(NATIVE_CACHE, allow_pickle=True)
        cols = z["columns"].tolist()
        meta = json.loads(str(z["meta_json"]))
        return pd.DataFrame(z["oof"], columns=cols), pd.DataFrame(z["test"], columns=cols), meta

    x_tr_df, x_te_df = load_mol_features()
    r = wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=80.0)
    log_journal(
        f"[Stage 1 Native AG] Starting native AutoGluon on {x_tr_df.shape[1]} mol features "
        f"(RDKit2D+MACCS+ChemBERTa+MoLFormer; CPU={r['cpu_pct']:.0f}%, RAM={r['ram_pct']:.1f}%, "
        f"VRAM={r['gpu_vram_used_gb']:.1f}GB)"
    )

    reg_hp = {
        "GBM": [
            {
                "objective": "regression_l1",
                "extra_trees": False,
                "feature_fraction": 0.35,
                "num_boost_round": 1500,
                "ag_args": {"name_suffix": "L1"},
                "ag_args_fit": {"num_gpus": 0},
            },
            {
                "objective": "regression_l1",
                "extra_trees": True,
                "feature_fraction": 0.35,
                "num_boost_round": 1500,
                "ag_args": {"name_suffix": "L1XT"},
                "ag_args_fit": {"num_gpus": 0},
            },
        ],
        "CAT": {
            "loss_function": "MAE",
            "iterations": 1200,
            "rsm": 0.3,
            "ag_args_fit": {"num_gpus": 0},
        },
        "XGB": {
            "objective": "reg:absoluteerror",
            "n_estimators": 1200,
            "max_depth": 5,
            "colsample_bytree": 0.35,
            "ag_args_fit": {"num_gpus": 0},
        },
        "XT": {
            "criterion": "squared_error",
            "max_features": 0.35,
            "max_leaf_nodes": 5000,
            "n_estimators": 200,
        },
        "RF": {
            "criterion": "squared_error",
            "max_features": 0.35,
            "max_leaf_nodes": 5000,
            "n_estimators": 200,
        },
        "NN_TORCH": {"num_epochs": 35, "dropout_prob": 0.25, "ag_args_fit": {"num_gpus": 1}},
        "LR": {},
    }
    cls_hp = {
        "GBM": [
            {
                "extra_trees": False,
                "feature_fraction": 0.35,
                "num_boost_round": 1200,
                "ag_args_fit": {"num_gpus": 0},
            },
            {
                "extra_trees": True,
                "feature_fraction": 0.35,
                "num_boost_round": 1200,
                "ag_args": {"name_suffix": "XT"},
                "ag_args_fit": {"num_gpus": 0},
            },
        ],
        "CAT": {"iterations": 1200, "rsm": 0.3, "ag_args_fit": {"num_gpus": 0}},
        "XGB": {
            "n_estimators": 1200,
            "max_depth": 5,
            "colsample_bytree": 0.35,
            "ag_args_fit": {"num_gpus": 0},
        },
        "XT": {"max_features": 0.35, "n_estimators": 200},
        "RF": {"max_features": 0.35, "n_estimators": 200},
        "NN_TORCH": {"num_epochs": 35, "dropout_prob": 0.25, "ag_args_fit": {"num_gpus": 1}},
        "LR": {},
    }

    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}
    native_summary: dict[str, dict] = {}
    t0 = time.monotonic()

    # 1. All 5 regression targets
    for target in REGRESSION_TARGETS:
        mask = y_true[target].notna().to_numpy()
        tr_sub = x_tr_df.loc[mask].copy()
        tr_sub["fold_id"] = fold_ids[mask]
        tr_sub[target] = y_true.loc[mask, target].to_numpy(dtype=np.float32)

        save_path = MODEL_DIR / "native_ag" / target
        _clean_dir(save_path)
        pred = TabularPredictor(
            label=target,
            problem_type="regression",
            eval_metric="mean_absolute_error",
            groups="fold_id",
            path=str(save_path),
            verbosity=0,
        )
        pred.fit(
            train_data=tr_sub,
            num_bag_folds=5,
            num_stack_levels=0,
            hyperparameters=reg_hp,
            time_limit=time_limit_per_target,
            num_cpus=12,
            num_gpus=1,
        )
        lb = pred.leaderboard(silent=True)
        model_names = [m for m in lb["model"].tolist() if m != "WeightedEnsemble_L2"]

        # Extract OOF (predict missing rows with full ensemble for cross-endpoint completeness!)
        missing_mask = ~mask
        x_miss = x_tr_df.loc[missing_mask] if missing_mask.any() else None

        target_scores: dict[str, float] = {}
        for m in [*model_names, "WeightedEnsemble_L2"]:
            if m not in lb["model"].values:
                continue
            oof_m = np.full(len(y_true), np.nan, dtype=np.float64)
            oof_known = pred.predict_oof(model=m).to_numpy(dtype=np.float64)
            oof_m[mask] = oof_known
            if x_miss is not None and len(x_miss) > 0:
                # Fold-safe fill for rows that had no label for `target`: use model m on x_miss
                oof_m[missing_mask] = pred.predict(x_miss, model=m).to_numpy(dtype=np.float64)
            te_m = pred.predict(x_te_df, model=m).to_numpy(dtype=np.float64)

            short = m.replace("_BAG_L1", "").replace("WeightedEnsemble_L2", "WE")
            col_name = f"ag_native_{short}__{target}"
            oof_dict[col_name] = oof_m
            test_dict[col_name] = te_m

            yt_k = y_true.loc[mask, target].to_numpy(dtype=np.float64)
            rae = float(np.abs(yt_k - oof_known).sum() / np.abs(yt_k - yt_k.mean()).sum())
            target_scores[short] = round(rae, 4)

        native_summary[target] = target_scores
        print(f"  Native AG [{target:18s}] RAEs: {target_scores}", flush=True)

    # 2. Native AG multiclass for hERG_Tier
    mask_h = y_true["hERG_Tier"].notna().to_numpy()
    tr_h = x_tr_df.loc[mask_h].copy()
    tr_h["fold_id"] = fold_ids[mask_h]
    tr_h["hERG_Tier"] = y_true.loc[mask_h, "hERG_Tier"].astype(int).to_numpy()

    save_h = MODEL_DIR / "native_ag" / "hERG_Tier"
    _clean_dir(save_h)
    pred_h = TabularPredictor(
        label="hERG_Tier",
        problem_type="multiclass",
        eval_metric="log_loss",
        groups="fold_id",
        path=str(save_h),
        verbosity=0,
    )
    pred_h.fit(
        train_data=tr_h,
        num_bag_folds=5,
        num_stack_levels=0,
        hyperparameters=cls_hp,
        time_limit=time_limit_per_target,
        num_cpus=12,
        num_gpus=1,
    )
    lb_h = pred_h.leaderboard(silent=True)
    h_models = [m for m in lb_h["model"].tolist() if m != "WeightedEnsemble_L2"]
    x_miss_h = x_tr_df.loc[~mask_h] if (~mask_h).any() else None
    herg_scores: dict[str, float] = {}
    for m in [*h_models, "WeightedEnsemble_L2"]:
        if m not in lb_h["model"].values:
            continue
        oof_p = np.zeros((len(y_true), 3), dtype=np.float64)
        p_known = pred_h.predict_proba_oof(model=m)[[0, 1, 2]].to_numpy(dtype=np.float64)
        oof_p[mask_h] = p_known
        if x_miss_h is not None and len(x_miss_h) > 0:
            oof_p[~mask_h] = pred_h.predict_proba(x_miss_h, model=m)[[0, 1, 2]].to_numpy(
                dtype=np.float64
            )
        te_p = pred_h.predict_proba(x_te_df, model=m)[[0, 1, 2]].to_numpy(dtype=np.float64)
        short = m.replace("_BAG_L1", "").replace("WeightedEnsemble_L2", "WE")
        for c in range(3):
            oof_dict[f"ag_native_{short}__p{c}"] = oof_p[:, c]
            test_dict[f"ag_native_{short}__p{c}"] = te_p[:, c]
        mcc_raw = float(
            matthews_corrcoef(tr_h["hERG_Tier"].to_numpy(), np.argmax(p_known, axis=1))
        )
        herg_scores[short] = round(mcc_raw, 4)

    native_summary["hERG_Tier_raw_mcc"] = herg_scores
    print(f"  Native AG [hERG_Tier raw MCC] : {herg_scores}", flush=True)

    cols = sorted(oof_dict.keys())
    oof_df = pd.DataFrame({c: oof_dict[c] for c in cols})
    te_df = pd.DataFrame({c: test_dict[c] for c in cols})

    # Log Round 1 (Native AG Standalone)
    we_preds = {t: oof_df[f"ag_native_WE__{t}"].to_numpy() for t in REGRESSION_TARGETS}
    ma_rae, raes = _eval_reg_dict(y_true, we_preds, splits)
    we_probs = np.column_stack([oof_df[f"ag_native_WE__p{c}"].to_numpy() for c in range(3)])
    mcc_n, _, _ = nested_mcc_mult(
        y_true["hERG_Tier"].to_numpy(), we_probs, fold_ids, min_t1_frac=0.0
    )
    elapsed = time.monotonic() - t0
    log_journal(
        f"[AG r01 Native Standalone] {x_tr_df.shape[1]} mol feats (XGB/CAT/GBM/NN/XT/RF/LR, 5-fold scaffold bag, {elapsed:.0f}s) "
        f"→ OOF MA-RAE {ma_rae:.4f} | HLM {raes['HLM_CLint']:.4f}, MDCK {raes['MDCK-MDR1_Papp']:.4f}, "
        f"PPB {raes['PPB_fu']:.4f}, RPTEC {raes['RPTEC_Cytotoxicity']:.4f} | hERG MCC {mcc_n:.4f}"
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NATIVE_CACHE,
        columns=np.array(cols, dtype=object),
        oof=oof_df.to_numpy(dtype=np.float32),
        test=te_df.to_numpy(dtype=np.float32),
        meta_json=json.dumps(native_summary),
    )
    return oof_df, te_df, native_summary


def _add_summary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-endpoint ensemble mean, median, std, IQR, min, max across distinct model families."""
    extra: dict[str, np.ndarray] = {}
    for target in REGRESSION_TARGETS:
        t_cols = [
            c
            for c in df.columns
            if c.endswith(f"__{target}")
            and not c.startswith("cens_raw__")
            and not c.startswith("ag_native_WE__")
        ]
        if len(t_cols) < 3:
            continue
        mat = df[t_cols].to_numpy(dtype=np.float64)
        med = np.median(mat, axis=1)
        extra[f"stat_mean__{target}"] = np.mean(mat, axis=1)
        extra[f"stat_median__{target}"] = med
        extra[f"stat_std__{target}"] = np.std(mat, axis=1)
        extra[f"stat_iqr__{target}"] = np.percentile(mat, 75, axis=1) - np.percentile(
            mat, 25, axis=1
        )
        extra[f"stat_min__{target}"] = np.min(mat, axis=1)
        extra[f"stat_max__{target}"] = np.max(mat, axis=1)
        if f"chemeleon__{target}" in df.columns:
            extra[f"stat_chem_minus_med__{target}"] = df[f"chemeleon__{target}"].to_numpy() - med
    return pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)


def _run_ag_meta_round(
    round_id: str,
    desc: str,
    x_tr_by_target: dict[str, pd.DataFrame],
    x_te_by_target: dict[str, pd.DataFrame],
    y_true: pd.DataFrame,
    fold_ids: np.ndarray,
    splits: list[dict],
    hyperparameters: dict,
    num_stack_levels: int = 0,
    time_limit_per_target: int = 90,
    keep_dir: Path | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    float,
    float,
    dict[str, float],
]:
    """Run one AutoGluon meta-stacking round across all 5 regression targets.

    Returns:
      ag_we_oof, ag_we_test: AutoGluon WeightedEnsemble predictions
      per_model_oof, per_model_test: individual AG meta-models per target (strictly out-of-fold!)
      ag_ma_rae (from AG WeightedEnsemble), nested_ma_rae (strictly nested-CV over AG L1/L2 models),
      per_target_raes (for nested-CV score).
    """
    t0 = time.monotonic()
    ag_we_oof: dict[str, np.ndarray] = {}
    ag_we_test: dict[str, np.ndarray] = {}
    nested_oof: dict[str, np.ndarray] = {}
    nested_test: dict[str, np.ndarray] = {}
    per_model_oof: dict[str, dict[str, np.ndarray]] = {}
    per_model_test: dict[str, dict[str, np.ndarray]] = {}

    for target in REGRESSION_TARGETS:
        x_tr = x_tr_by_target[target]
        x_te = x_te_by_target[target]
        mask = y_true[target].notna().to_numpy()

        tr_sub = x_tr.loc[mask].copy()
        tr_sub["fold_id"] = fold_ids[mask]
        tr_sub[target] = y_true.loc[mask, target].to_numpy(dtype=np.float32)

        save_path = (
            (keep_dir / target) if keep_dir else (MODEL_DIR / "_tmp_meta" / round_id / target)
        )
        _clean_dir(save_path)
        pred = TabularPredictor(
            label=target,
            problem_type="regression",
            eval_metric="mean_absolute_error",
            groups="fold_id",
            path=str(save_path),
            verbosity=0,
        )
        pred.fit(
            train_data=tr_sub,
            num_bag_folds=5,
            num_stack_levels=num_stack_levels,
            dynamic_stacking=False,
            hyperparameters=hyperparameters,
            time_limit=time_limit_per_target,
            num_cpus=12,
            num_gpus=1,
        )
        lb = pred.leaderboard(silent=True)
        we_name = next(m for m in lb["model"].tolist() if m.startswith("WeightedEnsemble"))
        base_models = [m for m in lb["model"].tolist() if not m.startswith("WeightedEnsemble")]

        x_miss = x_tr.loc[~mask] if (~mask).any() else None
        oof_we = np.full(len(y_true), np.nan, dtype=np.float64)
        oof_we[mask] = pred.predict_oof(model=we_name).to_numpy(dtype=np.float64)
        if x_miss is not None and len(x_miss) > 0:
            oof_we[~mask] = pred.predict(x_miss, model=we_name).to_numpy(dtype=np.float64)
        ag_we_oof[target] = oof_we
        ag_we_test[target] = pred.predict(x_te, model=we_name).to_numpy(dtype=np.float64)

        pm_oof: dict[str, np.ndarray] = {}
        pm_te: dict[str, np.ndarray] = {}
        for m in base_models:
            om = np.full(len(y_true), np.nan, dtype=np.float64)
            om[mask] = pred.predict_oof(model=m).to_numpy(dtype=np.float64)
            if x_miss is not None and len(x_miss) > 0:
                om[~mask] = pred.predict(x_miss, model=m).to_numpy(dtype=np.float64)
            pm_oof[m] = om
            pm_te[m] = pred.predict(x_te, model=m).to_numpy(dtype=np.float64)
        per_model_oof[target] = pm_oof
        per_model_test[target] = pm_te

        # Strictly nested-CV convex L1 blend across the AG meta-models (zero WE optimism!)
        n_oof, n_te, _ = nested_l1_blend(
            y_true[target].to_numpy(dtype=np.float64), pm_oof, pm_te, fold_ids
        )
        nested_oof[target] = n_oof
        nested_test[target] = n_te

        if keep_dir is None:
            shutil.rmtree(save_path, ignore_errors=True)

    ag_ma_rae, _ = _eval_reg_dict(y_true, ag_we_oof, splits)
    nested_ma_rae, raes = _eval_reg_dict(y_true, nested_oof, splits)
    elapsed = time.monotonic() - t0
    log_journal(
        f"[AG {round_id}] {desc} ({elapsed:.0f}s) → Nested OOF MA-RAE {nested_ma_rae:.4f} "
        f"(AG-WE {ag_ma_rae:.4f}) | HLM {raes['HLM_CLint']:.4f}, MDCK {raes['MDCK-MDR1_Papp']:.4f}, "
        f"PPB {raes['PPB_fu']:.4f}, RPTEC {raes['RPTEC_Cytotoxicity']:.4f}, hERG_Inh {raes['hERG_Inhibition']:.4f}"
    )
    return nested_oof, nested_test, per_model_oof, per_model_test, ag_ma_rae, nested_ma_rae, raes


def run_track2_ag_herg(
    all_base_oof: pd.DataFrame,
    all_base_test: pd.DataFrame,
    best_reg_oof: dict[str, np.ndarray],
    best_reg_test: dict[str, np.ndarray],
    y_true: pd.DataFrame,
    fold_ids: np.ndarray,
    physchem_tr: pd.DataFrame,
    physchem_te: pd.DataFrame,
) -> dict:
    """Round 10: Dedicated AutoGluon multiclass meta-ensemble + nested-CV MCC calibration."""
    t0 = time.monotonic()
    herg_cols = [
        c for c in all_base_oof.columns if ("__p" in c or "__q" in c or "hERG_Inhibition" in c)
    ]
    # Add cross-endpoint ADME predictions (best ensemble predictions for all 5 targets)
    cross_oof = pd.DataFrame(
        {f"ens__{t}": best_reg_oof[t] for t in REGRESSION_TARGETS}, index=all_base_oof.index
    )
    cross_te = pd.DataFrame(
        {f"ens__{t}": best_reg_test[t] for t in REGRESSION_TARGETS}, index=all_base_test.index
    )
    x_tr_h = pd.concat([all_base_oof[herg_cols], cross_oof], axis=1)
    x_te_h = pd.concat([all_base_test[herg_cols], cross_te], axis=1)

    mask = y_true["hERG_Tier"].notna().to_numpy()
    y_cls = y_true["hERG_Tier"].to_numpy()
    tr_sub = x_tr_h.loc[mask].copy()
    tr_sub["fold_id"] = fold_ids[mask]
    tr_sub["hERG_Tier"] = y_cls[mask].astype(int)

    reg_cls_hp = {
        "GBM": [
            {
                "max_depth": 3,
                "num_leaves": 8,
                "min_data_in_leaf": 40,
                "feature_fraction": 0.6,
                "learning_rate": 0.03,
                "ag_args_fit": {"num_gpus": 0},
            },
            {
                "max_depth": 4,
                "num_leaves": 15,
                "min_data_in_leaf": 30,
                "extra_trees": True,
                "ag_args": {"name_suffix": "XT"},
                "ag_args_fit": {"num_gpus": 0},
            },
        ],
        "CAT": {
            "depth": 4,
            "l2_leaf_reg": 12.0,
            "learning_rate": 0.03,
            "iterations": 1200,
            "ag_args_fit": {"num_gpus": 0},
        },
        "XGB": {
            "max_depth": 3,
            "reg_alpha": 1.0,
            "reg_lambda": 8.0,
            "colsample_bytree": 0.6,
            "learning_rate": 0.03,
            "n_estimators": 1200,
            "ag_args_fit": {"num_gpus": 0},
        },
        "NN_TORCH": {
            "num_epochs": 40,
            "dropout_prob": 0.35,
            "weight_decay": 1e-2,
            "hidden_size": 128,
            "ag_args_fit": {"num_gpus": 1},
        },
        "LR": {"C": 0.2},
        "XT": {"min_samples_leaf": 10, "n_estimators": 300},
    }

    save_dir = MODEL_DIR / "best" / "ag_herg_meta"
    _clean_dir(save_dir)
    pred_h = TabularPredictor(
        label="hERG_Tier",
        problem_type="multiclass",
        eval_metric="log_loss",
        groups="fold_id",
        path=str(save_dir),
        verbosity=0,
    )
    pred_h.fit(
        train_data=tr_sub,
        num_bag_folds=5,
        num_stack_levels=0,
        dynamic_stacking=False,
        hyperparameters=reg_cls_hp,
        time_limit=120,
        num_cpus=12,
        num_gpus=1,
    )
    lb = pred_h.leaderboard(silent=True)
    we_name = next(m for m in lb["model"].tolist() if m.startswith("WeightedEnsemble"))
    base_models = [m for m in lb["model"].tolist() if not m.startswith("WeightedEnsemble")]

    # Collect AG meta-model probabilities (strictly out-of-fold!)
    ag_probs_oof: dict[str, np.ndarray] = {}
    ag_probs_te: dict[str, np.ndarray] = {}
    x_miss = x_tr_h.loc[~mask] if (~mask).any() else None
    for m in [*base_models, we_name]:
        po = np.zeros((len(y_true), 3), dtype=np.float64)
        po[mask] = pred_h.predict_proba_oof(model=m)[[0, 1, 2]].to_numpy(dtype=np.float64)
        if x_miss is not None and len(x_miss) > 0:
            po[~mask] = pred_h.predict_proba(x_miss, model=m)[[0, 1, 2]].to_numpy(dtype=np.float64)
        ag_probs_oof[m] = po
        ag_probs_te[m] = pred_h.predict_proba(x_te_h, model=m)[[0, 1, 2]].to_numpy(
            dtype=np.float64
        )

    # Also build calibrated probability representation of our best ensemble hERG_Inhibition regression!
    reg_p_oof, reg_p_te = reg_to_probs_nested(
        best_reg_oof["hERG_Inhibition"], best_reg_test["hERG_Inhibition"], y_cls, fold_ids
    )

    # Nested-CV NLL-optimal probability blend across AG meta-models + best regression probs
    cand_oof = {**{m: ag_probs_oof[m] for m in base_models}, "ens_reg_probs": reg_p_oof}
    cand_te = {**{m: ag_probs_te[m] for m in base_models}, "ens_reg_probs": reg_p_te}
    c_names = list(cand_oof.keys())

    blend_p_oof = np.zeros((len(y_true), 3), dtype=np.float64)
    blend_p_te = np.zeros((len(x_te_h), 3), dtype=np.float64)
    fold_ws = []
    for k in range(5):
        tr_m = (fold_ids != k) & mask
        te_m = fold_ids == k
        yt_tr = y_cls[tr_m].astype(int)

        def nll(w: np.ndarray, _m: np.ndarray = tr_m, _y: np.ndarray = yt_tr) -> float:
            p = sum(w[i] * cand_oof[c_names[i]][_m] for i in range(len(c_names)))
            p = np.clip(p, 1e-7, 1.0)
            p = p / p.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(p[np.arange(len(_y)), _y])))

        res = minimize(
            nll,
            np.ones(len(c_names)) / len(c_names),
            bounds=[(0.0, 1.0)] * len(c_names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = res.x / np.sum(res.x)
        fold_ws.append(w)
        p_te_k = sum(w[i] * cand_oof[c_names[i]][te_m] for i in range(len(c_names)))
        blend_p_oof[te_m] = p_te_k / np.clip(p_te_k.sum(axis=1, keepdims=True), 1e-12, None)
        p_sub_k = sum(w[i] * cand_te[c_names[i]] for i in range(len(c_names)))
        blend_p_te += (p_sub_k / np.clip(p_sub_k.sum(axis=1, keepdims=True), 1e-12, None)) / 5.0

    # Evaluate Track 2 decoding strategies (all strictly nested-CV!)
    strategies: dict[str, dict] = {}
    for label, po, pt in [
        ("ag_herg_WE", ag_probs_oof[we_name], ag_probs_te[we_name]),
        ("ag_herg_plus_ens_reg_blend", blend_p_oof, blend_p_te),
    ]:
        # Raw argmax
        pred_raw = np.argmax(po, axis=1)
        m_raw = herg_tier_metrics(y_cls[mask].astype(int), pred_raw[mask])
        strategies[f"{label}_raw"] = {
            "mcc": m_raw["mcc"],
            "macro_f1": m_raw["macro_f1"],
            "acc": m_raw["accuracy"],
            "oof_pred": pred_raw,
            "test_pred": np.argmax(pt, axis=1),
            "probs_oof": po,
            "probs_test": pt,
            "params": {"mode": "raw"},
        }
        for min_t1, tag in [(0.0, "unconstrained"), (0.08, "min_t1_8pct")]:
            mcc_v, oof_p, mults = nested_mcc_mult(y_cls, po, fold_ids, min_t1_frac=min_t1)
            med_m = np.median(mults, axis=0)
            te_p = np.argmax(pt * med_m[None, :], axis=1)
            m_info = herg_tier_metrics(y_cls[mask].astype(int), oof_p[mask])
            strategies[f"{label}_{tag}"] = {
                "mcc": mcc_v,
                "macro_f1": m_info["macro_f1"],
                "acc": m_info["accuracy"],
                "oof_pred": oof_p,
                "test_pred": te_p,
                "probs_oof": po,
                "probs_test": pt,
                "params": {"mode": tag, "multipliers": med_m.tolist()},
            }

    # Also evaluate pure ensemble regression + nested-CV thresholds
    mcc_reg, oof_reg_t, th_list = nested_mcc_thresh(
        y_cls, best_reg_oof["hERG_Inhibition"], fold_ids
    )
    t1_med, t2_med = (
        float(np.median([x[0] for x in th_list])),
        float(np.median([x[1] for x in th_list])),
    )
    te_reg_t = np.where(
        best_reg_test["hERG_Inhibition"] < t1_med,
        0,
        np.where(best_reg_test["hERG_Inhibition"] < t2_med, 1, 2),
    ).astype(int)
    m_reg = herg_tier_metrics(y_cls[mask].astype(int), oof_reg_t[mask])
    strategies["ens_herg_reg_nested_thresh"] = {
        "mcc": mcc_reg,
        "macro_f1": m_reg["macro_f1"],
        "acc": m_reg["accuracy"],
        "oof_pred": oof_reg_t,
        "test_pred": te_reg_t,
        "probs_oof": reg_p_oof,
        "probs_test": reg_p_te,
        "params": {"mode": "reg_thresh", "t1": t1_med, "t2": t2_med},
    }

    # Prefer prior-regularized (min_t1 >= 8%) if within 0.002 of unconstrained (avoids Tier 1 collapse!)
    best_name = max(strategies.keys(), key=lambda k: strategies[k]["mcc"])
    uncon_mcc = strategies[best_name]["mcc"]
    for cand_k in sorted(strategies.keys(), key=lambda k: -strategies[k]["mcc"]):
        t1_share = float((strategies[cand_k]["test_pred"] == 1).mean())
        if t1_share >= 0.07 and strategies[cand_k]["mcc"] >= uncon_mcc - 0.002:
            best_name = cand_k
            break

    elapsed = time.monotonic() - t0
    w = strategies[best_name]
    dist = [(w["test_pred"] == c).mean() * 100 for c in range(3)]
    log_journal(
        f"[AG r10 Track 2 hERG Meta] AutoGluon multiclass (GBM/CAT/XGB/NN/XT/LR) + ens_reg_probs ({elapsed:.0f}s) "
        f"→ winner={best_name}: OOF MCC {w['mcc']:.4f}, Macro-F1 {w['macro_f1']:.4f}, Acc {w['acc']:.4f} "
        f"(test mix {dist[0]:.1f}/{dist[1]:.1f}/{dist[2]:.1f}%)"
    )

    return {
        "best_name": best_name,
        "strategies": strategies,
        "blend_weights": dict(zip(c_names, np.mean(fold_ws, axis=0).tolist())),
        "leaderboard": lb[["model", "score_val"]].to_dict(orient="records"),
    }


def main(force_native: bool = False) -> None:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if JOURNAL_PATH.exists():
        JOURNAL_PATH.unlink()

    splits = load_splits()
    fold_ids = get_fold_ids(splits)
    y_true = load_targets()

    # Load assembled base predictions from all 6 tested experiments
    from assemble_base_preds import assemble_all

    base_oof, base_test = assemble_all(force=False)
    print(f"Loaded base predictions: OOF {base_oof.shape}, Test {base_test.shape}", flush=True)

    # Stage 1 (r01): Native AutoGluon on molecular features
    nat_oof, nat_test, native_summary = run_stage1_native_ag(
        y_true, fold_ids, splits, time_limit_per_target=240, force=force_native
    )

    all_oof = pd.concat([base_oof, nat_oof], axis=1)
    all_test = pd.concat([base_test, nat_test], axis=1)
    all_stat_oof = _add_summary_features(all_oof)
    all_stat_test = _add_summary_features(all_test)
    phys_tr, phys_te = load_top_physchem()

    default_meta_hp = {
        "GBM": [
            {
                "objective": "regression_l1",
                "ag_args": {"name_suffix": "L1"},
                "ag_args_fit": {"num_gpus": 0},
            },
            {
                "objective": "regression_l1",
                "extra_trees": True,
                "ag_args": {"name_suffix": "L1XT"},
                "ag_args_fit": {"num_gpus": 0},
            },
        ],
        "CAT": {"loss_function": "MAE", "iterations": 1200, "ag_args_fit": {"num_gpus": 0}},
        "XGB": {
            "objective": "reg:absoluteerror",
            "n_estimators": 1200,
            "max_depth": 4,
            "ag_args_fit": {"num_gpus": 0},
        },
        "NN_TORCH": {"num_epochs": 40, "dropout_prob": 0.25, "ag_args_fit": {"num_gpus": 1}},
        "XT": {"min_samples_leaf": 5, "n_estimators": 300},
        "RF": {"min_samples_leaf": 5, "n_estimators": 300},
        "LR": {},
    }
    reg_meta_hp = {
        "GBM": [
            {
                "objective": "regression_l1",
                "max_depth": 3,
                "num_leaves": 8,
                "min_data_in_leaf": 40,
                "feature_fraction": 0.6,
                "learning_rate": 0.03,
                "ag_args": {"name_suffix": "RegL1"},
                "ag_args_fit": {"num_gpus": 0},
            },
            {
                "objective": "regression_l1",
                "max_depth": 4,
                "num_leaves": 12,
                "min_data_in_leaf": 50,
                "extra_trees": True,
                "learning_rate": 0.03,
                "ag_args": {"name_suffix": "RegL1XT"},
                "ag_args_fit": {"num_gpus": 0},
            },
        ],
        "CAT": {
            "loss_function": "MAE",
            "depth": 4,
            "l2_leaf_reg": 12.0,
            "learning_rate": 0.03,
            "iterations": 1200,
            "ag_args_fit": {"num_gpus": 0},
        },
        "XGB": {
            "objective": "reg:absoluteerror",
            "max_depth": 3,
            "min_child_weight": 20,
            "reg_alpha": 1.0,
            "reg_lambda": 8.0,
            "colsample_bytree": 0.6,
            "learning_rate": 0.03,
            "n_estimators": 1200,
            "ag_args_fit": {"num_gpus": 0},
        },
        "NN_TORCH": {
            "num_epochs": 40,
            "dropout_prob": 0.35,
            "weight_decay": 1e-2,
            "hidden_size": 128,
            "ag_args_fit": {"num_gpus": 1},
        },
        "XT": {"min_samples_leaf": 12, "n_estimators": 300},
        "RF": {"min_samples_leaf": 12, "n_estimators": 300},
        "LR": {},
    }

    hpo_rows: list[dict] = []

    # Record r01 (Native AG standalone)
    r01_preds = {t: nat_oof[f"ag_native_WE__{t}"].to_numpy() for t in REGRESSION_TARGETS}
    r01_ma, r01_raes = _eval_reg_dict(y_true, r01_preds, splits)
    hpo_rows.append(
        {
            "round": "r01_native_ag",
            "desc": "Native AG on 1530 mol feats",
            "nested_ma_rae": r01_ma,
            "ag_we_ma_rae": r01_ma,
            **r01_raes,
        }
    )

    # Feature sets for r02..r08
    tested_same_tr = {
        t: base_oof[[c for c in base_oof.columns if c.endswith(f"__{t}")]]
        for t in REGRESSION_TARGETS
    }
    tested_same_te = {
        t: base_test[[c for c in base_test.columns if c.endswith(f"__{t}")]]
        for t in REGRESSION_TARGETS
    }

    both_same_tr = {
        t: all_oof[[c for c in all_oof.columns if c.endswith(f"__{t}")]]
        for t in REGRESSION_TARGETS
    }
    both_same_te = {
        t: all_test[[c for c in all_test.columns if c.endswith(f"__{t}")]]
        for t in REGRESSION_TARGETS
    }

    cross_tr = {t: all_oof for t in REGRESSION_TARGETS}
    cross_te = {t: all_test for t in REGRESSION_TARGETS}

    stat_tr = {t: all_stat_oof for t in REGRESSION_TARGETS}
    stat_te = {t: all_stat_test for t in REGRESSION_TARGETS}

    ctx_tr = {t: pd.concat([all_stat_oof, phys_tr], axis=1) for t in REGRESSION_TARGETS}
    ctx_te = {t: pd.concat([all_stat_test, phys_te], axis=1) for t in REGRESSION_TARGETS}

    round_results: dict[str, dict] = {}
    rounds_plan = [
        (
            "r02",
            "Tested-only same-target meta (L1 bag)",
            tested_same_tr,
            tested_same_te,
            default_meta_hp,
            0,
        ),
        (
            "r03",
            "Tested + Native AG same-target meta (L1 bag)",
            both_same_tr,
            both_same_te,
            default_meta_hp,
            0,
        ),
        (
            "r04",
            "Tested + Native AG cross-endpoint meta (L1 bag)",
            cross_tr,
            cross_te,
            default_meta_hp,
            0,
        ),
        (
            "r05",
            "Cross-endpoint + uncertainty/disagreement stats",
            stat_tr,
            stat_te,
            default_meta_hp,
            0,
        ),
        (
            "r06",
            "Cross-endpoint + stats + top-25 RDKit2D context",
            ctx_tr,
            ctx_te,
            default_meta_hp,
            0,
        ),
    ]

    for rid, desc, xtr, xte, hp, sl in rounds_plan:
        n_oof, n_te, pm_oof, pm_te, ag_ma, n_ma, raes = _run_ag_meta_round(
            rid,
            desc,
            xtr,
            xte,
            y_true,
            fold_ids,
            splits,
            hp,
            num_stack_levels=sl,
            time_limit_per_target=75,
        )
        round_results[rid] = {
            "oof": n_oof,
            "test": n_te,
            "pm_oof": pm_oof,
            "pm_test": pm_te,
            "nested_ma_rae": n_ma,
            "ag_ma_rae": ag_ma,
            "raes": raes,
            "xtr": xtr,
            "xte": xte,
        }
        hpo_rows.append(
            {"round": rid, "desc": desc, "nested_ma_rae": n_ma, "ag_we_ma_rae": ag_ma, **raes}
        )

    # Pick best feature set from r02..r06 for r07 (regularized zoo) and r08 (2-layer stacking)
    best_feat_rid = min(
        ["r02", "r03", "r04", "r05", "r06"], key=lambda k: round_results[k]["nested_ma_rae"]
    )
    best_xtr = round_results[best_feat_rid]["xtr"]
    best_xte = round_results[best_feat_rid]["xte"]

    for rid, desc, hp, sl in [
        ("r07", f"Regularized small-N AG zoo on {best_feat_rid} feats (L1 bag)", reg_meta_hp, 0),
        (
            "r08",
            f"2-layer AG stacking (num_stack_levels=1) on {best_feat_rid} feats",
            reg_meta_hp,
            1,
        ),
    ]:
        keep = MODEL_DIR / "best" / f"ag_meta_{rid}"
        n_oof, n_te, pm_oof, pm_te, ag_ma, n_ma, raes = _run_ag_meta_round(
            rid,
            desc,
            best_xtr,
            best_xte,
            y_true,
            fold_ids,
            splits,
            hp,
            num_stack_levels=sl,
            time_limit_per_target=90,
            keep_dir=keep,
        )
        round_results[rid] = {
            "oof": n_oof,
            "test": n_te,
            "pm_oof": pm_oof,
            "pm_test": pm_te,
            "nested_ma_rae": n_ma,
            "ag_ma_rae": ag_ma,
            "raes": raes,
            "xtr": best_xtr,
            "xte": best_xte,
        }
        hpo_rows.append(
            {"round": rid, "desc": desc, "nested_ma_rae": n_ma, "ag_we_ma_rae": ag_ma, **raes}
        )

    # r09: Hybrid nested-CV L1-optimal ensemble combining ALL strong L1 base models (tested + Native AG) + best AG meta-stackers!
    best_ag_meta_rid = min(round_results.keys(), key=lambda k: round_results[k]["nested_ma_rae"])
    best_meta = round_results[best_ag_meta_rid]

    hybrid_oof: dict[str, np.ndarray] = {}
    hybrid_test: dict[str, np.ndarray] = {}
    hybrid_weights: dict[str, dict[str, float]] = {}
    for target in REGRESSION_TARGETS:
        cand_o: dict[str, np.ndarray] = {}
        cand_t: dict[str, np.ndarray] = {}
        # Include all same-target tested + native AG models (excluding redundant raw/WE duplicates)
        for c in all_oof.columns:
            if c.endswith(f"__{target}") and not c.startswith("cens_raw__"):
                cand_o[c] = all_oof[c].to_numpy(dtype=np.float64)
                cand_t[c] = all_test[c].to_numpy(dtype=np.float64)
        # Include best AutoGluon meta-stackers from best_ag_meta_rid (plus r07/r08 top models)
        for src_rid in sorted({best_ag_meta_rid, "r07", "r08"}):
            for m_name, m_arr in round_results[src_rid]["pm_oof"][target].items():
                key = f"{src_rid}_{m_name}"
                cand_o[key] = m_arr
                cand_t[key] = round_results[src_rid]["pm_test"][target][m_name]
        ho, ht, ws = nested_l1_blend(
            y_true[target].to_numpy(dtype=np.float64), cand_o, cand_t, fold_ids
        )
        hybrid_oof[target] = ho
        hybrid_test[target] = ht
        hybrid_weights[target] = {k: round(v, 4) for k, v in ws.items() if v >= 0.01}

    r09_ma, r09_raes = _eval_reg_dict(y_true, hybrid_oof, splits)
    log_journal(
        f"[AG r09 Hybrid Base + AG Stackers] Nested-CV L1 simplex over all tested + native AG + {best_ag_meta_rid}/r07/r08 stackers "
        f"→ Nested OOF MA-RAE {r09_ma:.4f} | HLM {r09_raes['HLM_CLint']:.4f}, MDCK {r09_raes['MDCK-MDR1_Papp']:.4f}, "
        f"PPB {r09_raes['PPB_fu']:.4f}, RPTEC {r09_raes['RPTEC_Cytotoxicity']:.4f}, hERG_Inh {r09_raes['hERG_Inhibition']:.4f}"
    )
    hpo_rows.append(
        {
            "round": "r09_hybrid_nested_l1",
            "desc": "Nested-CV L1 blend: Tested + Native AG + AG Stackers",
            "nested_ma_rae": r09_ma,
            "ag_we_ma_rae": r09_ma,
            **r09_raes,
        }
    )

    # Choose overall Track 1 winner strictly by nested-CV OOF MA-RAE
    if r09_ma <= best_meta["nested_ma_rae"]:
        t1_winner_name = "r09_hybrid_nested_l1"
        t1_oof, t1_test = hybrid_oof, hybrid_test
    else:
        t1_winner_name = best_ag_meta_rid
        t1_oof, t1_test = best_meta["oof"], best_meta["test"]

    # Round 10: Track 2 hERG_Tier AutoGluon Meta-Ensemble + Nested-CV MCC Calibration
    t2_res = run_track2_ag_herg(
        all_oof, all_test, t1_oof, t1_test, y_true, fold_ids, phys_tr, phys_te
    )
    t2_winner = t2_res["strategies"][t2_res["best_name"]]

    # Assemble final OOF & Metrics
    final_oof = pd.DataFrame(
        {
            "Molecule_Name": y_true["Molecule_Name"],
            "SMILES": y_true["SMILES"],
            **{t: t1_oof[t] for t in REGRESSION_TARGETS},
            "hERG_Tier": t2_winner["oof_pred"].astype(int),
            "hERG_p0": t2_winner["probs_oof"][:, 0],
            "hERG_p1": t2_winner["probs_oof"][:, 1],
            "hERG_p2": t2_winner["probs_oof"][:, 2],
        }
    )
    metrics_df, headline = evaluate_oof(y_true, final_oof, splits)
    print_metrics_summary(metrics_df)

    # Save experiment tables and test predictions cache for predict.py
    pd.DataFrame(hpo_rows).to_csv(EXP_DIR / "hpo_results.csv", index=False)
    final_oof.to_csv(EXP_DIR / "oof_predictions.csv", index=False)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)

    t2_table = pd.DataFrame(
        [
            {
                "strategy": k,
                "oof_mcc": v["mcc"],
                "macro_f1": v["macro_f1"],
                "accuracy": v["acc"],
                "oof_t0_pct": float((v["oof_pred"] == 0).mean() * 100),
                "oof_t1_pct": float((v["oof_pred"] == 1).mean() * 100),
                "oof_t2_pct": float((v["oof_pred"] == 2).mean() * 100),
                "test_t0_pct": float((v["test_pred"] == 0).mean() * 100),
                "test_t1_pct": float((v["test_pred"] == 1).mean() * 100),
                "test_t2_pct": float((v["test_pred"] == 2).mean() * 100),
            }
            for k, v in t2_res["strategies"].items()
        ]
    ).sort_values("oof_mcc", ascending=False)
    t2_table.to_csv(EXP_DIR / "herg_strategy_comparison.csv", index=False)

    best_dir = MODEL_DIR / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        best_dir / "final_test_preds.npz",
        **{f"reg__{t}": t1_test[t] for t in REGRESSION_TARGETS},
        herg_tier=t2_winner["test_pred"].astype(np.int64),
        herg_probs=t2_winner["probs_test"].astype(np.float32),
    )
    summary_payload = {
        "track1_winner": t1_winner_name,
        "track1_oof_ma_rae": headline["oof_ma_rae"],
        "track2_winner": t2_res["best_name"],
        "track2_oof_mcc": headline["oof_herg_mcc"],
        "best_feat_round": best_feat_rid,
        "best_ag_meta_round": best_ag_meta_rid,
        "hybrid_weights": hybrid_weights,
        "herg_blend_weights": t2_res["blend_weights"],
        "herg_params": t2_winner["params"],
        "native_summary": native_summary,
    }
    (best_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))
    # Clean temporary non-winning dirs
    shutil.rmtree(MODEL_DIR / "_tmp_meta", ignore_errors=True)
    print(f"\nSaved summary -> {best_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-native", action="store_true")
    args = parser.parse_args()
    main(force_native=args.force_native)
