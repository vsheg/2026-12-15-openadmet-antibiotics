"""Train 5-fold Murcko scaffold-CV AutoGluon ensemble with GNINA + docked DrugCLIP/Uni-Mol2 1.1B."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config

_EXP_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    Path(__file__).resolve().parent.name,
    "2026-12-16-protein-similarity-sand-drugclip",
    "2026-12-17-unimol2-1b",
    "2026-12-17-autogluon-scaffold-cv-5h",
):
    _p = str(_EXP_ROOT / _sub)
    if _p not in sys.path:
        sys.path.append(_p)

from custom_models import ChempropMPNNModel, OrdinalLGBMModel, TanimotoKernelModel
from docking_featurizers import (
    UniMol2DockedResMLPModel,
    get_docking_cache,
    make_full_feature_generator,
)
from protein_featurizers import get_protein_sim_cache
from unimol2_featurizer import get_unimol2_cache
from unimol2_mlp_model import UniMol2ResMLPModel

from src.ag_featurizers import get_smiles_cache
from src.ag_multilabel import MultilabelPredictor
from src.config import ID_COL, LOG10_TARGETS, MODELS_DIR, RAW_DATA_DIR, SMILES_COL
from src.metrics import evaluate_oof, print_metrics_summary
from src.resources import wait_for_resources
from src.splits import load_splits

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "gnina_docking_poses_ensemble"
PRESET = "best_quality"
TIME_LIMIT_PER_LABEL = 2400  # Default 4.0h total; overridden by --time-limit to fit 12h deadline

LABELS = [
    "hERG_Inhibition",
    "RPTEC_Cytotoxicity",
    "PPB_fu",
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "hERG_Tier",
]
PROBLEM_TYPES = [
    "regression",
    "regression",
    "regression",
    "regression",
    "regression",
    "multiclass",
]
EVAL_METRICS = [
    "mean_absolute_error",
    "mean_absolute_error",
    "mean_absolute_error",
    "mean_absolute_error",
    "mean_absolute_error",
    "mcc",
]


def build_hyperparameters(target: str) -> dict:
    """AutoGluon zeroshot GPU portfolio + 5 custom AbstractModel configs (no LR)."""
    hp = get_hyperparameter_config("zeroshot")
    hp.pop("FASTAI", None)
    hp[UniMol2ResMLPModel] = [
        {
            "hidden_dim": 512,
            "depth": 3,
            "dropout": 0.35,
            "lr": 1e-3,
            "seeds": (42, 43),
            "ag_args": {"name_suffix": "512x3", "priority": 200, "valid_stacker": False},
        }
    ]
    hp[UniMol2DockedResMLPModel] = [
        {
            "hidden_dim": 512,
            "depth": 3,
            "dropout": 0.40,
            "lr": 8e-4,
            "seeds": (42, 43),
            "ag_args": {"name_suffix": "512x3", "priority": 200, "valid_stacker": False},
        }
    ]
    hp[ChempropMPNNModel] = [
        {
            "use_chemeleon": False,
            "loss": "mae",
            "hidden_dim": 512,
            "lr": 1e-3,
            "ag_args": {"name_suffix": "Scratch", "priority": 200, "valid_stacker": False},
        },
        {
            "use_chemeleon": True,
            "loss": "mae",
            "hidden_dim": 1024,
            "lr": 3e-4,
            "ag_args": {"name_suffix": "CheMeleon", "priority": 200, "valid_stacker": False},
        },
        {
            "use_chemeleon": True,
            "loss": "bounded_mae",
            "target_name": target,
            "hidden_dim": 1024,
            "lr": 3e-4,
            "ag_args": {
                "name_suffix": "CheMeleonBounded",
                "priority": 200,
                "valid_stacker": False,
                "problem_types": ["regression"],
            },
        },
    ]
    hp[TanimotoKernelModel] = [
        {
            "estimator": "svr",
            "ag_args": {"name_suffix": "SVR", "priority": 200, "valid_stacker": False},
        },
        {
            "estimator": "krr",
            "ag_args": {
                "name_suffix": "KRR",
                "priority": 200,
                "valid_stacker": False,
                "problem_types": ["regression"],
            },
        },
    ]
    hp[OrdinalLGBMModel] = [
        {
            "ag_args": {
                "name": "OrdinalLGBM",
                "priority": 200,
                "valid_stacker": False,
                "problem_types": ["multiclass"],
            }
        }
    ]
    return hp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit", type=int, default=TIME_LIMIT_PER_LABEL)
    args = parser.parse_args()

    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
    os.environ["HOME"] = "/tmp"
    if not args.resume and MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR, ignore_errors=True)

    splits = load_splits()
    train_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")

    fold_id = np.full(len(train_raw), -1, dtype=int)
    for k, s in enumerate(splits):
        fold_id[s["test"]] = k
    assert (fold_id >= 0).all()

    train_df = train_raw[[SMILES_COL, *LABELS]].copy()
    for c in LOG10_TARGETS:
        train_df[c] = np.log10(train_df[c])
    train_df["scaffold_fold"] = fold_id

    get_smiles_cache()
    get_protein_sim_cache()
    get_unimol2_cache()
    get_docking_cache()
    r = wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=80.0)
    print(
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] AutoGluon MultilabelPredictor "
        f"(groups='scaffold_fold', 5-fold frozen Murcko scaffold CV, 15 composable FeatureGenerators "
        f"[12 prior + GNINA 40-pose + Docked DrugCLIP + Docked Uni-Mol2 1.1B] + 5 custom AbstractModels), "
        f"time_limit={args.time_limit}s/label x {len(LABELS)} = {args.time_limit * len(LABELS) / 3600:.2f}h "
        f"(RAM={r['ram_pct']:.1f}%, VRAM={r['gpu_vram_used_gb']:.1f}GB)",
        flush=True,
    )

    multi = MultilabelPredictor(
        labels=LABELS,
        problem_types=PROBLEM_TYPES,
        eval_metrics=EVAL_METRICS,
        path=MODEL_DIR,
        consider_labels_correlation=True,
        groups="scaffold_fold",
        verbosity=1,
    ).fit(
        train_data=train_df,
        feature_generator_fn=make_full_feature_generator,
        hyperparameters_fn=build_hyperparameters,
        time_limit_per_label=args.time_limit,
        resume=args.resume,
        presets=PRESET,
        num_bag_folds=5,
        num_bag_sets=1,
        num_stack_levels=1,
        dynamic_stacking=False,
        num_gpus=1,
        ag_args_fit={"num_gpus": 1},
    )

    assert multi.oof_predictions is not None
    oof_df = pd.concat(
        [
            train_raw[[ID_COL, SMILES_COL]].reset_index(drop=True),
            multi.oof_predictions.reset_index(drop=True),
        ],
        axis=1,
    )
    metrics_df, headline = evaluate_oof(train_df, oof_df, splits)
    print_metrics_summary(metrics_df)

    oof_df.to_csv(EXP_DIR / "oof_predictions.csv", index=False)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)
    (MODEL_DIR / "summary.json").write_text(
        json.dumps(
            {
                "preset": PRESET,
                "cv": "5-fold frozen Murcko scaffold (groups='scaffold_fold')",
                "num_bag_folds": 5,
                "num_stack_levels": 1,
                "labels_order": LABELS,
                "consider_labels_correlation": True,
                "time_limit_per_label": args.time_limit,
                "headline": headline,
                "targets": multi.fit_summary,
                "leaderboards": multi.leaderboards,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
