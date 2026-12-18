"""Train 12h 5-fold Murcko scaffold-CV AutoGluon ensemble with Tabular Foundation Models (TFMs)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

from src.config import ID_COL, LOG10_TARGETS, MODELS_DIR, RAW_DATA_DIR, SMILES_COL

# Configure offline workspace caches and disable torch.compile before importing AutoGluon / TFMs
_EXT_ROOT = (MODELS_DIR / "external").resolve()
os.environ["HF_HOME"] = str(_EXT_ROOT / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_EXT_ROOT / "hf_cache" / "hub")
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(_EXT_ROOT / "tabpfn_cache")
os.environ["XDG_CACHE_HOME"] = str(_EXT_ROOT / "xdg_cache")
os.environ["TABICL_CACHE_DIR"] = str(_EXT_ROOT / "xdg_cache" / "tabicl")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["HOME"] = "/tmp"

import numpy as np
import pandas as pd
from autogluon.tabular.configs.hyperparameter_configs import (
    get_hyperparameter_config,
    hyperparameter_config_dict,
)

_EXP_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    "2026-12-18-gnina-docking-poses-ensemble",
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
from src.metrics import evaluate_oof, print_metrics_summary
from src.resources import wait_for_resources
from src.splits import load_splits

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "autogluon_tfm_ensemble"
PRESET = "best_quality"
TIME_LIMIT_PER_LABEL = 7200  # 2.0h/label x 6 targets = 12.0h total budget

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


def _has_nori_cache() -> bool:
    nori_snaps = list((_EXT_ROOT / "hf_cache" / "hub").glob("models--Synthefy--Nori-30M/snapshots/*/nori.pt"))
    return len(nori_snaps) > 0


def build_hyperparameters(target: str) -> dict:
    """Tabular Foundation Models (TFMs) + 5 custom domain AbstractModels + AutoGluon GPU zeroshot."""
    hp = get_hyperparameter_config("zeroshot")
    hp.pop("FASTAI", None)

    tabfm_gpu = hyperparameter_config_dict["zeroshot_2025_12_18_gpu"]
    comm_2026 = hyperparameter_config_dict["commercial_2026_08_05"]

    # ── 1. Tabular Foundation Models (Priority 150-190: run cleanly at L1 and L2!) ──
    # Explicitly drop raw SMILES object/text column via ag.* params_aux (keep it for Chemprop/UniMol2/Tanimoto)
    num_only = {
        "ag.valid_raw_types": ["bool", "int", "float", "category"],
        "ag.ignored_type_group_raw": ["object"],
        "ag.ignored_type_group_special": ["text"],
    }
    hp["TABPFN-3"] = [
        {**num_only, "ag_args": {"name_suffix": "_v3", "priority": 190}},
    ]
    hp["TABPFN-2.6"] = [
        {**num_only, "ag_args": {"name_suffix": "_v26", "priority": 185}},
    ]
    hp["REALTABPFN-V2.5"] = [
        {**num_only, "ag_args": {"name_suffix": "_v25", "priority": 180}},
    ]
    hp["TABICL"] = [
        {
            **num_only,
            "batch_size": 1,
            "ag.max_gpu_memory_usage_ratio": 20.0,
            "ag_args": {"name_suffix": "v2", "priority": 175},
        },
    ]
    hp["TABDPT-TURBO"] = [
        {**num_only, "ag_args": {"name_suffix": "_turbo", "priority": 170}},
    ]
    # Add 2 diverse TabArena TabDPT configs (PCA + quantile-uniform subsample)
    tabdpt_cfgs = []
    for idx, cfg in enumerate(tabfm_gpu["TABDPT"][:2]):
        c = {**num_only, **cfg}
        c["ag_args"] = {**c.get("ag_args", {}), "priority": 165 - idx}
        tabdpt_cfgs.append(c)
    hp["TABDPT"] = tabdpt_cfgs

    if _has_nori_cache():
        hp["NORI"] = [
            {
                **num_only,
                "model": "nori-30m",
                "ag_args": {
                    "name_suffix": "-30M",
                    "priority": 162,
                    "problem_types": ["regression"],
                },
            }
        ]

    # TabArena TabM (all 5 BatchEnsemble PWL tabular DL configs) & RealMLP (default + TabArena _r9)
    tabm_cfgs = []
    for idx, cfg in enumerate(tabfm_gpu["TABM"]):
        c = {**num_only, **cfg}
        c["ag_args"] = {**c.get("ag_args", {}), "priority": 160 - idx}
        tabm_cfgs.append(c)
    hp["TABM"] = tabm_cfgs

    realmlp_cfg = {**num_only, **comm_2026["REALMLP"][0]}
    realmlp_cfg.pop("ag.min_rows", None)
    realmlp_cfg["ag_args"] = {**realmlp_cfg.get("ag_args", {}), "priority": 154}
    hp["REALMLP"] = [
        realmlp_cfg,
        {**num_only, "ag_args": {"name_suffix": "_default", "priority": 153}},
    ]

    # ── 2. Domain-specific 3D / Docking / Graph / Kernel AbstractModels (L1 experts) ──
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
    hp[UniMol2ResMLPModel] = [
        {
            "hidden_dim": 512,
            "depth": 3,
            "dropout": 0.35,
            "lr": 1e-3,
            "seeds": (42, 43),
            "ag_args": {"name_suffix": "512x3", "priority": 198, "valid_stacker": False},
        }
    ]
    hp[ChempropMPNNModel] = [
        {
            "use_chemeleon": False,
            "loss": "mae",
            "hidden_dim": 512,
            "lr": 1e-3,
            "ag_args": {"name_suffix": "Scratch", "priority": 196, "valid_stacker": False},
        },
        {
            "use_chemeleon": True,
            "loss": "mae",
            "hidden_dim": 1024,
            "lr": 3e-4,
            "ag_args": {"name_suffix": "CheMeleon", "priority": 196, "valid_stacker": False},
        },
        {
            "use_chemeleon": True,
            "loss": "bounded_mae",
            "target_name": target,
            "hidden_dim": 1024,
            "lr": 3e-4,
            "ag_args": {
                "name_suffix": "CheMeleonBounded",
                "priority": 196,
                "valid_stacker": False,
                "problem_types": ["regression"],
            },
        },
    ]
    hp[TanimotoKernelModel] = [
        {
            "estimator": "svr",
            "ag_args": {"name_suffix": "SVR", "priority": 194, "valid_stacker": False},
        },
        {
            "estimator": "krr",
            "ag_args": {
                "name_suffix": "KRR",
                "priority": 194,
                "valid_stacker": False,
                "problem_types": ["regression"],
            },
        },
    ]
    hp[OrdinalLGBMModel] = [
        {
            "ag_args": {
                "name": "OrdinalLGBM",
                "priority": 194,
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
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] AutoGluon TFM MultilabelPredictor "
        f"(groups='scaffold_fold', 5-fold frozen Murcko scaffold CV, 15 composable FeatureGenerators + "
        f"TFMs [TabPFN-3, TabPFN-2.6, TabPFN-2.5, TabICL v2, TabDPT-Turbo, TabDPT, "
        f"{'Nori-30M, ' if _has_nori_cache() else ''}TabM, RealMLP] + 5 custom AbstractModels), "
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
