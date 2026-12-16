import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import matthews_corrcoef

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary
from src.resources import get_resources, wait_for_resources
from src.splits import load_splits

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_THREADS = 6
N_TRIALS = 10
SEED = 42

EXP_DIR = Path(__file__).resolve().parent
MODEL_OUT_DIR = MODELS_DIR / "gbdt_fp_rdkit2d"


def log_resources(tag: str) -> None:
    r = get_resources()
    print(
        f"[{tag}] CPU={r['cpu_pct']:.1f}% | RAM={r['ram_pct']:.1f}% "
        f"({r['ram_avail_gb']:.1f}GB free) | GPU_VRAM={r['gpu_vram_pct']:.1f}%",
        flush=True,
    )


def build_feature_matrices(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "cnt": np.hstack(
            [feats["train_morgan_cnt"], feats["train_maccs"], feats["train_rdkit2d"]]
        ),
        "bin": np.hstack(
            [feats["train_morgan_bin"], feats["train_maccs"], feats["train_rdkit2d"]]
        ),
    }


def prepare_targets(df: pd.DataFrame) -> pd.DataFrame:
    y_df = df[REGRESSION_TARGETS + ["hERG_Tier"]].copy()
    for col in LOG10_TARGETS:
        y_df[col] = np.log10(y_df[col].to_numpy(dtype=float))
    return y_df


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    return float(np.abs(yt - yp).sum() / np.abs(yt - yt.mean()).sum())


def run_lgb_reg_cv(
    X: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    targets: list[str],
    params: dict,
    save_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    n = len(X)
    oofs: dict[str, np.ndarray] = {}
    raes: list[float] = []
    lgb_params = {k: v for k, v in params.items() if k != "morgan_type"}

    for target in targets:
        y = y_df[target].to_numpy(dtype=float)
        oof = np.full(n, np.nan, dtype=float)
        for k, s in enumerate(splits):
            tr = [i for i in s["train"] if np.isfinite(y[i])]
            va = [i for i in s["val"] if np.isfinite(y[i])]
            te = s["test"]
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=2500,
                subsample_freq=1,
                n_jobs=N_THREADS,
                random_state=SEED + k,
                verbose=-1,
                **lgb_params,
            )
            model.fit(
                X[tr],
                y[tr],
                eval_X=X[va],
                eval_y=y[va],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof[te] = model.predict(X[te])
            if save_dir is not None:
                joblib.dump(model, save_dir / f"lgb_{target}_fold{k}.joblib")
        oofs[target] = oof
        if target in SUBMISSION_REGRESSION_TARGETS:
            raes.append(compute_rae(y, oof))

    return oofs, float(np.mean(raes)) if raes else float("nan")


def run_lgb_cls_cv(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    save_dir: Path | None = None,
) -> tuple[np.ndarray, float]:
    n = len(X)
    oof_probs = np.zeros((n, 3), dtype=float)
    lgb_params = {k: v for k, v in params.items() if k != "morgan_type"}

    for k, s in enumerate(splits):
        tr = [i for i in s["train"] if np.isfinite(y[i])]
        va = [i for i in s["val"] if np.isfinite(y[i])]
        te = s["test"]
        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=2500,
            subsample_freq=1,
            n_jobs=N_THREADS,
            random_state=SEED + k,
            verbose=-1,
            **lgb_params,
        )
        model.fit(
            X[tr],
            y[tr].astype(int),
            eval_X=X[va],
            eval_y=y[va].astype(int),
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_probs[te] = model.predict_proba(X[te])
        if save_dir is not None:
            joblib.dump(model, save_dir / f"lgb_hERG_Tier_fold{k}.joblib")

    mask = np.isfinite(y)
    mcc = float(matthews_corrcoef(y[mask].astype(int), oof_probs[mask].argmax(axis=1)))
    return oof_probs, mcc


def run_cb_reg_cv(
    X: np.ndarray,
    y_df: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    targets: list[str],
    params: dict,
    save_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    n = len(X)
    oofs: dict[str, np.ndarray] = {}
    raes: list[float] = []
    cb_params = {k: v for k, v in params.items() if k != "morgan_type"}

    for target in targets:
        y = y_df[target].to_numpy(dtype=float)
        oof = np.full(n, np.nan, dtype=float)
        for k, s in enumerate(splits):
            tr = [i for i in s["train"] if np.isfinite(y[i])]
            va = [i for i in s["val"] if np.isfinite(y[i])]
            te = s["test"]
            model = CatBoostRegressor(
                loss_function="MAE",
                eval_metric="MAE",
                iterations=1500,
                bootstrap_type="Bernoulli",
                thread_count=N_THREADS,
                task_type="CPU",
                random_seed=SEED + k,
                verbose=0,
                allow_writing_files=False,
                **cb_params,
            )
            model.fit(
                X[tr], y[tr], eval_set=(X[va], y[va]), early_stopping_rounds=80, verbose=False
            )
            oof[te] = model.predict(X[te])
            if save_dir is not None:
                model.save_model(str(save_dir / f"cb_{target}_fold{k}.cbm"))
        oofs[target] = oof
        if target in SUBMISSION_REGRESSION_TARGETS:
            raes.append(compute_rae(y, oof))

    return oofs, float(np.mean(raes)) if raes else float("nan")


def run_cb_cls_cv(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[dict[str, list[int]]],
    params: dict,
    save_dir: Path | None = None,
) -> tuple[np.ndarray, float]:
    n = len(X)
    oof_probs = np.zeros((n, 3), dtype=float)
    cb_params = {k: v for k, v in params.items() if k != "morgan_type"}
    if cb_params.get("auto_class_weights") == "None":
        cb_params["auto_class_weights"] = None

    for k, s in enumerate(splits):
        tr = [i for i in s["train"] if np.isfinite(y[i])]
        va = [i for i in s["val"] if np.isfinite(y[i])]
        te = s["test"]
        model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=1500,
            bootstrap_type="Bernoulli",
            thread_count=N_THREADS,
            task_type="CPU",
            random_seed=SEED + k,
            verbose=0,
            allow_writing_files=False,
            **cb_params,
        )
        model.fit(
            X[tr],
            y[tr].astype(int),
            eval_set=(X[va], y[va].astype(int)),
            early_stopping_rounds=80,
            verbose=False,
        )
        oof_probs[te] = model.predict_proba(X[te])
        if save_dir is not None:
            model.save_model(str(save_dir / f"cb_hERG_Tier_fold{k}.cbm"))

    mask = np.isfinite(y)
    mcc = float(matthews_corrcoef(y[mask].astype(int), oof_probs[mask].argmax(axis=1)))
    return oof_probs, mcc


def tune_thresholds_grid(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    best_mcc = -2.0
    best_pair = (30.0, 70.0)
    for t1 in np.arange(14.0, 48.0, 2.0):
        for t2 in np.arange(max(t1 + 6.0, 44.0), 86.0, 2.0):
            mcc = matthews_corrcoef(y_true, derive_herg_tier(y_pred, t1, t2))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(t1), float(t2))
    t1_c, t2_c = best_pair
    for t1 in np.arange(max(5.0, t1_c - 2.0), t1_c + 2.5, 0.5):
        for t2 in np.arange(max(t1 + 4.0, t2_c - 2.0), t2_c + 2.5, 0.5):
            mcc = matthews_corrcoef(y_true, derive_herg_tier(y_pred, t1, t2))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(t1), float(t2))
    return best_pair


def nested_cv_reg_thresholds(
    y_tier: np.ndarray,
    y_inh_pred: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, float, list[tuple[float, float]], tuple[float, float]]:
    n = len(y_tier)
    oof_tiers = np.zeros(n, dtype=int)
    fold_thresholds: list[tuple[float, float]] = []
    valid = np.isfinite(y_tier)

    for s in splits:
        te = np.asarray(s["test"])
        other_mask = valid.copy()
        other_mask[te] = False
        t1, t2 = tune_thresholds_grid(y_tier[other_mask].astype(int), y_inh_pred[other_mask])
        fold_thresholds.append((t1, t2))
        oof_tiers[te] = derive_herg_tier(y_inh_pred[te], t1, t2)

    mcc = float(matthews_corrcoef(y_tier[valid].astype(int), oof_tiers[valid]))
    full_t = (
        float(np.mean([p[0] for p in fold_thresholds])),
        float(np.mean([p[1] for p in fold_thresholds])),
    )
    return oof_tiers, mcc, fold_thresholds, full_t


def tune_class_multipliers(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_mcc = -2.0
    best_pair = (1.0, 1.0)
    for m1 in np.arange(0.6, 2.25, 0.15):
        for m2 in np.arange(0.6, 2.25, 0.15):
            scaled = probs * np.array([1.0, m1, m2])
            mcc = matthews_corrcoef(y_true, scaled.argmax(axis=1))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(m1), float(m2))
    m1_c, m2_c = best_pair
    for m1 in np.arange(max(0.2, m1_c - 0.15), m1_c + 0.16, 0.05):
        for m2 in np.arange(max(0.2, m2_c - 0.15), m2_c + 0.16, 0.05):
            scaled = probs * np.array([1.0, m1, m2])
            mcc = matthews_corrcoef(y_true, scaled.argmax(axis=1))
            if mcc > best_mcc:
                best_mcc = mcc
                best_pair = (float(m1), float(m2))
    return best_pair


def nested_cv_cls_multipliers(
    y_tier: np.ndarray,
    probs: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, float, list[tuple[float, float]], tuple[float, float]]:
    n = len(y_tier)
    oof_tiers = np.zeros(n, dtype=int)
    fold_mults: list[tuple[float, float]] = []
    valid = np.isfinite(y_tier)

    for s in splits:
        te = np.asarray(s["test"])
        other_mask = valid.copy()
        other_mask[te] = False
        m1, m2 = tune_class_multipliers(y_tier[other_mask].astype(int), probs[other_mask])
        fold_mults.append((m1, m2))
        oof_tiers[te] = (probs[te] * np.array([1.0, m1, m2])).argmax(axis=1)

    mcc = float(matthews_corrcoef(y_tier[valid].astype(int), oof_tiers[valid]))
    full_m = (
        float(np.mean([p[0] for p in fold_mults])),
        float(np.mean([p[1] for p in fold_mults])),
    )
    return oof_tiers, mcc, fold_mults, full_m


def nested_cv_blend_regression(
    y_df: pd.DataFrame,
    lgb_oofs: dict[str, np.ndarray],
    cb_oofs: dict[str, np.ndarray],
    splits: list[dict[str, list[int]]],
    targets: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    weights_grid = np.linspace(0.0, 1.0, 21)
    blended: dict[str, np.ndarray] = {}
    mean_weights: dict[str, float] = {}

    for target in targets:
        y = y_df[target].to_numpy(dtype=float)
        valid = np.isfinite(y)
        oof = np.full(len(y), np.nan, dtype=float)
        fold_ws: list[float] = []
        for s in splits:
            te = np.asarray(s["test"])
            other = valid.copy()
            other[te] = False
            best_w = 0.5
            best_rae = float("inf")
            for w in weights_grid:
                pred = w * lgb_oofs[target][other] + (1.0 - w) * cb_oofs[target][other]
                rae = compute_rae(y[other], pred)
                if rae < best_rae:
                    best_rae = rae
                    best_w = float(w)
            fold_ws.append(best_w)
            oof[te] = best_w * lgb_oofs[target][te] + (1.0 - best_w) * cb_oofs[target][te]
        blended[target] = oof
        mean_weights[target] = float(np.mean(fold_ws))

    return blended, mean_weights


def run_hpo() -> None:
    wait_for_resources(max_ram_pct=80.0)
    log_resources("start")

    train_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    splits = load_splits()
    feats = load_or_build_features()
    X_map = build_feature_matrices(feats)
    y_df = prepare_targets(train_df)
    y_tier = y_df["hERG_Tier"].to_numpy(dtype=float)

    hpo_rows: list[dict] = []

    def record_trial(
        study_name: str,
        model_name: str,
        track: str,
        trial_num: int,
        metric_name: str,
        val: float,
        best_so_far: float,
        dt: float,
        params: dict,
    ) -> None:
        hpo_rows.append(
            {
                "study": study_name,
                "model": model_name,
                "track": track,
                "trial": trial_num,
                "metric_name": metric_name,
                "metric_value": val,
                "best_so_far": best_so_far,
                "duration_s": round(dt, 2),
                "params_json": json.dumps(params, sort_keys=True),
            }
        )
        print(
            f"  [{study_name}] trial {trial_num:2d}/{N_TRIALS - 1}: "
            f"{metric_name}={val:.5f} (best={best_so_far:.5f}) [{dt:.1f}s] "
            f"morgan={params['morgan_type']}",
            flush=True,
        )

    # 1. LightGBM Track 1 Regression HPO (10 trials)
    print("\n=== Study 1/4: LightGBM Regression HPO (Track 1 OOF MA-RAE) ===", flush=True)
    wait_for_resources(max_ram_pct=80.0)
    best_lgb_reg = float("inf")
    study_lgb_reg = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study_lgb_reg.enqueue_trial(
        {
            "morgan_type": "cnt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "colsample_bytree": 0.4,
            "subsample": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }
    )

    def obj_lgb_reg(trial: optuna.Trial) -> float:
        nonlocal best_lgb_reg
        t0 = time.monotonic()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        _, ma_rae = run_lgb_reg_cv(
            X_map[params["morgan_type"]], y_df, splits, SUBMISSION_REGRESSION_TARGETS, params
        )
        best_lgb_reg = min(best_lgb_reg, ma_rae)
        record_trial(
            "lgb_reg",
            "lightgbm",
            "track1_adme",
            trial.number,
            "oof_ma_rae",
            ma_rae,
            best_lgb_reg,
            time.monotonic() - t0,
            params,
        )
        return ma_rae

    study_lgb_reg.optimize(obj_lgb_reg, n_trials=N_TRIALS)
    log_resources("after_lgb_reg")

    # 2. LightGBM Track 2 Classification HPO (10 trials)
    print(
        "\n=== Study 2/4: LightGBM hERG_Tier Classification HPO (Track 2 OOF MCC) ===", flush=True
    )
    wait_for_resources(max_ram_pct=80.0)
    best_lgb_cls = -2.0
    study_lgb_cls = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 1)
    )
    study_lgb_cls.enqueue_trial(
        {
            "morgan_type": "cnt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "colsample_bytree": 0.4,
            "subsample": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "class_weight": "balanced",
        }
    )
    study_lgb_cls.enqueue_trial(
        {
            "morgan_type": "cnt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "colsample_bytree": 0.4,
            "subsample": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "class_weight": None,
        }
    )

    def obj_lgb_cls(trial: optuna.Trial) -> float:
        nonlocal best_lgb_cls
        t0 = time.monotonic()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        _, mcc = run_lgb_cls_cv(X_map[params["morgan_type"]], y_tier, splits, params)
        best_lgb_cls = max(best_lgb_cls, mcc)
        record_trial(
            "lgb_cls",
            "lightgbm",
            "track2_herg",
            trial.number,
            "oof_mcc",
            mcc,
            best_lgb_cls,
            time.monotonic() - t0,
            params,
        )
        return mcc

    study_lgb_cls.optimize(obj_lgb_cls, n_trials=N_TRIALS)
    log_resources("after_lgb_cls")

    # 3. CatBoost Track 1 Regression HPO (10 trials)
    print("\n=== Study 3/4: CatBoost Regression HPO (Track 1 OOF MA-RAE) ===", flush=True)
    wait_for_resources(max_ram_pct=80.0)
    best_cb_reg = float("inf")
    study_cb_reg = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 2)
    )
    study_cb_reg.enqueue_trial(
        {
            "morgan_type": "cnt",
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "rsm": 0.3,
            "subsample": 0.8,
            "random_strength": 1.0,
        }
    )

    def obj_cb_reg(trial: optuna.Trial) -> float:
        nonlocal best_cb_reg
        t0 = time.monotonic()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
            "rsm": trial.suggest_float("rsm", 0.15, 0.55),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.2, 5.0, log=True),
        }
        _, ma_rae = run_cb_reg_cv(
            X_map[params["morgan_type"]], y_df, splits, SUBMISSION_REGRESSION_TARGETS, params
        )
        best_cb_reg = min(best_cb_reg, ma_rae)
        record_trial(
            "cb_reg",
            "catboost",
            "track1_adme",
            trial.number,
            "oof_ma_rae",
            ma_rae,
            best_cb_reg,
            time.monotonic() - t0,
            params,
        )
        return ma_rae

    study_cb_reg.optimize(obj_cb_reg, n_trials=N_TRIALS)
    log_resources("after_cb_reg")

    # 4. CatBoost Track 2 Classification HPO (10 trials)
    print(
        "\n=== Study 4/4: CatBoost hERG_Tier Classification HPO (Track 2 OOF MCC) ===", flush=True
    )
    wait_for_resources(max_ram_pct=80.0)
    best_cb_cls = -2.0
    study_cb_cls = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + 3)
    )
    for acw in ["Balanced", "SqrtBalanced", "None"]:
        study_cb_cls.enqueue_trial(
            {
                "morgan_type": "cnt",
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 3.0,
                "rsm": 0.3,
                "subsample": 0.8,
                "random_strength": 1.0,
                "auto_class_weights": acw,
            }
        )

    def obj_cb_cls(trial: optuna.Trial) -> float:
        nonlocal best_cb_cls
        t0 = time.monotonic()
        params = {
            "morgan_type": trial.suggest_categorical("morgan_type", ["cnt", "bin"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
            "rsm": trial.suggest_float("rsm", 0.15, 0.55),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.2, 5.0, log=True),
            "auto_class_weights": trial.suggest_categorical(
                "auto_class_weights", ["None", "Balanced", "SqrtBalanced"]
            ),
        }
        _, mcc = run_cb_cls_cv(X_map[params["morgan_type"]], y_tier, splits, params)
        best_cb_cls = max(best_cb_cls, mcc)
        record_trial(
            "cb_cls",
            "catboost",
            "track2_herg",
            trial.number,
            "oof_mcc",
            mcc,
            best_cb_cls,
            time.monotonic() - t0,
            params,
        )
        return mcc

    study_cb_cls.optimize(obj_cb_cls, n_trials=N_TRIALS)
    log_resources("after_cb_cls")

    # Save HPO progression immediately
    hpo_df = pd.DataFrame(hpo_rows)
    hpo_df.to_csv(EXP_DIR / "hpo_results.csv", index=False)
    print(f"\nSaved HPO log ({len(hpo_df)} trials) -> {EXP_DIR / 'hpo_results.csv'}", flush=True)

    # Retrain and save best 5-fold models for all 5 regression targets + hERG_Tier classification
    print("\n=== Training & Saving Best 5-Fold Models ===", flush=True)
    wait_for_resources(max_ram_pct=80.0)
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    lgb_reg_best = study_lgb_reg.best_params
    lgb_cls_best = study_lgb_cls.best_params
    cb_reg_best = study_cb_reg.best_params
    cb_cls_best = study_cb_cls.best_params

    lgb_oofs, _ = run_lgb_reg_cv(
        X_map[lgb_reg_best["morgan_type"]],
        y_df,
        splits,
        REGRESSION_TARGETS,
        lgb_reg_best,
        save_dir=MODEL_OUT_DIR,
    )
    lgb_probs, _ = run_lgb_cls_cv(
        X_map[lgb_cls_best["morgan_type"]], y_tier, splits, lgb_cls_best, save_dir=MODEL_OUT_DIR
    )
    cb_oofs, _ = run_cb_reg_cv(
        X_map[cb_reg_best["morgan_type"]],
        y_df,
        splits,
        REGRESSION_TARGETS,
        cb_reg_best,
        save_dir=MODEL_OUT_DIR,
    )
    cb_probs, _ = run_cb_cls_cv(
        X_map[cb_cls_best["morgan_type"]], y_tier, splits, cb_cls_best, save_dir=MODEL_OUT_DIR
    )
    log_resources("after_final_fit")

    # Track 1 Blending: 50/50 vs nested-CV optimal weights
    blend50_oofs = {t: 0.5 * lgb_oofs[t] + 0.5 * cb_oofs[t] for t in REGRESSION_TARGETS}
    blend_nested_oofs, nested_weights = nested_cv_blend_regression(
        y_df, lgb_oofs, cb_oofs, splits, REGRESSION_TARGETS
    )

    ma_rae_50 = float(
        np.mean(
            [
                compute_rae(y_df[t].to_numpy(dtype=float), blend50_oofs[t])
                for t in SUBMISSION_REGRESSION_TARGETS
            ]
        )
    )
    ma_rae_nested = float(
        np.mean(
            [
                compute_rae(y_df[t].to_numpy(dtype=float), blend_nested_oofs[t])
                for t in SUBMISSION_REGRESSION_TARGETS
            ]
        )
    )
    if ma_rae_nested < ma_rae_50:
        final_reg_oofs = blend_nested_oofs
        final_reg_weights = nested_weights
        final_reg_name = "blend_nested"
    else:
        final_reg_oofs = blend50_oofs
        final_reg_weights = {t: 0.5 for t in REGRESSION_TARGETS}
        final_reg_name = "blend_50_50"

    # Track 2 hERG_Tier Comparison: Direct Multiclass vs hERG_Inhibition Regression
    blend_probs = 0.5 * lgb_probs + 0.5 * cb_probs
    valid_herg = np.isfinite(y_tier)
    yt_int = y_tier[valid_herg].astype(int)

    herg_candidates: dict[str, dict] = {}

    def register_herg(name: str, tiers: np.ndarray, meta: dict) -> None:
        mcc = float(matthews_corrcoef(yt_int, tiers[valid_herg]))
        herg_candidates[name] = {"tiers": tiers, "mcc": mcc, **meta}

    # Direct multiclass (raw argmax)
    register_herg(
        "lgb_cls_raw",
        lgb_probs.argmax(axis=1),
        {"method": "direct_cls", "source": "lgb", "postproc": "raw_argmax"},
    )
    register_herg(
        "cb_cls_raw",
        cb_probs.argmax(axis=1),
        {"method": "direct_cls", "source": "cb", "postproc": "raw_argmax"},
    )
    register_herg(
        "blend_cls_raw",
        blend_probs.argmax(axis=1),
        {"method": "direct_cls", "source": "blend_50_50", "postproc": "raw_argmax"},
    )

    # Direct multiclass (nested-CV class multipliers)
    for tag, probs in [("lgb", lgb_probs), ("cb", cb_probs), ("blend_50_50", blend_probs)]:
        tiers_m, _, _, full_m = nested_cv_cls_multipliers(y_tier, probs, splits)
        register_herg(
            f"{tag}_cls_tuned",
            tiers_m,
            {
                "method": "direct_cls",
                "source": tag,
                "postproc": "nested_cv_multipliers",
                "m1": round(full_m[0], 4),
                "m2": round(full_m[1], 4),
            },
        )

    # hERG_Inhibition regression -> fixed (30, 70) and nested-CV tuned thresholds
    reg_sources = [
        ("lgb", lgb_oofs["hERG_Inhibition"]),
        ("cb", cb_oofs["hERG_Inhibition"]),
        ("blend_50_50", blend50_oofs["hERG_Inhibition"]),
    ]
    for tag, inh_pred in reg_sources:
        register_herg(
            f"{tag}_reg_fixed_30_70",
            derive_herg_tier(inh_pred, 30.0, 70.0),
            {
                "method": "reg_inhibition",
                "source": tag,
                "postproc": "fixed_30_70",
                "t1": 30.0,
                "t2": 70.0,
            },
        )
        tiers_t, _, _, full_t = nested_cv_reg_thresholds(y_tier, inh_pred, splits)
        register_herg(
            f"{tag}_reg_nested_tuned",
            tiers_t,
            {
                "method": "reg_inhibition",
                "source": tag,
                "postproc": "nested_cv_thresholds",
                "t1": round(full_t[0], 4),
                "t2": round(full_t[1], 4),
            },
        )

    herg_comp_rows = [
        {
            "strategy": k,
            "method": v["method"],
            "source": v["source"],
            "postproc": v["postproc"],
            "oof_mcc": v["mcc"],
            "param1": v.get("t1", v.get("m1", np.nan)),
            "param2": v.get("t2", v.get("m2", np.nan)),
        }
        for k, v in herg_candidates.items()
    ]
    herg_comp_df = pd.DataFrame(herg_comp_rows).sort_values("oof_mcc", ascending=False)
    herg_comp_df.to_csv(EXP_DIR / "herg_comparison.csv", index=False)

    print("\n=== Track 2 (hERG_Tier) Strategy Comparison (Full OOF MCC) ===", flush=True)
    print(herg_comp_df.to_string(index=False), flush=True)

    best_herg_name = str(herg_comp_df.iloc[0]["strategy"])
    best_herg = herg_candidates[best_herg_name]
    print(f"\nSelected Track 2 strategy: {best_herg_name} (OOF MCC={best_herg['mcc']:.4f})")

    # Evaluate LGB, CB, Blend 50/50, and Final Blend via src.metrics.evaluate_oof
    all_metrics: list[pd.DataFrame] = []
    model_oofs_to_eval = [
        ("lightgbm", lgb_oofs, herg_candidates["lgb_cls_raw"]["tiers"]),
        ("catboost", cb_oofs, herg_candidates["cb_cls_raw"]["tiers"]),
        ("blend_50_50", blend50_oofs, herg_candidates["blend_cls_raw"]["tiers"]),
        ("blend_final", final_reg_oofs, best_herg["tiers"]),
    ]

    for model_label, reg_dict, herg_tier_pred in model_oofs_to_eval:
        oof_eval_df = pd.DataFrame({**reg_dict, "hERG_Tier": herg_tier_pred})
        mdf, headline = evaluate_oof(y_df, oof_eval_df, splits=splits)
        mdf.insert(0, "model", model_label)
        all_metrics.append(mdf)
        print(
            f"\n--- {model_label}: OOF MA-RAE={headline['oof_ma_rae']:.4f} | "
            f"OOF hERG MCC={headline['oof_herg_mcc']:.4f} ---"
        )
        if model_label == "blend_final":
            print_metrics_summary(mdf.drop(columns=["model"]))

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)

    # Save rich OOF predictions file (canonical winner columns + per-model columns)
    oof_out = train_df[[ID_COL, SMILES_COL]].copy()
    for t in REGRESSION_TARGETS:
        oof_out[t] = final_reg_oofs[t]
        oof_out[f"lgb_{t}"] = lgb_oofs[t]
        oof_out[f"cb_{t}"] = cb_oofs[t]
    oof_out["hERG_Tier"] = best_herg["tiers"]
    for c in range(3):
        oof_out[f"lgb_herg_p{c}"] = lgb_probs[:, c]
        oof_out[f"cb_herg_p{c}"] = cb_probs[:, c]
        oof_out[f"blend_herg_p{c}"] = blend_probs[:, c]
    oof_out.to_csv(EXP_DIR / "oof_predictions.csv", index=False)

    # Save inference config for predict.py
    config = {
        "n_folds": len(splits),
        "lgb_reg_params": lgb_reg_best,
        "lgb_cls_params": lgb_cls_best,
        "cb_reg_params": cb_reg_best,
        "cb_cls_params": cb_cls_best,
        "track1_blend_mode": final_reg_name,
        "track1_lgb_weights": final_reg_weights,
        "track2_strategy": best_herg_name,
        "track2_meta": {k: v for k, v in best_herg.items() if k != "tiers"},
    }
    (MODEL_OUT_DIR / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"\nSaved config, models -> {MODEL_OUT_DIR}, "
        f"OOF -> {EXP_DIR / 'oof_predictions.csv'}, "
        f"metrics -> {EXP_DIR / 'metrics.csv'}",
        flush=True,
    )


if __name__ == "__main__":
    run_hpo()
