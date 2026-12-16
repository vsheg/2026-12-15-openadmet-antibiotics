import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import matthews_corrcoef
from sklearn.svm import SVC, SVR

EXP_DIR = Path(__file__).resolve().parent
PROJ_ROOT = EXP_DIR.parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from kernels import (
    FP_KERNEL_NAMES,
    LINEAR_FP_TYPES,
    assemble_linear_features,
    build_fp_kernels,
    combined_kernel,
    fit_convex_rae_weights,
    fit_scale_rdkit2d,
    get_linear_fp_block,
    optimize_herg_thresholds,
    optimize_proba_multipliers,
    rae_score,
    sqeuclidean_blocks,
)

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
from src.metrics import (
    derive_herg_tier,
    evaluate_oof,
    herg_tier_metrics,
    print_metrics_summary,
)
from src.resources import wait_for_resources
from src.splits import load_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_OUT_DIR = MODELS_DIR / "tanimoto_kernel_svr_gp"
N_TRIALS = 10
N_JOBS = 6
SEED = 42
REG_FAMILIES = ["svr", "krr", "ridge", "huber"]


def log_resources(tag: str) -> None:
    r = wait_for_resources(max_ram_pct=80.0)
    print(
        f"[resource] {tag}: CPU={r['cpu_pct']:.1f}% | "
        f"RAM={r['ram_pct']:.1f}% ({r['ram_avail_gb']:.1f}GB free)",
        flush=True,
    )


def prepare_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df[[ID_COL, SMILES_COL, *REGRESSION_TARGETS, "hERG_Tier"]].copy()
    for col in LOG10_TARGETS:
        out[col] = np.log10(out[col].to_numpy(dtype=np.float64))
    return out


def precompute_fold_2d_cache(
    x_2d: np.ndarray, splits: list[dict[str, list[int]]]
) -> tuple[list[dict], list[dict]]:
    """Precompute fold-local StandardScaler and sqeuclidean distances for HPO and final OOF."""
    hpo_cache: list[dict] = []
    final_cache: list[dict] = []
    for s in splits:
        tr = np.asarray(s["train"], dtype=int)
        va = np.asarray(s["val"], dtype=int)
        tv = np.asarray(sorted(s["train"] + s["val"]), dtype=int)
        te = np.asarray(s["test"], dtype=int)

        _, z_tr, z_va = fit_scale_rdkit2d(x_2d[tr], x_2d[va])
        d_tr_tr, d_va_tr = sqeuclidean_blocks(z_tr, z_va)
        hpo_cache.append(
            {"tr": tr, "va": va, "z_tr": z_tr, "z_va": z_va, "d_tr": d_tr_tr, "d_va": d_va_tr}
        )

        sc_tv, z_tv, z_te = fit_scale_rdkit2d(x_2d[tv], x_2d[te])
        d_tv_tv, d_te_tv = sqeuclidean_blocks(z_tv, z_te)
        final_cache.append(
            {
                "tv": tv,
                "te": te,
                "scaler_2d": sc_tv,
                "z_tv": z_tv,
                "z_te": z_te,
                "d_tv": d_tv_tv,
                "d_te": d_te_tv,
            }
        )
    return hpo_cache, final_cache


def _fit_predict_reg_fold(
    family: str,
    params: dict,
    k_tan_full: dict[str, np.ndarray],
    lin_fp_blocks: dict[str, np.ndarray],
    fold_ctx: dict,
    y_all: np.ndarray,
    n_2d: int,
    eval_key: str = "va",
    tr_key: str = "tr",
    return_model: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    tr_idx = fold_ctx[tr_key]
    ev_idx = fold_ctx[eval_key]
    y_tr_raw = y_all[tr_idx]
    m_tr = ~np.isnan(y_tr_raw)
    tr_valid = tr_idx[m_tr]
    y_tr = y_tr_raw[m_tr]
    y_mean = float(y_tr.mean())
    y_std = float(y_tr.std()) if float(y_tr.std()) > 1e-12 else 1.0
    y_tr_s = (y_tr - y_mean) / y_std

    if family in ("svr", "krr"):
        fp_kernel = params["fp_kernel"]
        k_mat = k_tan_full[fp_kernel]
        d_tr = fold_ctx[f"d_{tr_key}"][np.ix_(m_tr, m_tr)]
        d_ev = fold_ctx[f"d_{eval_key}"][:, m_tr]
        k_tr = combined_kernel(
            k_mat[np.ix_(tr_valid, tr_valid)], d_tr, n_2d, params["w"], params["gamma_scale"]
        )
        k_ev = combined_kernel(
            k_mat[np.ix_(ev_idx, tr_valid)], d_ev, n_2d, params["w"], params["gamma_scale"]
        )
        if family == "svr":
            model = SVR(kernel="precomputed", C=params["C"], epsilon=params["epsilon"])
        else:
            model = KernelRidge(kernel="precomputed", alpha=params["alpha"])
        model.fit(k_tr, y_tr_s)
        pred = model.predict(k_ev) * y_std + y_mean
    else:
        fp_l2 = lin_fp_blocks[params["fp_type"]]
        z_tr = fold_ctx[f"z_{tr_key}"][m_tr]
        z_ev = fold_ctx[f"z_{eval_key}"]
        x_tr = assemble_linear_features(fp_l2[tr_valid], z_tr, params["w_fp"])
        x_ev = assemble_linear_features(fp_l2[ev_idx], z_ev, params["w_fp"])
        if family == "ridge":
            model = Ridge(alpha=params["alpha"])
        else:
            model = HuberRegressor(alpha=params["alpha"], epsilon=params["epsilon"], max_iter=300)
        model.fit(x_tr, y_tr_s)
        pred = model.predict(x_ev) * y_std + y_mean

    artifact = None
    if return_model:
        if family == "krr" and hasattr(model, "X_fit_"):
            model.X_fit_ = None  # Precomputed kernel prediction only needs dual_coef_
        artifact = {
            "model": model,
            "y_mean": y_mean,
            "y_std": y_std,
            "tr_valid": tr_valid,
            "m_tr": m_tr,
        }
    return ev_idx, pred.astype(np.float64), artifact


def run_regression_hpo(
    family: str,
    target: str,
    y_all: np.ndarray,
    k_tan_full: dict[str, np.ndarray],
    lin_fp_blocks: dict[str, np.ndarray],
    hpo_cache: list[dict],
    n_2d: int,
    hpo_rows: list[dict],
) -> dict:
    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    if family == "svr":
        study.enqueue_trial(
            {
                "fp_kernel": "fp_combo",
                "w": 0.75,
                "C": 2.0,
                "epsilon": 0.08,
                "gamma_scale": 1.0,
            }
        )
    elif family == "krr":
        study.enqueue_trial(
            {"fp_kernel": "fp_combo", "w": 0.75, "alpha": 0.25, "gamma_scale": 1.0}
        )
    elif family == "ridge":
        study.enqueue_trial({"fp_type": "morgan_cnt_log1p_maccs", "w_fp": 0.65, "alpha": 10.0})
    elif family == "huber":
        study.enqueue_trial(
            {"fp_type": "morgan_cnt_log1p_maccs", "w_fp": 0.65, "alpha": 10.0, "epsilon": 1.2}
        )

    def _objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        if family == "svr":
            params = {
                "fp_kernel": trial.suggest_categorical("fp_kernel", FP_KERNEL_NAMES),
                "w": trial.suggest_float("w", 0.25, 1.0),
                "C": trial.suggest_float("C", 0.1, 30.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.01, 0.35, log=True),
                "gamma_scale": trial.suggest_float("gamma_scale", 0.1, 3.0, log=True),
            }
        elif family == "krr":
            params = {
                "fp_kernel": trial.suggest_categorical("fp_kernel", FP_KERNEL_NAMES),
                "w": trial.suggest_float("w", 0.25, 1.0),
                "alpha": trial.suggest_float("alpha", 0.01, 5.0, log=True),
                "gamma_scale": trial.suggest_float("gamma_scale", 0.1, 3.0, log=True),
            }
        elif family == "ridge":
            params = {
                "fp_type": trial.suggest_categorical("fp_type", LINEAR_FP_TYPES),
                "w_fp": trial.suggest_float("w_fp", 0.2, 0.9),
                "alpha": trial.suggest_float("alpha", 0.5, 200.0, log=True),
            }
        else:
            params = {
                "fp_type": trial.suggest_categorical("fp_type", LINEAR_FP_TYPES),
                "w_fp": trial.suggest_float("w_fp", 0.2, 0.9),
                "alpha": trial.suggest_float("alpha", 0.5, 200.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 1.05, 1.8),
            }

        def _eval_fold(ctx: dict) -> float:
            ev_idx, pred, _ = _fit_predict_reg_fold(
                family, params, k_tan_full, lin_fp_blocks, ctx, y_all, n_2d
            )
            y_ev = y_all[ev_idx]
            m_ev = ~np.isnan(y_ev)
            return rae_score(y_ev[m_ev], pred[m_ev])

        if family in ("svr", "huber"):
            with ThreadPoolExecutor(max_workers=min(5, N_JOBS)) as ex:
                fold_raes = list(ex.map(_eval_fold, hpo_cache))
        else:
            fold_raes = [_eval_fold(ctx) for ctx in hpo_cache]

        mean_rae = float(np.mean(fold_raes))
        hpo_rows.append(
            {
                "family": family,
                "target": target,
                "trial": trial.number,
                "metric": "val_rae",
                "score": mean_rae,
                "duration_s": round(time.perf_counter() - t0, 2),
                "params": json.dumps(params, sort_keys=True),
            }
        )
        return mean_rae

    study.optimize(_objective, n_trials=N_TRIALS)
    print(
        f"  [HPO {family:5s}] {target:20s}: best val RAE={study.best_value:.4f} | "
        f"params={study.best_params}",
        flush=True,
    )
    return dict(study.best_params)


def _fit_predict_cls_fold(
    family: str,
    params: dict,
    k_tan_full: dict[str, np.ndarray],
    lin_fp_blocks: dict[str, np.ndarray],
    fold_ctx: dict,
    y_all: np.ndarray,
    n_2d: int,
    eval_key: str = "va",
    tr_key: str = "tr",
    calibrate: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict | None]:
    tr_idx = fold_ctx[tr_key]
    ev_idx = fold_ctx[eval_key]
    y_tr_raw = y_all[tr_idx]
    m_tr = ~np.isnan(y_tr_raw)
    tr_valid = tr_idx[m_tr]
    y_tr = y_tr_raw[m_tr].astype(int)

    if family == "svc":
        k_mat = k_tan_full[params["fp_kernel"]]
        d_tr = fold_ctx[f"d_{tr_key}"][np.ix_(m_tr, m_tr)]
        d_ev = fold_ctx[f"d_{eval_key}"][:, m_tr]
        k_tr = combined_kernel(
            k_mat[np.ix_(tr_valid, tr_valid)], d_tr, n_2d, params["w"], params["gamma_scale"]
        )
        k_ev = combined_kernel(
            k_mat[np.ix_(ev_idx, tr_valid)], d_ev, n_2d, params["w"], params["gamma_scale"]
        )
        base = SVC(kernel="precomputed", C=params["C"], class_weight=params["class_weight"])
        if not calibrate:
            base.fit(k_tr, y_tr)
            return ev_idx, base.predict(k_ev).astype(int), None, None

        # Fit both raw SVC (for direct comparison) and calibrated SVC (for probabilities)
        base.fit(k_tr, y_tr)
        raw_pred = base.predict(k_ev).astype(int)
        cal = CalibratedClassifierCV(
            SVC(kernel="precomputed", C=params["C"], class_weight=params["class_weight"]),
            method="sigmoid",
            cv=3,
            ensemble=False,
        )
        cal.fit(k_tr, y_tr)
        proba = cal.predict_proba(k_ev)
        artifact = {
            "raw_model": base,
            "cal_model": cal,
            "tr_valid": tr_valid,
            "m_tr": m_tr,
        }
        return ev_idx, raw_pred, proba, artifact

    fp_l2 = lin_fp_blocks[params["fp_type"]]
    z_tr = fold_ctx[f"z_{tr_key}"][m_tr]
    z_ev = fold_ctx[f"z_{eval_key}"]
    x_tr = assemble_linear_features(fp_l2[tr_valid], z_tr, params["w_fp"])
    x_ev = assemble_linear_features(fp_l2[ev_idx], z_ev, params["w_fp"])
    model = LogisticRegression(
        C=params["C"],
        class_weight=params["class_weight"],
        max_iter=500,
    )
    model.fit(x_tr, y_tr)
    raw_pred = model.predict(x_ev).astype(int)
    proba = model.predict_proba(x_ev)
    artifact = {"model": model, "tr_valid": tr_valid, "m_tr": m_tr} if calibrate else None
    return ev_idx, raw_pred, proba, artifact


def run_classification_hpo(
    family: str,
    y_tier: np.ndarray,
    k_tan_full: dict[str, np.ndarray],
    lin_fp_blocks: dict[str, np.ndarray],
    hpo_cache: list[dict],
    n_2d: int,
    hpo_rows: list[dict],
) -> dict:
    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    if family == "svc":
        study.enqueue_trial(
            {
                "fp_kernel": "fp_combo",
                "w": 0.75,
                "C": 2.0,
                "gamma_scale": 1.0,
                "class_weight": "balanced",
            }
        )
    else:
        study.enqueue_trial(
            {
                "fp_type": "morgan_cnt_log1p_maccs",
                "w_fp": 0.65,
                "C": 1.0,
                "class_weight": "balanced",
            }
        )

    def _objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        if family == "svc":
            params = {
                "fp_kernel": trial.suggest_categorical("fp_kernel", FP_KERNEL_NAMES),
                "w": trial.suggest_float("w", 0.25, 1.0),
                "C": trial.suggest_float("C", 0.1, 30.0, log=True),
                "gamma_scale": trial.suggest_float("gamma_scale", 0.1, 3.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
            }
        else:
            params = {
                "fp_type": trial.suggest_categorical("fp_type", LINEAR_FP_TYPES),
                "w_fp": trial.suggest_float("w_fp", 0.2, 0.9),
                "C": trial.suggest_float("C", 0.05, 50.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
            }

        def _eval_fold(ctx: dict) -> float:
            ev_idx, pred, _, _ = _fit_predict_cls_fold(
                family, params, k_tan_full, lin_fp_blocks, ctx, y_tier, n_2d, calibrate=False
            )
            y_ev = y_tier[ev_idx]
            m_ev = ~np.isnan(y_ev)
            return float(matthews_corrcoef(y_ev[m_ev].astype(int), pred[m_ev]))

        with ThreadPoolExecutor(max_workers=min(5, N_JOBS)) as ex:
            fold_mccs = list(ex.map(_eval_fold, hpo_cache))

        mean_mcc = float(np.mean(fold_mccs))
        hpo_rows.append(
            {
                "family": family,
                "target": "hERG_Tier",
                "trial": trial.number,
                "metric": "val_mcc",
                "score": mean_mcc,
                "duration_s": round(time.perf_counter() - t0, 2),
                "params": json.dumps(params, sort_keys=True),
            }
        )
        return mean_mcc

    study.optimize(_objective, n_trials=N_TRIALS)
    print(
        f"  [HPO {family:6s}] {'hERG_Tier':20s}: best val MCC={study.best_value:.4f} | "
        f"params={study.best_params}",
        flush=True,
    )
    return dict(study.best_params)


def nested_cv_reg_blend(
    y_true: np.ndarray,
    family_oofs: dict[str, np.ndarray],
    families: list[str],
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly nested-CV non-negative convex blend minimizing MAE/RAE."""
    n = len(y_true)
    oof_blend = np.full(n, np.nan, dtype=np.float64)
    mat = np.column_stack([family_oofs[f] for f in families])
    fold_weights = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        other = np.ones(n, dtype=bool)
        other[te] = False
        valid = other & (~np.isnan(y_true)) & (~np.isnan(mat).any(axis=1))
        w = fit_convex_rae_weights(y_true[valid], mat[valid])
        fold_weights.append(w)
        oof_blend[te] = mat[te] @ w
    mean_w = np.mean(fold_weights, axis=0)
    mean_w = mean_w / mean_w.sum()
    return oof_blend, mean_w


def nested_cv_herg_thresholds(
    y_tier: np.ndarray,
    inh_oof: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Strictly nested-CV threshold tuning on regressed hERG_Inhibition."""
    n = len(y_tier)
    pred_tier = np.zeros(n, dtype=int)
    pairs = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        other = np.ones(n, dtype=bool)
        other[te] = False
        valid = other & (~np.isnan(y_tier)) & (~np.isnan(inh_oof))
        t1, t2 = optimize_herg_thresholds(y_tier[valid].astype(int), inh_oof[valid])
        pairs.append((t1, t2))
        pred_tier[te] = derive_herg_tier(inh_oof[te], t1, t2)
    mean_pair = (float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs])))
    return pred_tier, mean_pair


def nested_cv_proba_mult(
    y_tier: np.ndarray,
    proba_oof: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Strictly nested-CV probability class multiplier tuning for MCC."""
    n = len(y_tier)
    pred_tier = np.zeros(n, dtype=int)
    mults = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        other = np.ones(n, dtype=bool)
        other[te] = False
        valid = other & (~np.isnan(y_tier))
        m1, m2 = optimize_proba_multipliers(y_tier[valid].astype(int), proba_oof[valid])
        mults.append((m1, m2))
        pred_tier[te] = np.argmax(proba_oof[te] * np.array([1.0, m1, m2]), axis=1)
    mean_mult = (float(np.mean([m[0] for m in mults])), float(np.mean([m[1] for m in mults])))
    return pred_tier, mean_mult


def nested_cv_hybrid_herg(
    y_tier: np.ndarray,
    inh_oof: np.ndarray,
    svc_proba: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, dict]:
    """Nested-CV ordinal fusion of SVC calibrated expected tier and regressed hERG_Inhibition."""
    n = len(y_tier)
    svc_score = 50.0 * (svc_proba[:, 1] + 2.0 * svc_proba[:, 2])  # mapped onto [0, 100] scale
    pred_tier = np.zeros(n, dtype=int)
    chosen = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        other = np.ones(n, dtype=bool)
        other[te] = False
        valid = other & (~np.isnan(y_tier)) & (~np.isnan(inh_oof))
        best_mcc = -2.0
        best_cfg = (0.5, 30.0, 70.0)
        for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            fused = alpha * svc_score[valid] + (1.0 - alpha) * inh_oof[valid]
            t1, t2 = optimize_herg_thresholds(y_tier[valid].astype(int), fused)
            score = float(
                matthews_corrcoef(y_tier[valid].astype(int), derive_herg_tier(fused, t1, t2))
            )
            if score > best_mcc:
                best_mcc = score
                best_cfg = (alpha, t1, t2)
        alpha, t1, t2 = best_cfg
        chosen.append(best_cfg)
        fused_te = alpha * svc_score[te] + (1.0 - alpha) * inh_oof[te]
        pred_tier[te] = derive_herg_tier(fused_te, t1, t2)

    cfg = {
        "alpha": float(np.mean([c[0] for c in chosen])),
        "t1": float(np.mean([c[1] for c in chosen])),
        "t2": float(np.mean([c[2] for c in chosen])),
    }
    return pred_tier, cfg


def main() -> None:
    t_start = time.perf_counter()
    log_resources("startup")

    raw_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    y_df = prepare_targets(raw_df)
    splits = load_splits()
    feats = load_or_build_features()
    n_samples = len(y_df)
    n_2d = feats["train_rdkit2d"].shape[1]

    print(
        f"Loaded {n_samples} train molecules, {n_2d} RDKit2D descriptors, 5 frozen scaffold folds."
    )

    t0 = time.perf_counter()
    k_tan_full = build_fp_kernels(feats, "train", "train")
    lin_fp_blocks = {
        fp_type: get_linear_fp_block(feats, "train", fp_type) for fp_type in LINEAR_FP_TYPES
    }
    hpo_cache, final_cache = precompute_fold_2d_cache(feats["train_rdkit2d"], splits)
    print(
        f"Precomputed Tanimoto kernels + fold 2D distance caches in {time.perf_counter() - t0:.1f}s"
    )

    # 1. Optuna HPO (10 trials per family x target strictly on scaffold-disjoint val folds)
    hpo_rows: list[dict] = []
    best_params: dict[str, dict] = {f: {} for f in [*REG_FAMILIES, "svc", "logreg"]}

    for family in REG_FAMILIES:
        log_resources(f"HPO-{family}")
        for target in REGRESSION_TARGETS:
            y_arr = y_df[target].to_numpy(dtype=np.float64)
            best_params[family][target] = run_regression_hpo(
                family, target, y_arr, k_tan_full, lin_fp_blocks, hpo_cache, n_2d, hpo_rows
            )

    y_tier = y_df["hERG_Tier"].to_numpy(dtype=np.float64)
    for cls_fam in ("svc", "logreg"):
        log_resources(f"HPO-{cls_fam}")
        best_params[cls_fam]["hERG_Tier"] = run_classification_hpo(
            cls_fam, y_tier, k_tan_full, lin_fp_blocks, hpo_cache, n_2d, hpo_rows
        )

    hpo_df = pd.DataFrame(hpo_rows)
    hpo_df.to_csv(EXP_DIR / "hpo_results.csv", index=False)
    print(f"Saved {len(hpo_df)} HPO trial records -> {EXP_DIR / 'hpo_results.csv'}")

    # 2. Final fold training on train+val -> strict zero-leakage OOF predictions on test folds
    log_resources("final-5fold-refit")
    oof_reg: dict[str, dict[str, np.ndarray]] = {
        f: {t: np.full(n_samples, np.nan, dtype=np.float64) for t in REGRESSION_TARGETS}
        for f in REG_FAMILIES
    }
    reg_models: dict[str, dict[str, list[dict]]] = {
        f: {t: [] for t in REGRESSION_TARGETS} for f in REG_FAMILIES
    }

    for family in REG_FAMILIES:
        for target in REGRESSION_TARGETS:
            y_arr = y_df[target].to_numpy(dtype=np.float64)
            params = best_params[family][target]
            for fold_ctx in final_cache:
                te_idx, pred, art = _fit_predict_reg_fold(
                    family,
                    params,
                    k_tan_full,
                    lin_fp_blocks,
                    fold_ctx,
                    y_arr,
                    n_2d,
                    eval_key="te",
                    tr_key="tv",
                    return_model=True,
                )
                oof_reg[family][target][te_idx] = pred
                reg_models[family][target].append(art)

    # Classification final folds
    oof_cls_raw: dict[str, np.ndarray] = {
        "svc": np.zeros(n_samples, dtype=int),
        "logreg": np.zeros(n_samples, dtype=int),
    }
    oof_cls_proba: dict[str, np.ndarray] = {
        "svc": np.zeros((n_samples, 3), dtype=np.float64),
        "logreg": np.zeros((n_samples, 3), dtype=np.float64),
    }
    cls_models: dict[str, list[dict]] = {"svc": [], "logreg": []}

    for cls_fam in ("svc", "logreg"):
        params = best_params[cls_fam]["hERG_Tier"]
        for fold_ctx in final_cache:
            te_idx, raw_pred, proba, art = _fit_predict_cls_fold(
                cls_fam,
                params,
                k_tan_full,
                lin_fp_blocks,
                fold_ctx,
                y_tier,
                n_2d,
                eval_key="te",
                tr_key="tv",
                calibrate=True,
            )
            oof_cls_raw[cls_fam][te_idx] = raw_pred
            oof_cls_proba[cls_fam][te_idx] = proba
            cls_models[cls_fam].append(art)

    # 3. Evaluate Track 1 across individual families + nested-CV kernel/linear blends
    track1_candidates: dict[str, dict[str, np.ndarray]] = {f: oof_reg[f] for f in REG_FAMILIES}
    blend_weights_all: dict[str, dict[str, float]] = {}
    blend_weights_kern: dict[str, dict[str, float]] = {}
    oof_blend_all: dict[str, np.ndarray] = {}
    oof_blend_kern: dict[str, np.ndarray] = {}

    for target in REGRESSION_TARGETS:
        y_arr = y_df[target].to_numpy(dtype=np.float64)
        pred_all, w_all = nested_cv_reg_blend(
            y_arr, {f: oof_reg[f][target] for f in REG_FAMILIES}, REG_FAMILIES, splits
        )
        oof_blend_all[target] = pred_all
        blend_weights_all[target] = {f: float(w) for f, w in zip(REG_FAMILIES, w_all)}

        pred_kern, w_kern = nested_cv_reg_blend(
            y_arr, {f: oof_reg[f][target] for f in ("svr", "krr")}, ["svr", "krr"], splits
        )
        oof_blend_kern[target] = pred_kern
        blend_weights_kern[target] = {"svr": float(w_kern[0]), "krr": float(w_kern[1])}

    track1_candidates["blend_svr_krr"] = oof_blend_kern
    track1_candidates["blend_all_4"] = oof_blend_all

    family_comp_rows: list[dict] = []
    best_t1_name = ""
    best_t1_marae = 1e9

    print("\n=== Track 1 Regression OOF Comparison (Zero-Leakage 5-Fold Scaffold CV) ===")
    for name, preds_dict in track1_candidates.items():
        tmp_df = pd.DataFrame({t: preds_dict[t] for t in REGRESSION_TARGETS})
        mdf, headline = evaluate_oof(y_df, tmp_df, splits=splits)
        oof_sub = mdf[mdf["fold"] == "oof"].set_index("target")
        row = {
            "model": name,
            "oof_ma_rae": headline["oof_ma_rae"],
            **{f"{t}_rae": float(oof_sub.loc[t, "rae"]) for t in REGRESSION_TARGETS},
        }
        family_comp_rows.append(row)
        print(
            f"  {name:14s} | MA-RAE={row['oof_ma_rae']:.4f} | "
            + " ".join(f"{t}={row[f'{t}_rae']:.4f}" for t in SUBMISSION_REGRESSION_TARGETS)
            + f" | hERG_Inh={row['hERG_Inhibition_rae']:.4f}"
        )
        if row["oof_ma_rae"] < best_t1_marae:
            best_t1_marae = row["oof_ma_rae"]
            best_t1_name = name

    family_comp_df = pd.DataFrame(family_comp_rows)
    family_comp_df.to_csv(EXP_DIR / "family_comparison.csv", index=False)

    # 4. Evaluate Track 2 (hERG_Tier): fixed (30,70), nested-CV thresholds, SVC, LogReg, hybrid
    valid_tier = ~np.isnan(y_tier)
    y_tier_int = y_tier[valid_tier].astype(int)

    herg_strategies: dict[str, tuple[np.ndarray, dict]] = {}
    for fam in (*REG_FAMILIES, "blend_svr_krr", "blend_all_4"):
        inh = track1_candidates[fam]["hERG_Inhibition"]
        herg_strategies[f"{fam}_fixed_30_70"] = (
            derive_herg_tier(inh, 30.0, 70.0),
            {"type": "reg_thresh", "source": fam, "t1": 30.0, "t2": 70.0},
        )
        pred_nt, (t1, t2) = nested_cv_herg_thresholds(y_tier, inh, splits)
        herg_strategies[f"{fam}_nested_thresh"] = (
            pred_nt,
            {"type": "reg_thresh", "source": fam, "t1": t1, "t2": t2},
        )

    herg_strategies["svc_raw"] = (oof_cls_raw["svc"], {"type": "cls_raw", "source": "svc"})
    herg_strategies["svc_cal_argmax"] = (
        np.argmax(oof_cls_proba["svc"], axis=1),
        {"type": "cls_proba", "source": "svc", "m1": 1.0, "m2": 1.0},
    )
    svc_pred_nm, (m1, m2) = nested_cv_proba_mult(y_tier, oof_cls_proba["svc"], splits)
    herg_strategies["svc_cal_nested_mult"] = (
        svc_pred_nm,
        {"type": "cls_proba", "source": "svc", "m1": m1, "m2": m2},
    )

    herg_strategies["logreg_raw"] = (
        oof_cls_raw["logreg"],
        {"type": "cls_raw", "source": "logreg"},
    )
    lr_pred_nm, (lm1, lm2) = nested_cv_proba_mult(y_tier, oof_cls_proba["logreg"], splits)
    herg_strategies["logreg_nested_mult"] = (
        lr_pred_nm,
        {"type": "cls_proba", "source": "logreg", "m1": lm1, "m2": lm2},
    )

    hyb_pred, hyb_cfg = nested_cv_hybrid_herg(
        y_tier, oof_blend_all["hERG_Inhibition"], oof_cls_proba["svc"], splits
    )
    herg_strategies["hybrid_svc_reg_nested"] = (
        hyb_pred,
        {"type": "hybrid", "reg_source": "blend_all_4", "cls_source": "svc", **hyb_cfg},
    )

    herg_rows: list[dict] = []
    best_t2_name = ""
    best_t2_mcc = -2.0

    print("\n=== Track 2 hERG_Tier OOF Comparison (Zero-Leakage Nested CV) ===")
    for name, (pred_arr, cfg) in herg_strategies.items():
        m = herg_tier_metrics(y_tier_int, pred_arr[valid_tier])
        herg_rows.append(
            {
                "strategy": name,
                "mcc": m["mcc"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "config": json.dumps(cfg, sort_keys=True),
            }
        )
        print(
            f"  {name:26s} | MCC={m['mcc']:.4f} | Acc={m['accuracy']:.4f} | "
            f"Macro-F1={m['macro_f1']:.4f}"
        )
        if m["mcc"] > best_t2_mcc:
            best_t2_mcc = m["mcc"]
            best_t2_name = name

    herg_comp_df = pd.DataFrame(herg_rows).sort_values("mcc", ascending=False)
    herg_comp_df.to_csv(EXP_DIR / "herg_strategy_comparison.csv", index=False)

    print(
        f"\nSelected Track 1: {best_t1_name} (OOF MA-RAE={best_t1_marae:.4f}) | "
        f"Selected Track 2: {best_t2_name} (OOF MCC={best_t2_mcc:.4f})"
    )

    # 5. Build primary oof_predictions.csv + full oof_by_family.csv + metrics.csv
    oof_primary = raw_df[[ID_COL, SMILES_COL]].copy()
    for target in REGRESSION_TARGETS:
        oof_primary[target] = track1_candidates[best_t1_name][target]
    oof_primary["hERG_Tier"] = herg_strategies[best_t2_name][0].astype(int)
    oof_primary.to_csv(EXP_DIR / "oof_predictions.csv", index=False)

    oof_fam_df = raw_df[[ID_COL, SMILES_COL]].copy()
    for fam in (*REG_FAMILIES, "blend_svr_krr", "blend_all_4"):
        for target in REGRESSION_TARGETS:
            oof_fam_df[f"{fam}__{target}"] = track1_candidates[fam][target]
    for cls_fam in ("svc", "logreg"):
        oof_fam_df[f"{cls_fam}__hERG_Tier_raw"] = oof_cls_raw[cls_fam]
        for c in range(3):
            oof_fam_df[f"{cls_fam}__hERG_prob_{c}"] = oof_cls_proba[cls_fam][:, c]
    oof_fam_df.to_csv(EXP_DIR / "oof_by_family.csv", index=False)

    metrics_df, headline = evaluate_oof(y_df, oof_primary, splits=splits)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)
    print_metrics_summary(metrics_df)

    # 6. Save fold models and metadata for predict.py
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_scalers_2d = [ctx["scaler_2d"] for ctx in final_cache]
    fold_tv_idx = [ctx["tv"] for ctx in final_cache]

    payload = {
        "best_params": best_params,
        "best_track1_name": best_t1_name,
        "best_track2_name": best_t2_name,
        "best_track2_cfg": herg_strategies[best_t2_name][1],
        "blend_weights_all": blend_weights_all,
        "blend_weights_kern": blend_weights_kern,
        "fold_scalers_2d": fold_scalers_2d,
        "fold_tv_idx": fold_tv_idx,
        "reg_models": reg_models,
        "cls_models": cls_models,
        "n_2d": n_2d,
        "headline": headline,
    }
    joblib.dump(payload, MODEL_OUT_DIR / "artifacts.joblib", compress=3)
    meta = {
        "best_params": best_params,
        "best_track1_name": best_t1_name,
        "best_track2_name": best_t2_name,
        "best_track2_cfg": herg_strategies[best_t2_name][1],
        "blend_weights_all": blend_weights_all,
        "blend_weights_kern": blend_weights_kern,
        "headline": headline,
    }
    (MODEL_OUT_DIR / "best_params.json").write_text(json.dumps(meta, indent=2))
    print(
        f"\nSaved artifacts -> {MODEL_OUT_DIR / 'artifacts.joblib'} "
        f"(total runtime: {time.perf_counter() - t_start:.1f}s)"
    )


if __name__ == "__main__":
    main()
