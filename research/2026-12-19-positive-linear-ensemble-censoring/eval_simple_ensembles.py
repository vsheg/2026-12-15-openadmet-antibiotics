"""Exhaustive nested 5-fold Murcko scaffold-CV benchmark of simple strictly positive linear ensembles."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from sklearn.linear_model import LogisticRegression, QuantileRegressor, RidgeCV
from sklearn.metrics import log_loss, matthews_corrcoef

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from data_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    CENSORED_TARGETS,
    compute_rae,
    load_aligned_datasets,
)

from src.config import ID_COL, LOG10_TARGETS, SMILES_COL, SUBMISSION_REGRESSION_TARGETS
from src.metrics import evaluate_oof, print_metrics_summary
from src.submission import save_and_verify_submissions

warnings.filterwarnings("ignore")

BASE_PREDS_DIR = _THIS_DIR / "preds" / "base"
CENSOR_PREDS_DIR = _THIS_DIR / "preds" / "censoring"


def _model_family(name: str) -> str:
    if name.startswith("UniMol2"):
        return "UniMol2_3D"
    if name.startswith(("CheMeleon", "Chemprop")):
        return "Chemprop_GNN"
    if name.startswith(("TabPFN", "RealTabPFN")):
        return "TabPFN"
    if name.startswith("TabM"):
        return "TabM"
    if name.startswith("RealMLP"):
        return "RealMLP"
    if name.startswith("Nori"):
        return "Nori_TFM"
    if name.startswith(("TabICL", "TabDPT")):
        return "TabICL_DPT"
    if name.startswith("CatBoost"):
        return "CatBoost"
    if name.startswith(("LightGBM", "OrdinalLGBM")):
        return "LightGBM"
    if name.startswith("XGBoost"):
        return "XGBoost"
    if name.startswith(("Tanimoto", "RBF_SVR", "Huber")):
        return "Kernel_Linear"
    if name.startswith("hERG_Inh_"):
        return "Reg2Tier_Bridge"
    return "Other"


# ── Exact Constrained Linear Optimization Solvers ────────────────────────────


def solve_l1_simplex(
    X: np.ndarray,
    y: np.ndarray,
    w_min: float = 0.0,
    l2_shrink: float = 0.0,
    allow_intercept: bool = False,
) -> tuple[np.ndarray, float]:
    """Solve min ||y - (Xw + b)||_1 / n + l2_shrink * ||w - u||_2^2 s.t. w_i >= w_min, sum(w) = 1."""
    n, m = X.shape
    u = np.full(m, 1.0 / m, dtype=np.float64)
    w_min = min(float(w_min), 0.99 / max(m, 1))

    if l2_shrink <= 0.0 and not allow_intercept:
        # Exact LP via HiGHS: vars = [w (m), t (n)] -> min (1/n) sum(t) s.t. Xw - t <= y, -Xw - t <= -y, sum(w)=1, w>=w_min
        from scipy.sparse import csc_matrix, eye, hstack, vstack

        c = np.concatenate([np.zeros(m), np.full(n, 1.0 / n)])
        Xs = csc_matrix(X)
        In = eye(n, format="csc")
        A_ub = vstack([hstack([Xs, -In]), hstack([-Xs, -In])], format="csc")
        b_ub = np.concatenate([y, -y])
        A_eq = csc_matrix(np.concatenate([np.ones(m), np.zeros(n)])[None, :])
        b_eq = np.array([1.0])
        bounds = [(w_min, 1.0)] * m + [(0.0, None)] * n
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            w = np.clip(res.x[:m], w_min, 1.0)
            w /= w.sum()
            return w, 0.0

    # Smooth pseudo-L1 (eps = 1e-4 * std) + L2 shrinkage to uniform on simplex via SLSQP
    eps = max(float(np.std(y)) * 1e-4, 1e-6)

    def _obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:m]
        b = params[m] if allow_intercept else 0.0
        r = X @ w + b - y
        sq = np.sqrt(r * r + eps * eps)
        val = float(np.mean(sq)) + l2_shrink * float(np.sum((w - u) ** 2))
        dr = (r / sq) / n
        gw = X.T @ dr + 2.0 * l2_shrink * (w - u)
        if allow_intercept:
            gb = np.array([float(np.sum(dr))])
            return val, np.concatenate([gw, gb])
        return val, gw

    x0 = np.concatenate([u, [0.0]]) if allow_intercept else u.copy()
    bnds = [(w_min, 1.0)] * m + ([(-2.0, 2.0)] if allow_intercept else [])
    cons = [] if allow_intercept else [{"type": "eq", "fun": lambda z: np.sum(z[:m]) - 1.0, "jac": lambda z: np.ones(m)}]
    res = minimize(_obj_grad, x0, method="SLSQP", jac=True, bounds=bnds, constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    w = np.clip(res.x[:m], w_min, None)
    if not allow_intercept:
        w /= max(w.sum(), 1e-12)
        return w, 0.0
    return w, float(res.x[m])


def solve_l2_simplex(X: np.ndarray, y: np.ndarray, w_min: float = 0.0, l2_shrink: float = 0.0) -> np.ndarray:
    """Solve min ||y - Xw||_2^2 / n + l2_shrink * ||w - u||_2^2 s.t. w_i >= w_min, sum(w) = 1."""
    n, m = X.shape
    u = np.full(m, 1.0 / m, dtype=np.float64)
    w_min = min(float(w_min), 0.99 / max(m, 1))

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        r = X @ w - y
        val = float(np.mean(r * r)) + l2_shrink * float(np.sum((w - u) ** 2))
        g = (2.0 / n) * (X.T @ r) + 2.0 * l2_shrink * (w - u)
        return val, g

    res = minimize(
        _obj,
        u,
        method="SLSQP",
        jac=True,
        bounds=[(w_min, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(m)}],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    w = np.clip(res.x, w_min, 1.0)
    return w / w.sum()


def solve_caruana_greedy(X: np.ndarray, y: np.ndarray, n_steps: int = 40) -> np.ndarray:
    """AutoGluon-style Caruana greedy forward selection with replacement minimizing L1 MAE."""
    n, m = X.shape
    counts = np.zeros(m, dtype=np.float64)
    cur_sum = np.zeros(n, dtype=np.float64)
    for step in range(1, n_steps + 1):
        best_j, best_mae = 0, float("inf")
        for j in range(m):
            cand = (cur_sum + X[:, j]) / step
            mae = float(np.mean(np.abs(cand - y)))
            if mae < best_mae:
                best_mae = mae
                best_j = j
        counts[best_j] += 1.0
        cur_sum += X[:, best_j]
    return counts / counts.sum()


def solve_prob_simplex(
    P_list: list[np.ndarray],
    y: np.ndarray,
    loss_kind: str = "log_loss",
    w_min: float = 0.0,
    l2_shrink: float = 0.0,
) -> np.ndarray:
    """Solve min LogLoss or Brier(sum_j w_j P_j, y) + l2_shrink * ||w - u||_2^2 s.t. w_j >= w_min, sum(w) = 1."""
    m = len(P_list)
    n = len(y)
    P = np.stack(P_list, axis=0)  # [M, N, 3]
    u = np.full(m, 1.0 / m, dtype=np.float64)
    w_min = min(float(w_min), 0.99 / max(m, 1))
    y_int = y.astype(int)
    y_oh = np.eye(3, dtype=np.float64)[y_int]

    def _obj(w: np.ndarray) -> float:
        blend = np.tensordot(w, P, axes=(0, 0))
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        blend /= blend.sum(axis=1, keepdims=True)
        if loss_kind == "brier":
            base = float(np.mean(np.sum((blend - y_oh) ** 2, axis=1)))
        else:
            base = float(-np.mean(np.log(blend[np.arange(n), y_int])))
        return base + l2_shrink * float(np.sum((w - u) ** 2))

    res = minimize(
        _obj,
        u,
        method="SLSQP",
        bounds=[(w_min, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"maxiter": 250, "ftol": 1e-9},
    )
    w = np.clip(res.x, w_min, 1.0)
    return w / w.sum()


def _fast_mcc_3class(yt: np.ndarray, yp: np.ndarray) -> float:
    """Exact Gorodkin 3-class MCC via 3x3 confusion counts (~50x faster than sklearn)."""
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3).astype(np.float64)
    c = float(cm[0, 0] + cm[1, 1] + cm[2, 2])
    s = float(cm.sum())
    pk = cm.sum(axis=0)
    tk = cm.sum(axis=1)
    denom_sq = (s * s - float(np.dot(pk, pk))) * (s * s - float(np.dot(tk, tk)))
    if denom_sq <= 0.0:
        return 0.0
    return (c * s - float(np.dot(pk, tk))) / float(np.sqrt(denom_sq))


def tune_prior_match_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Zero-MCC-overfit 2-scalar multipliers [1.0, m1, m2] matching predicted class frequencies to train priors."""
    priors = np.bincount(y_true.astype(np.int64), minlength=3).astype(np.float64)
    priors /= priors.sum()
    p0, p1, p2 = probs[:, 0], probs[:, 1], probs[:, 2]
    best_err, best_m = float("inf"), np.array([1.0, 1.0, 1.0], dtype=np.float64)
    for m1 in np.linspace(0.95, 1.85, 37):
        s1 = p1 * m1
        for m2 in np.linspace(0.85, 1.55, 29):
            s2 = p2 * m2
            yp = np.where((p0 >= s1) & (p0 >= s2), 0, np.where(s1 >= s2, 1, 2))
            freq = np.bincount(yp, minlength=3).astype(np.float64) / len(yp)
            err = float(np.sum(np.abs(freq - priors)))
            if err < best_err:
                best_err = err
                best_m = np.array([1.0, m1, m2], dtype=np.float64)
    return best_m


def tune_mcc_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Regularized coordinate grid search for 3-class probability multipliers [1.0, m1, m2] maximizing MCC."""
    yt = y_true.astype(np.int64)
    best_m = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    best_obj = _fast_mcc_3class(yt, np.argmax(probs, axis=1))
    p0, p1, p2 = probs[:, 0], probs[:, 1], probs[:, 2]
    for grid in (np.linspace(0.75, 1.55, 33), np.linspace(0.85, 1.40, 35)):
        for m1 in grid:
            s1 = p1 * m1
            p_m1 = (m1 - 1.0) ** 2
            for m2 in grid:
                s2 = p2 * m2
                yp = np.where((p0 >= s1) & (p0 >= s2), 0, np.where(s1 >= s2, 1, 2))
                obj = _fast_mcc_3class(yt, yp) - 0.003 * (p_m1 + (m2 - 1.0) ** 2)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_m = np.array([1.0, m1, m2], dtype=np.float64)
    return best_m


def tune_ordinal_cutpoints(scores: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Grid search for 2 monotone ordinal cutpoints (t1 < t2) on expected tier s = p1 + 2*p2 maximizing MCC."""
    yt = y_true.astype(np.int64)
    best_t1, best_t2 = 0.5, 1.5
    best_obj = _fast_mcc_3class(yt, np.where(scores < 0.5, 0, np.where(scores < 1.5, 1, 2)))
    for t1 in np.linspace(0.30, 0.85, 45):
        for t2 in np.linspace(max(t1 + 0.35, 1.05), 1.65, 45):
            yp = np.where(scores < t1, 0, np.where(scores < t2, 1, 2))
            obj = _fast_mcc_3class(yt, yp) - 0.002 * ((t1 - 0.55) ** 2 + (t2 - 1.35) ** 2)
            if obj > best_obj + 1e-6:
                best_obj = obj
                best_t1, best_t2 = float(t1), float(t2)
    return best_t1, best_t2


def _clf_subfamily(name: str) -> str:
    if name.startswith("TabPFN3"):
        return "TabPFN-3"
    if name.startswith("TabPFN26"):
        return "TabPFN-2.6"
    if name.startswith("TabPFN25"):
        return "TabPFN-2.5"
    if name.startswith("TabICL"):
        return "TabICLv2"
    if name.startswith("TabDPT"):
        return "TabDPT"
    if name.startswith("TabM"):
        return "TabM"
    if name.startswith("RealMLP"):
        return "RealMLP"
    if name.startswith("CatBoost"):
        return "CatBoost"
    if name.startswith(("LightGBM", "OrdinalLGBM")):
        return "LightGBM"
    if name.startswith("XGBoost"):
        return "XGBoost"
    if name.startswith("UniMol2"):
        return "UniMol2_3D"
    if name.startswith("CheMeleon"):
        return "CheMeleon_GNN"
    if name.startswith("hERG_Inh_"):
        return "hERG_Inh_Bridge"
    return name


# ── Load Unified Base Zoo + Best Stage 1 Censoring Models ───────────────────


def load_regression_zoo(target: str, censor: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load all clean base models + best Stage 1 censoring variants for a regression target."""
    names: list[str] = []
    oofs: list[np.ndarray] = []
    tests: list[np.ndarray] = []

    # 1. All Stage 2 base models
    for p in sorted(BASE_PREDS_DIR.glob(f"{target}__*.npz")):
        mname = p.stem.split("__", 1)[1]
        z = np.load(p)
        oof, te = z["oof"].astype(np.float64), z["test"].astype(np.float64)
        if np.isfinite(oof).all() and np.isfinite(te).all():
            names.append(mname)
            oofs.append(oof)
            tests.append(te)

    # 2. Winning Stage 1 censoring-trained models (best calibrated variant per backbone if better than C0!)
    c_csv = _THIS_DIR / "censoring_benchmark.csv"
    if target in CENSORED_TARGETS and c_csv.exists():
        cdf = pd.read_csv(c_csv)
        sub = cdf[cdf["target"] == target]
        for bb in sub["backbone"].unique():
            bb_sub = sub[(sub["backbone"] == bb) & (sub["method"] != "C0_Uncensored_MAE")].sort_values("best_rae")
            if len(bb_sub):
                best_row = bb_sub.iloc[0]
                fp = CENSOR_PREDS_DIR / f"{bb}__{best_row['method']}__{target}.npz"
                if fp.exists():
                    z = np.load(fp)
                    mname = f"{bb}_{best_row['method']}"
                    oof, te = z["oof_best"].astype(np.float64), z["test_best"].astype(np.float64)
                    if np.isfinite(oof).all() and np.isfinite(te).all():
                        names.append(mname)
                        oofs.append(oof)
                        tests.append(te)

    return names, np.column_stack(oofs), np.column_stack(tests)


def load_classification_zoo(
    herg_inh_oof: np.ndarray, herg_inh_te: np.ndarray, y_tier: np.ndarray, eq_m: np.ndarray, fold_id: np.ndarray
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Load all smooth-log-loss base classifiers + continuous hERG_Inhibition-to-Tier probability bridge."""
    names, oofs, tests = [], [], []
    for p in sorted(BASE_PREDS_DIR.glob("hERG_Tier__*.npz")):
        mname = p.stem.split("__", 1)[1]
        z = np.load(p)
        oof, te = z["oof"].astype(np.float64), z["test"].astype(np.float64)
        if oof.ndim == 2 and oof.shape[1] == 3 and np.isfinite(oof).all() and np.isfinite(te).all():
            oof = np.clip(oof, 1e-6, 1.0)
            oof /= oof.sum(axis=1, keepdims=True)
            te = np.clip(te, 1e-6, 1.0)
            te /= te.sum(axis=1, keepdims=True)
            names.append(mname)
            oofs.append(oof)
            tests.append(te)

    # Add strict 5-fold OOF continuous hERG_Inhibition -> 3-class calibrated probability bridge!
    oof_br = np.zeros((len(y_tier), 3), dtype=np.float64)
    te_br = np.zeros((len(herg_inh_te), 3), dtype=np.float64)
    # Use piecewise features [ŷ, max(0, ŷ-30), max(0, ŷ-70)] matching exact tier cutoffs (30%, 70%)
    def _feat(v: np.ndarray) -> np.ndarray:
        return np.column_stack([v, np.maximum(0.0, v - 30.0), np.maximum(0.0, v - 70.0)])

    for k in range(5):
        tr_m = (fold_id != k) & eq_m
        va_all = fold_id == k
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(_feat(herg_inh_oof[tr_m]), y_tier[tr_m].astype(int))
        oof_br[va_all] = lr.predict_proba(_feat(herg_inh_oof[va_all]))
        te_br += lr.predict_proba(_feat(herg_inh_te)) / 5.0
    names.append("hERG_Inh_PosLin_Bridge")
    oofs.append(oof_br)
    tests.append(te_br)
    return names, oofs, tests


# ── Evaluate ALL Simple Regression Meta-Learners via Strict Nested 5-Fold CV ─


def benchmark_regression_ensembles(
    target: str,
    names: list[str],
    X_oof: np.ndarray,
    X_test: np.ndarray,
    y_all: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, dict]]:
    """Run all 17 simple meta-learners via strict nested 5-fold Murcko scaffold CV."""
    m = len(names)
    lo, hi = ASSAY_BOUNDS[target]
    fams = [_model_family(nm) for nm in names]

    # Helper to pick top-K indices strictly on training folds (zero leakage!)
    def _rank_train(tr_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raes = np.array([compute_rae(y_all[tr_m], X_oof[tr_m, j]) for j in range(m)])
        return np.argsort(raes), raes

    def _family_champs(tr_m: np.ndarray) -> list[int]:
        order, _ = _rank_train(tr_m)
        seen, idxs = set(), []
        for j in order:
            if fams[j] not in seen:
                seen.add(fams[j])
                idxs.append(int(j))
        return idxs

    methods = [
        "01_BestSingleBase",
        "02_UniformMean_Top3",
        "03_UniformMean_Top5",
        "04_UniformMean_Top8",
        "05_UniformMean_FamilyChamps",
        "06_UniformMedian_Top8",
        "07_TrimmedMean_Top10",
        "08_InvRAE_Power10_Top10",
        "09_SoftmaxRAE_Top12",
        "10_PosLinear_L1_Simplex_All",
        "11_StrictlyPosLinear_L1_Floor_Champs",
        "12_StrictlyPosLinear_L1_Dirichlet_Top12",
        "13_StrictlyPosLinear_L1_Dirichlet_All",
        "14_StrictlyPosLinear_L2_NNLS_Top12",
        "15_PosLinear_L1_Intercept_Top12",
        "15b_StrictlyPos_L1_FloorIntercept_Top12",
        "15c_PosLinear_L1_Intercept_All",
        "15d_StrictlyPos_L1_Intercept_Champs",
        "16_Caruana_Greedy_NonNeg",
        "17_Unconstrained_Ridge_Control",
        "18_Unconstrained_L1_Control",
    ]

    results_rows: list[dict] = []
    preds_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    weights_map: dict[str, dict] = {}

    for mname in methods:
        nested_oof = np.zeros(len(y_all), dtype=np.float64)
        test_preds = np.zeros(len(X_test), dtype=np.float64)
        in_sample_raes: list[float] = []
        fold_w_list: list[np.ndarray] = []

        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            Xtr, ytr = X_oof[tr_m], y_all[tr_m]
            Xva, Xte = X_oof[va_all], X_test
            order, tr_raes = _rank_train(tr_m)
            w_full = np.zeros(m, dtype=np.float64)
            b_int = 0.0

            if mname == "01_BestSingleBase":
                w_full[order[0]] = 1.0
            elif mname == "02_UniformMean_Top3":
                w_full[order[: min(3, m)]] = 1.0 / min(3, m)
            elif mname == "03_UniformMean_Top5":
                w_full[order[: min(5, m)]] = 1.0 / min(5, m)
            elif mname == "04_UniformMean_Top8":
                w_full[order[: min(8, m)]] = 1.0 / min(8, m)
            elif mname == "05_UniformMean_FamilyChamps":
                ch = _family_champs(tr_m)
                w_full[ch] = 1.0 / len(ch)
            elif mname == "06_UniformMedian_Top8":
                idx = order[: min(8, m)]
                in_sample_raes.append(compute_rae(ytr, np.median(Xtr[:, idx], axis=1)))
                nested_oof[va_all] = np.median(Xva[:, idx], axis=1)
                test_preds += np.median(Xte[:, idx], axis=1) / 5.0
                w_full[idx] = 1.0 / len(idx)
                fold_w_list.append(w_full)
                continue
            elif mname == "07_TrimmedMean_Top10":
                idx = order[: min(10, m)]
                def _tmean(arr: np.ndarray) -> np.ndarray:
                    s = np.sort(arr, axis=1)
                    return np.mean(s[:, 1:-1], axis=1) if s.shape[1] >= 4 else np.mean(s, axis=1)
                in_sample_raes.append(compute_rae(ytr, _tmean(Xtr[:, idx])))
                nested_oof[va_all] = _tmean(Xva[:, idx])
                test_preds += _tmean(Xte[:, idx]) / 5.0
                w_full[idx] = 1.0 / len(idx)
                fold_w_list.append(w_full)
                continue
            elif mname == "08_InvRAE_Power10_Top10":
                idx = order[: min(10, m)]
                raw_w = np.power(1.0 / np.maximum(tr_raes[idx], 1e-4), 10.0)
                w_full[idx] = raw_w / raw_w.sum()
            elif mname == "09_SoftmaxRAE_Top12":
                idx = order[: min(12, m)]
                # Choose softmax temperature strictly on train folds
                best_t, best_sc = 0.01, float("inf")
                for tau in (0.002, 0.005, 0.01, 0.02, 0.05):
                    z = -(tr_raes[idx] - tr_raes[idx].min()) / tau
                    ww = np.exp(np.clip(z, -40, 0))
                    ww /= ww.sum()
                    sc = compute_rae(ytr, Xtr[:, idx] @ ww)
                    if sc < best_sc:
                        best_sc, best_t = sc, tau
                z = -(tr_raes[idx] - tr_raes[idx].min()) / best_t
                ww = np.exp(np.clip(z, -40, 0))
                w_full[idx] = ww / ww.sum()
            elif mname == "10_PosLinear_L1_Simplex_All":
                w_full, b_int = solve_l1_simplex(Xtr, ytr, w_min=0.0, l2_shrink=0.0)
            elif mname == "11_StrictlyPosLinear_L1_Floor_Champs":
                ch = _family_champs(tr_m)
                w_sub, b_int = solve_l1_simplex(Xtr[:, ch], ytr, w_min=0.02, l2_shrink=0.02)
                w_full[ch] = w_sub
            elif mname == "12_StrictlyPosLinear_L1_Dirichlet_Top12":
                idx = order[: min(12, m)]
                w_sub, b_int = solve_l1_simplex(Xtr[:, idx], ytr, w_min=0.015, l2_shrink=0.05)
                w_full[idx] = w_sub
            elif mname == "13_StrictlyPosLinear_L1_Dirichlet_All":
                w_full, b_int = solve_l1_simplex(Xtr, ytr, w_min=0.005, l2_shrink=0.08)
            elif mname == "14_StrictlyPosLinear_L2_NNLS_Top12":
                idx = order[: min(12, m)]
                w_full[idx] = solve_l2_simplex(Xtr[:, idx], ytr, w_min=0.015, l2_shrink=0.05)
            elif mname == "15_PosLinear_L1_Intercept_Top12":
                idx = order[: min(12, m)]
                w_sub, b_int = solve_l1_simplex(Xtr[:, idx], ytr, w_min=0.0, l2_shrink=0.02, allow_intercept=True)
                w_full[idx] = w_sub
            elif mname == "15b_StrictlyPos_L1_FloorIntercept_Top12":
                idx = order[: min(12, m)]
                w_sub, b_int = solve_l1_simplex(Xtr[:, idx], ytr, w_min=0.015, l2_shrink=0.03, allow_intercept=True)
                w_full[idx] = w_sub
            elif mname == "15c_PosLinear_L1_Intercept_All":
                w_full, b_int = solve_l1_simplex(Xtr, ytr, w_min=0.0, l2_shrink=0.02, allow_intercept=True)
            elif mname == "15d_StrictlyPos_L1_Intercept_Champs":
                ch = _family_champs(tr_m)
                w_sub, b_int = solve_l1_simplex(Xtr[:, ch], ytr, w_min=0.02, l2_shrink=0.02, allow_intercept=True)
                w_full[ch] = w_sub
            elif mname == "16_Caruana_Greedy_NonNeg":
                w_full = solve_caruana_greedy(Xtr, ytr, n_steps=40)
            elif mname == "17_Unconstrained_Ridge_Control":
                rc = RidgeCV(alphas=np.logspace(-2, 4, 25))
                rc.fit(Xtr, ytr)
                w_full = rc.coef_.copy()
                b_int = float(rc.intercept_)
            elif mname == "18_Unconstrained_L1_Control":
                qr = QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs")
                qr.fit(Xtr, ytr)
                w_full = qr.coef_.copy()
                b_int = float(qr.intercept_)

            pred_tr = Xtr @ w_full + b_int
            in_sample_raes.append(compute_rae(ytr, pred_tr))
            nested_oof[va_all] = np.clip(Xva @ w_full + b_int, lo, hi) if target in CENSORED_TARGETS else (Xva @ w_full + b_int)
            te_k = np.clip(Xte @ w_full + b_int, lo, hi) if target in CENSORED_TARGETS else (Xte @ w_full + b_int)
            test_preds += te_k / 5.0
            fold_w_list.append(w_full)

        nested_rae = compute_rae(y_all[eq_m], nested_oof[eq_m])
        in_rae = float(np.mean(in_sample_raes))
        mean_w = np.mean(fold_w_list, axis=0)
        n_pos = int(np.sum(mean_w > 0.005))
        n_neg = int(np.sum(mean_w < -0.005))
        # Effective number of models (inverse Herfindahl index 1 / sum(w^2))
        w_norm = np.abs(mean_w) / max(np.sum(np.abs(mean_w)), 1e-12)
        eff_k = float(1.0 / max(np.sum(w_norm * w_norm), 1e-12))

        results_rows.append(
            {
                "target": target,
                "method": mname,
                "nested_oof_rae": round(nested_rae, 5),
                "insample_rae": round(in_rae, 5),
                "overfit_gap": round(nested_rae - in_rae, 5),
                "n_active_pos": n_pos,
                "n_active_neg": n_neg,
                "eff_n_models": round(eff_k, 2),
            }
        )
        preds_map[mname] = (nested_oof, test_preds)
        weights_map[mname] = {
            names[j]: round(float(mean_w[j]), 4)
            for j in np.argsort(-np.abs(mean_w))
            if abs(float(mean_w[j])) > 0.002
        }

    return pd.DataFrame(results_rows), preds_map, weights_map


# ── Evaluate ALL Simple Classification Meta-Learners (hERG_Tier, Nested CV) ─


def benchmark_classification_ensembles(
    names: list[str],
    P_oofs: list[np.ndarray],
    P_tests: list[np.ndarray],
    y_tier: np.ndarray,
    eq_m: np.ndarray,
    fold_id: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[str, dict]]:
    """Run all simple probability ensembles on hERG_Tier via strict nested 5-fold Murcko scaffold CV."""
    m = len(names)
    subfams = [_clf_subfamily(n) for n in names]
    methods = [
        "01_BestSingleClf",
        "02_UniformProb_Top5",
        "03_UniformProb_Top8",
        "04_UniformProb_All",
        "05_SoftmaxLogLoss_Top10",
        "06_StrictlyPos_LogLoss_Simplex_All",
        "07_StrictlyPos_LogLoss_Dirichlet_Top10",
        "08_StrictlyPos_Brier_Dirichlet_Top10",
        "09_StrictlyPos_LogLoss_Floor_All",
        "10_UniformProb_Top5_Diverse",
        "11_UniformProb_Top8_Diverse",
        "12_StrictlyPos_LogLoss_DiverseChamps",
        "13_OrdinalCutpoints_Top5_Diverse",
    ]
    rows: list[dict] = []
    preds_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    weights_map: dict[str, dict] = {}

    def _diverse_order(order: np.ndarray) -> list[int]:
        seen, out = set(), []
        for j in order:
            sf = subfams[int(j)]
            if sf not in seen:
                seen.add(sf)
                out.append(int(j))
        return out

    for mname in methods:
        nested_probs = np.zeros((len(y_tier), 3), dtype=np.float64)
        test_probs = np.zeros((len(P_tests[0]), 3), dtype=np.float64)
        nested_pred_raw = np.zeros(len(y_tier), dtype=int)
        nested_pred_cal = np.zeros(len(y_tier), dtype=int)
        nested_pred_pm = np.zeros(len(y_tier), dtype=int)
        fold_mults, fold_pm, fold_cuts, fold_ws, in_mccs, in_mccs_pm = [], [], [], [], [], []
        is_ord = mname == "13_OrdinalCutpoints_Top5_Diverse"

        for k in range(5):
            tr_m = (fold_id != k) & eq_m
            va_all = fold_id == k
            ytr = y_tier[tr_m].astype(int)
            tr_lls = np.array([log_loss(ytr, P_oofs[j][tr_m], labels=[0, 1, 2]) for j in range(m)])
            order = np.argsort(tr_lls)
            div = _diverse_order(order)
            w = np.zeros(m, dtype=np.float64)

            if mname == "01_BestSingleClf":
                w[order[0]] = 1.0
            elif mname == "02_UniformProb_Top5":
                w[order[: min(5, m)]] = 1.0 / min(5, m)
            elif mname == "03_UniformProb_Top8":
                w[order[: min(8, m)]] = 1.0 / min(8, m)
            elif mname == "04_UniformProb_All":
                w[:] = 1.0 / m
            elif mname == "05_SoftmaxLogLoss_Top10":
                idx = order[: min(10, m)]
                z = -(tr_lls[idx] - tr_lls[idx].min()) / 0.015
                ww = np.exp(np.clip(z, -40, 0))
                w[idx] = ww / ww.sum()
            elif mname == "06_StrictlyPos_LogLoss_Simplex_All":
                w = solve_prob_simplex([P[tr_m] for P in P_oofs], ytr, "log_loss", w_min=0.0, l2_shrink=0.0)
            elif mname == "07_StrictlyPos_LogLoss_Dirichlet_Top10":
                idx = order[: min(10, m)]
                w[idx] = solve_prob_simplex([P_oofs[j][tr_m] for j in idx], ytr, "log_loss", w_min=0.015, l2_shrink=0.04)
            elif mname == "08_StrictlyPos_Brier_Dirichlet_Top10":
                idx = order[: min(10, m)]
                w[idx] = solve_prob_simplex([P_oofs[j][tr_m] for j in idx], ytr, "brier", w_min=0.015, l2_shrink=0.04)
            elif mname == "09_StrictlyPos_LogLoss_Floor_All":
                w = solve_prob_simplex([P[tr_m] for P in P_oofs], ytr, "log_loss", w_min=0.01, l2_shrink=0.06)
            elif mname in ("10_UniformProb_Top5_Diverse", "13_OrdinalCutpoints_Top5_Diverse"):
                idx = div[: min(5, len(div))]
                w[idx] = 1.0 / len(idx)
            elif mname == "11_UniformProb_Top8_Diverse":
                idx = div[: min(8, len(div))]
                w[idx] = 1.0 / len(idx)
            elif mname == "12_StrictlyPos_LogLoss_DiverseChamps":
                w[div] = solve_prob_simplex([P_oofs[j][tr_m] for j in div], ytr, "log_loss", w_min=0.02, l2_shrink=0.04)

            p_tr = sum(w[j] * P_oofs[j][tr_m] for j in range(m))
            p_va = sum(w[j] * P_oofs[j][va_all] for j in range(m))
            p_te = sum(w[j] * P_tests[j] for j in range(m))

            nested_probs[va_all] = p_va
            test_probs += p_te / 5.0
            nested_pred_raw[va_all] = np.argmax(p_va, axis=1)
            pm_m = tune_prior_match_multipliers(p_tr, ytr)
            in_mccs_pm.append(_fast_mcc_3class(ytr, np.argmax(p_tr * pm_m, axis=1)))
            nested_pred_pm[va_all] = np.argmax(p_va * pm_m, axis=1)
            fold_pm.append(pm_m)
            if is_ord:
                s_tr = p_tr[:, 1] + 2.0 * p_tr[:, 2]
                s_va = p_va[:, 1] + 2.0 * p_va[:, 2]
                t1, t2 = tune_ordinal_cutpoints(s_tr, ytr)
                in_mccs.append(_fast_mcc_3class(ytr, np.where(s_tr < t1, 0, np.where(s_tr < t2, 1, 2))))
                nested_pred_cal[va_all] = np.where(s_va < t1, 0, np.where(s_va < t2, 1, 2))
                fold_cuts.append((t1, t2))
            else:
                mult = tune_mcc_multipliers(p_tr, ytr)
                in_mccs.append(_fast_mcc_3class(ytr, np.argmax(p_tr * mult, axis=1)))
                nested_pred_cal[va_all] = np.argmax(p_va * mult, axis=1)
                fold_mults.append(mult)
            fold_ws.append(w)

        yt = y_tier[eq_m].astype(int)
        ll = log_loss(yt, np.clip(nested_probs[eq_m], 1e-7, 1.0), labels=[0, 1, 2])
        mcc_raw = matthews_corrcoef(yt, nested_pred_raw[eq_m])
        mcc_cal = matthews_corrcoef(yt, nested_pred_cal[eq_m])
        mcc_pm = matthews_corrcoef(yt, nested_pred_pm[eq_m])
        mean_w = np.mean(fold_ws, axis=0)
        mean_pm = np.mean(fold_pm, axis=0)
        test_pred_pm = np.argmax(test_probs * mean_pm, axis=1)
        if is_ord:
            t1_m = float(np.mean([c[0] for c in fold_cuts]))
            t2_m = float(np.mean([c[1] for c in fold_cuts]))
            s_te = test_probs[:, 1] + 2.0 * test_probs[:, 2]
            test_pred_cal = np.where(s_te < t1_m, 0, np.where(s_te < t2_m, 1, 2))
        else:
            mean_mult = np.mean(fold_mults, axis=0)
            test_pred_cal = np.argmax(test_probs * mean_mult, axis=1)
        test_pred_raw = np.argmax(test_probs, axis=1)

        rows.append(
            {
                "method": mname,
                "nested_log_loss": round(ll, 5),
                "nested_mcc_argmax": round(mcc_raw, 5),
                "nested_mcc_prior_match": round(mcc_pm, 5),
                "nested_mcc_tuned": round(mcc_cal, 5),
                "overfit_gap_pm": round(float(np.mean(in_mccs_pm)) - mcc_pm, 5),
                "overfit_gap_mcc": round(float(np.mean(in_mccs)) - mcc_cal, 5),
                "n_active_pos": int(np.sum(mean_w > 0.005)),
            }
        )
        # Pick best nested-CV decision rule (prior-match, direct-tuned, or raw argmax)
        best_rule = max([(mcc_pm, nested_pred_pm, test_pred_pm), (mcc_cal, nested_pred_cal, test_pred_cal), (mcc_raw, nested_pred_raw, test_pred_raw)], key=lambda x: x[0])
        preds_map[mname] = (
            best_rule[1],
            best_rule[2],
            nested_probs,
            test_probs,
        )
        weights_map[mname] = {
            names[j]: round(float(mean_w[j]), 4)
            for j in np.argsort(-mean_w)
            if float(mean_w[j]) > 0.002
        }

    clf_df_out = pd.DataFrame(rows)
    clf_df_out["nested_mcc_best"] = np.maximum.reduce(
        [clf_df_out["nested_mcc_prior_match"], clf_df_out["nested_mcc_tuned"], clf_df_out["nested_mcc_argmax"]]
    )
    return clf_df_out.sort_values("nested_mcc_best", ascending=False), preds_map, weights_map


def main() -> None:
    data = load_aligned_datasets()
    tr, _te, splits, fold_id, y_eval, censor, herg_tier = (
        data["train"],
        data["test"],
        data["splits"],
        data["fold_id"],
        data["y_eval"],
        data["censor"],
        data["herg_tier"],
    )

    all_reg_dfs: list[pd.DataFrame] = []
    all_reg_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    all_reg_weights: dict[str, dict[str, dict]] = {}
    base_leaderboard_rows: list[dict] = []

    print("=== Stage 3A: Evaluating 21 Simple Meta-Learners across 5 Regression Targets (Nested Scaffold CV) ===", flush=True)
    for tgt in ALL_REG_TARGETS:
        cd = censor[tgt]
        y_all, eq_m = cd["y"], cd["eq"]
        names, X_oof, X_test = load_regression_zoo(tgt, censor)
        print(f"\n--- {tgt} ({len(names)} base models across {len({_model_family(n) for n in names})} families) ---", flush=True)
        for j, nm in enumerate(names):
            base_leaderboard_rows.append(
                {
                    "target": tgt,
                    "model": nm,
                    "family": _model_family(nm),
                    "oof_rae": round(compute_rae(y_all[eq_m], X_oof[eq_m, j]), 5),
                }
            )
        df_t, pmap, wmap = benchmark_regression_ensembles(tgt, names, X_oof, X_test, y_all, eq_m, fold_id)
        all_reg_dfs.append(df_t)
        all_reg_preds[tgt] = pmap
        all_reg_weights[tgt] = wmap
        print(df_t.sort_values("nested_oof_rae").head(8).to_string(index=False), flush=True)

    reg_df = pd.concat(all_reg_dfs, ignore_index=True)
    reg_df.to_csv(_THIS_DIR / "simple_ensembles_reg.csv", index=False)
    pd.DataFrame(base_leaderboard_rows).to_csv(_THIS_DIR / "base_zoo_leaderboard.csv", index=False)

    # Macro 4-endpoint Track 1 MA-RAE summary across ALL 18 meta-learners!
    t1_df = (
        reg_df[reg_df["target"].isin(SUBMISSION_REGRESSION_TARGETS)]
        .groupby("method", as_index=False)[["nested_oof_rae", "insample_rae", "overfit_gap", "n_active_pos", "n_active_neg", "eff_n_models"]]
        .mean()
        .sort_values("nested_oof_rae")
    )
    t1_df.to_csv(_THIS_DIR / "simple_ensembles_track1_summary.csv", index=False)
    print("\n=== TRACK 1 MACRO 4-ENDPOINT MA-RAE (STRICT NESTED 5-FOLD MURCKO SCAFFOLD CV) ===", flush=True)
    print(t1_df.to_string(index=False), flush=True)

    # Pick the BEST strictly positive linear method (no negative weights!)
    pos_only = t1_df[t1_df["n_active_neg"] == 0]
    best_t1_method = str(pos_only.iloc[0]["method"])
    best_t1_marae = float(pos_only.iloc[0]["nested_oof_rae"])
    print(f"\n>>> BEST STRICTLY POSITIVE LINEAR TRACK 1 ENSEMBLE: {best_t1_method} (MA-RAE = {best_t1_marae:.4f}) <<<", flush=True)

    # ── Stage 3B: Track 2 (hERG_Tier) Simple Probability Ensembles ───────────
    print("\n=== Stage 3B: Evaluating 13 Simple Probability Ensembles on hERG_Tier (Nested Scaffold CV) ===", flush=True)
    hi_oof, hi_te = all_reg_preds["hERG_Inhibition"]["15c_PosLinear_L1_Intercept_All"]
    ht_eq = np.isfinite(herg_tier)
    c_names, c_oofs, c_tests = load_classification_zoo(hi_oof, hi_te, herg_tier, ht_eq, fold_id)
    print(f"Loaded {len(c_names)} smooth-log-loss base classifiers + continuous hERG_Inh bridge.", flush=True)
    for nm, op in zip(c_names, c_oofs, strict=True):
        yt = herg_tier[ht_eq].astype(int)
        print(
            f"  [CLF BASE {nm:26s}] LogLoss={log_loss(yt, op[ht_eq], labels=[0,1,2]):.4f} | "
            f"MCC(argmax)={matthews_corrcoef(yt, np.argmax(op[ht_eq], axis=1)):.4f}",
            flush=True,
        )

    clf_df, clf_pmap, clf_wmap = benchmark_classification_ensembles(c_names, c_oofs, c_tests, herg_tier, ht_eq, fold_id)
    clf_df.to_csv(_THIS_DIR / "simple_ensembles_herg.csv", index=False)
    print("\n=== TRACK 2 hERG_Tier SIMPLE PROBABILITY ENSEMBLES (STRICT NESTED 5-FOLD SCAFFOLD CV) ===", flush=True)
    print(clf_df.to_string(index=False), flush=True)

    best_t2_row = clf_df.iloc[0]
    best_t2_method = str(best_t2_row["method"])
    best_t2_mcc = float(best_t2_row["nested_mcc_best"])
    print(f"\n>>> BEST STRICTLY POSITIVE TRACK 2 ENSEMBLE: {best_t2_method} (MCC = {best_t2_mcc:.4f}) <<<", flush=True)

    # ── Export Winning Strictly Positive Ensemble OOF, Weights & Submissions ─
    oof_out = pd.DataFrame({ID_COL: tr[ID_COL], SMILES_COL: tr[SMILES_COL]})
    adme_test: dict[str, np.ndarray] = {}
    win_weights: dict[str, dict] = {}
    for tgt in ALL_REG_TARGETS:
        oof_t, te_t = all_reg_preds[tgt][best_t1_method]
        oof_out[tgt] = oof_t
        win_weights[tgt] = all_reg_weights[tgt][best_t1_method]
        if tgt in SUBMISSION_REGRESSION_TARGETS:
            adme_test[tgt] = np.power(10.0, te_t) if tgt in LOG10_TARGETS else te_t

    ht_oof_pred, ht_te_pred, ht_oof_probs, _ht_te_probs = clf_pmap[best_t2_method]
    oof_out["hERG_Tier"] = ht_oof_pred
    for c in range(3):
        oof_out[f"hERG_Tier_p{c}"] = ht_oof_probs[:, c]
    win_weights["hERG_Tier"] = clf_wmap[best_t2_method]

    oof_out.to_csv(_THIS_DIR / "oof_predictions.csv", index=False)
    (_THIS_DIR / "winning_positive_weights.json").write_text(
        json.dumps(
            {
                "best_track1_method": best_t1_method,
                "best_track2_method": best_t2_method,
                "weights": win_weights,
            },
            indent=2,
        )
    )

    metrics_df, _headline = evaluate_oof(y_eval, oof_out, splits)
    metrics_df.to_csv(_THIS_DIR / "metrics.csv", index=False)
    print("\n=== Official Challenge Metric Evaluation (Winning Strictly Positive Linear Ensemble) ===", flush=True)
    print_metrics_summary(metrics_df)

    adme_path, herg_path = save_and_verify_submissions(_THIS_DIR / "submission", adme_test, ht_te_pred.astype(int))
    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print("\nVerified submissions:")
    for col in SUBMISSION_REGRESSION_TARGETS:
        print(f"  {col:20s}: min={adme_df[col].min():.4f}, med={adme_df[col].median():.4f}, max={adme_df[col].max():.4f}")
    dist = herg_df["hERG_Tier"].value_counts().sort_index().to_dict()
    pct = {k: f"{100 * v / len(herg_df):.1f}%" for k, v in dist.items()}
    print(f"  hERG_Tier dist      : {dist} ({pct})")


if __name__ == "__main__":
    main()
