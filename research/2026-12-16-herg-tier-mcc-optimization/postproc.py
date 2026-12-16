"""Strictly nested-CV post-processing, calibration, and fusion utilities for 3-class hERG_Tier MCC."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score
from sklearn.preprocessing import StandardScaler

TRAIN_PRIOR = np.array([4361 / 6479, 1053 / 6479, 1065 / 6479], dtype=np.float64)


def fast_mcc_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact 3-class Matthews Correlation Coefficient matching sklearn to machine precision."""
    # Confusion matrix C[i, j] = count(y_true == i & y_pred == j)
    idx = y_true * 3 + y_pred
    cm = np.bincount(idx, minlength=9).reshape(3, 3).astype(np.float64)
    s = cm.sum()
    if s == 0:
        return 0.0
    c = np.trace(cm)
    t = cm.sum(axis=1)  # true class totals
    p = cm.sum(axis=0)  # predicted class totals
    num = c * s - float(np.dot(p, t))
    den_sq = (s * s - float(np.dot(p, p))) * (s * s - float(np.dot(t, t)))
    if den_sq <= 0.0:
        return 0.0
    return num / np.sqrt(den_sq)


def compute_diagnostics(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MCC, fold stability, per-class recall, and OOF/test class distributions."""
    yt = y_true[valid_mask].astype(int)
    yp = oof_pred[valid_mask].astype(int)
    fold_mccs = []
    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        m = valid_mask[te]
        if m.sum() > 0:
            fold_mccs.append(
                float(matthews_corrcoef(y_true[te[m]].astype(int), oof_pred[te[m]].astype(int)))
            )

    rec = recall_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
    oof_dist = np.bincount(yp, minlength=3) / len(yp)
    out = {
        "oof_mcc": float(matthews_corrcoef(yt, yp)),
        "fold_mcc_mean": float(np.mean(fold_mccs)),
        "fold_mcc_std": float(np.std(fold_mccs)),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "recall_0": float(rec[0]),
        "recall_1": float(rec[1]),
        "recall_2": float(rec[2]),
        "oof_pct_0": float(100.0 * oof_dist[0]),
        "oof_pct_1": float(100.0 * oof_dist[1]),
        "oof_pct_2": float(100.0 * oof_dist[2]),
        "oof_prior_l1": float(np.abs(oof_dist - TRAIN_PRIOR).sum()),
    }
    if test_pred is not None:
        tp = np.asarray(test_pred, dtype=int)
        te_dist = np.bincount(tp, minlength=3) / len(tp)
        out["test_pct_0"] = float(100.0 * te_dist[0])
        out["test_pct_1"] = float(100.0 * te_dist[1])
        out["test_pct_2"] = float(100.0 * te_dist[2])
        out["test_prior_l1"] = float(np.abs(te_dist - TRAIN_PRIOR).sum())
    else:
        out["test_pct_0"] = np.nan
        out["test_pct_1"] = np.nan
        out["test_pct_2"] = np.nan
        out["test_prior_l1"] = np.nan
    return out


def _score_with_prior_reg(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> float:
    """Objective combining exact 3-class MCC with optional prior regularization."""
    n = len(y_pred)
    counts = np.bincount(y_pred, minlength=3)
    dist = counts / n
    if min_tier1_pct > 0.0 and dist[1] < min_tier1_pct:
        return -2.0 + dist[1]  # smooth fallback if grid point violates floor
    mcc = fast_mcc_3class(y_true, y_pred)
    if prior_l1_penalty > 0.0:
        return mcc - prior_l1_penalty * float(np.abs(dist - TRAIN_PRIOR).sum())
    return mcc


# ---------------------------------------------------------------------------
# 1. Probability calibration (strictly fit on in-fold splits)
# ---------------------------------------------------------------------------


def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass NLL."""
    log_p = np.log(_clip_probs(probs))

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        q = _softmax(log_p / t)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y_true)), y_true], 1e-12, 1.0))))

    res = minimize(nll, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    return _softmax(np.log(_clip_probs(probs)) / temp)


def nested_cv_calibrate_probs(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    method: str = "temperature",
    test_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Strictly nested-CV probability calibration: 'temperature', 'platt', or 'isotonic'."""
    n = len(y_true)
    cal_oof = np.zeros((n, 3), dtype=np.float64)
    cal_test_folds: list[np.ndarray] = []
    temps: list[float] = []

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask

        yt_fit = y_true[fit_m].astype(int)
        p_fit = _clip_probs(oof_probs[fit_m])
        p_te = _clip_probs(oof_probs[te])
        p_sub = _clip_probs(test_probs) if test_probs is not None else None

        if method == "temperature":
            t = fit_temperature(yt_fit, p_fit)
            temps.append(t)
            cal_oof[te] = apply_temperature(p_te, t)
            if p_sub is not None:
                cal_test_folds.append(apply_temperature(p_sub, t))
        elif method == "platt":
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(np.log(p_fit), yt_fit)
            cal_oof[te] = lr.predict_proba(np.log(p_te))
            if p_sub is not None:
                cal_test_folds.append(lr.predict_proba(np.log(p_sub)))
        elif method == "isotonic":
            te_cols = np.zeros_like(p_te)
            sub_cols = np.zeros_like(p_sub) if p_sub is not None else None
            for c in range(3):
                iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
                iso.fit(p_fit[:, c], (yt_fit == c).astype(float))
                te_cols[:, c] = iso.predict(p_te[:, c])
                if sub_cols is not None and p_sub is not None:
                    sub_cols[:, c] = iso.predict(p_sub[:, c])
            cal_oof[te] = te_cols / te_cols.sum(axis=1, keepdims=True)
            if sub_cols is not None:
                cal_test_folds.append(sub_cols / sub_cols.sum(axis=1, keepdims=True))
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    cal_test = np.mean(cal_test_folds, axis=0) if cal_test_folds else None
    meta = {"method": method}
    if temps:
        meta["mean_temperature"] = float(np.mean(temps))
        meta["fold_temperatures"] = [round(t, 4) for t in temps]
    return cal_oof, cal_test, meta


# ---------------------------------------------------------------------------
# 2. Multiclass probability multiplier tuning (m0=1, m1, m2)
# ---------------------------------------------------------------------------


def fit_class_multipliers(
    y_true: np.ndarray,
    probs: np.ndarray,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[float, float]:
    """Coarse-to-fine grid search for (m1, m2) with m0=1 maximizing MCC (+ optional prior reg)."""
    p = _clip_probs(probs)
    best_score = -1e9
    best_pair = (1.0, 1.0)

    # Coarse log-spaced grid (25 x 25 = 625 evaluations)
    m1_grid = np.exp(np.linspace(np.log(0.25), np.log(2.5), 25))
    m2_grid = np.exp(np.linspace(np.log(0.40), np.log(3.5), 25))
    p0 = p[:, 0]
    p1 = p[:, 1]
    p2 = p[:, 2]

    for m1 in m1_grid:
        s1 = p1 * m1
        for m2 in m2_grid:
            s2 = p2 * m2
            pred = np.where((s2 >= p0) & (s2 >= s1), 2, np.where(s1 >= p0, 1, 0))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(m1), float(m2))

    # Fine local refinement around coarse winner (15 x 15 = 225 evaluations)
    bm1, bm2 = best_pair
    f1_grid = np.linspace(max(0.15, bm1 * 0.78), bm1 * 1.25, 15)
    f2_grid = np.linspace(max(0.25, bm2 * 0.78), bm2 * 1.25, 15)
    for m1 in f1_grid:
        s1 = p1 * m1
        for m2 in f2_grid:
            s2 = p2 * m2
            pred = np.where((s2 >= p0) & (s2 >= s1), 2, np.where(s1 >= p0, 1, 0))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(m1), float(m2))

    return best_pair


def apply_class_multipliers(probs: np.ndarray, m1: float, m2: float) -> np.ndarray:
    scaled = np.asarray(probs, dtype=np.float64) * np.array([1.0, m1, m2])
    return np.argmax(scaled, axis=1).astype(int)


def nested_cv_multipliers(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_probs: np.ndarray | None = None,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Strictly nested-CV (4-in / 1-out) class multiplier optimization."""
    n = len(y_true)
    oof_pred = np.zeros(n, dtype=int)
    fold_params: list[tuple[float, float]] = []

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask
        m1, m2 = fit_class_multipliers(
            y_true[fit_m].astype(int),
            oof_probs[fit_m],
            prior_l1_penalty=prior_l1_penalty,
            min_tier1_pct=min_tier1_pct,
        )
        fold_params.append((m1, m2))
        oof_pred[te] = apply_class_multipliers(oof_probs[te], m1, m2)

    # Geometric mean of positive multipliers across folds for test application
    geo_m1 = float(np.exp(np.mean([np.log(x[0]) for x in fold_params])))
    geo_m2 = float(np.exp(np.mean([np.log(x[1]) for x in fold_params])))
    test_pred = (
        apply_class_multipliers(test_probs, geo_m1, geo_m2) if test_probs is not None else None
    )
    meta = {
        "m1": round(geo_m1, 4),
        "m2": round(geo_m2, 4),
        "fold_m1": [round(x[0], 4) for x in fold_params],
        "fold_m2": [round(x[1], 4) for x in fold_params],
        "prior_l1_penalty": prior_l1_penalty,
        "min_tier1_pct": min_tier1_pct,
    }
    return oof_pred, test_pred, meta


# ---------------------------------------------------------------------------
# 3. Ordinal binary decoding (q1 = P(y >= 30%), q2 = P(y >= 70%))
# ---------------------------------------------------------------------------


def ordinal_to_3class_probs(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Frank & Hall monotonic ordinal probability decomposition."""
    q1c = np.clip(np.asarray(q1, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    q2c = np.clip(np.asarray(q2, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    q2_mon = np.minimum(q1c, q2c)
    p0 = 1.0 - q1c
    p1 = np.maximum(q1c - q2_mon, 1e-6)
    p2 = q2_mon
    probs = np.column_stack([p0, p1, p2])
    return probs / probs.sum(axis=1, keepdims=True)


def fit_ordinal_thresholds(
    y_true: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[float, float]:
    """Grid-search cumulative decision thresholds (p1, p2) maximizing 3-class MCC."""
    best_score = -1e9
    best_pair = (0.5, 0.5)
    p1_grid = np.linspace(0.20, 0.80, 31)
    p2_grid = np.linspace(0.15, 0.75, 31)
    for p1 in p1_grid:
        g1 = q1 >= p1
        for p2 in p2_grid:
            pred = np.where(q2 >= p2, 2, np.where(g1, 1, 0))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(p1), float(p2))

    # Fine refinement
    bp1, bp2 = best_pair
    for p1 in np.linspace(max(0.10, bp1 - 0.04), min(0.90, bp1 + 0.04), 17):
        g1 = q1 >= p1
        for p2 in np.linspace(max(0.10, bp2 - 0.04), min(0.90, bp2 + 0.04), 17):
            pred = np.where(q2 >= p2, 2, np.where(g1, 1, 0))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(p1), float(p2))
    return best_pair


def apply_ordinal_thresholds(q1: np.ndarray, q2: np.ndarray, p1: float, p2: float) -> np.ndarray:
    return np.where(q2 >= p2, 2, np.where(q1 >= p1, 1, 0)).astype(int)


def nested_cv_ordinal_thresholds(
    y_true: np.ndarray,
    oof_q1: np.ndarray,
    oof_q2: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_q1: np.ndarray | None = None,
    test_q2: np.ndarray | None = None,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    n = len(y_true)
    oof_pred = np.zeros(n, dtype=int)
    fold_params: list[tuple[float, float]] = []

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask
        p1, p2 = fit_ordinal_thresholds(
            y_true[fit_m].astype(int),
            oof_q1[fit_m],
            oof_q2[fit_m],
            prior_l1_penalty=prior_l1_penalty,
            min_tier1_pct=min_tier1_pct,
        )
        fold_params.append((p1, p2))
        oof_pred[te] = apply_ordinal_thresholds(oof_q1[te], oof_q2[te], p1, p2)

    mp1 = float(np.mean([x[0] for x in fold_params]))
    mp2 = float(np.mean([x[1] for x in fold_params]))
    test_pred = (
        apply_ordinal_thresholds(test_q1, test_q2, mp1, mp2)
        if (test_q1 is not None and test_q2 is not None)
        else None
    )
    meta = {
        "p1": round(mp1, 4),
        "p2": round(mp2, 4),
        "fold_p1": [round(x[0], 4) for x in fold_params],
        "fold_p2": [round(x[1], 4) for x in fold_params],
    }
    return oof_pred, test_pred, meta


# ---------------------------------------------------------------------------
# 4. Scalar score / regression threshold decoding (t1, t2) + shrinkage analysis
# ---------------------------------------------------------------------------


def fit_scalar_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    low: float | None = None,
    high: float | None = None,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[float, float]:
    """Coarse-to-fine grid search for (t1, t2) on a 1D score maximizing 3-class MCC."""
    lo = float(np.quantile(scores, 0.35)) if low is None else low
    hi = float(np.quantile(scores, 0.96)) if high is None else high
    grid = np.linspace(lo, hi, 45)
    best_score = -1e9
    best_pair = (float(np.quantile(scores, 0.67)), float(np.quantile(scores, 0.84)))

    for i, t1 in enumerate(grid):
        for t2 in grid[i:]:
            pred = np.where(scores < t1, 0, np.where(scores < t2, 1, 2))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(t1), float(t2))

    # Fine refinement around coarse winner
    bt1, bt2 = best_pair
    step = (hi - lo) / 44.0
    g1 = np.linspace(bt1 - 1.5 * step, bt1 + 1.5 * step, 15)
    g2 = np.linspace(bt2 - 1.5 * step, bt2 + 1.5 * step, 15)
    for t1 in g1:
        for t2 in g2:
            if t2 < t1:
                continue
            pred = np.where(scores < t1, 0, np.where(scores < t2, 1, 2))
            sc = _score_with_prior_reg(y_true, pred, prior_l1_penalty, min_tier1_pct)
            if sc > best_score:
                best_score = sc
                best_pair = (float(t1), float(t2))

    return best_pair


def apply_scalar_thresholds(scores: np.ndarray, t1: float, t2: float) -> np.ndarray:
    return np.where(scores < t1, 0, np.where(scores < t2, 1, 2)).astype(int)


def nested_cv_scalar_thresholds(
    y_true: np.ndarray,
    oof_scores: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_scores: np.ndarray | None = None,
    prior_l1_penalty: float = 0.0,
    min_tier1_pct: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    n = len(y_true)
    oof_pred = np.zeros(n, dtype=int)
    fold_params: list[tuple[float, float]] = []

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask
        t1, t2 = fit_scalar_thresholds(
            y_true[fit_m].astype(int),
            oof_scores[fit_m],
            prior_l1_penalty=prior_l1_penalty,
            min_tier1_pct=min_tier1_pct,
        )
        fold_params.append((t1, t2))
        oof_pred[te] = apply_scalar_thresholds(oof_scores[te], t1, t2)

    mt1 = float(np.mean([x[0] for x in fold_params]))
    mt2 = float(np.mean([x[1] for x in fold_params]))
    test_pred = apply_scalar_thresholds(test_scores, mt1, mt2) if test_scores is not None else None
    meta = {
        "t1": round(mt1, 4),
        "t2": round(mt2, 4),
        "fold_t1": [round(x[0], 3) for x in fold_params],
        "fold_t2": [round(x[1], 3) for x in fold_params],
        "prior_l1_penalty": prior_l1_penalty,
        "min_tier1_pct": min_tier1_pct,
    }
    return oof_pred, test_pred, meta


def nested_cv_quantile_matched_regression(
    y_true_inh: np.ndarray,
    oof_inh: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_inh: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Variance-restoring linear recalibration + quantile matching on hERG_Inhibition."""
    n = len(y_true_inh)
    cal_oof = np.zeros(n, dtype=np.float64)
    cal_test_folds: list[np.ndarray] = []
    slopes, intercepts = [], []

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask

        yt = y_true_inh[fit_m]
        yp = oof_inh[fit_m]
        # Match mean and std (restores shrinkage toward median/mean)
        slope = float(np.std(yt) / max(np.std(yp), 1e-6))
        intercept = float(np.mean(yt) - slope * np.mean(yp))
        slopes.append(slope)
        intercepts.append(intercept)
        cal_oof[te] = slope * oof_inh[te] + intercept
        if test_inh is not None:
            cal_test_folds.append(slope * test_inh + intercept)

    cal_test = np.mean(cal_test_folds, axis=0) if cal_test_folds else None
    meta = {
        "mean_slope": round(float(np.mean(slopes)), 4),
        "mean_intercept": round(float(np.mean(intercepts)), 4),
    }
    return cal_oof, cal_test, meta


def nested_cv_regression_to_probs(
    y_true_tier: np.ndarray,
    oof_reg_matrix: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_reg_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map continuous regression predictions to calibrated 3-class probabilities via nested-CV."""
    n = len(y_true_tier)
    oof_probs = np.zeros((n, 3), dtype=np.float64)
    test_folds: list[np.ndarray] = []

    X_oof = np.atleast_2d(oof_reg_matrix)
    if X_oof.shape[0] != n:
        X_oof = X_oof.T
    X_test = None
    if test_reg_matrix is not None:
        X_test = np.atleast_2d(test_reg_matrix)
        if X_test.shape[1] != X_oof.shape[1]:
            X_test = X_test.T

    for s in splits:
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask

        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X_oof[fit_m])
        x_te = scaler.transform(X_oof[te])
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(x_tr, y_true_tier[fit_m].astype(int))
        oof_probs[te] = clf.predict_proba(x_te)
        if X_test is not None:
            test_folds.append(clf.predict_proba(scaler.transform(X_test)))

    test_probs = np.mean(test_folds, axis=0) if test_folds else None
    return oof_probs, test_probs


# ---------------------------------------------------------------------------
# 5. Strategy D: Multi-head / Multi-family Fusion (strictly nested-CV)
# ---------------------------------------------------------------------------


def nested_cv_prob_blend(
    y_true: np.ndarray,
    oof_prob_list: list[np.ndarray],
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_prob_list: list[np.ndarray] | None = None,
    names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Fit non-negative convex weights on probability heads minimizing NLL strictly in nested CV."""
    m = len(oof_prob_list)
    n = len(y_true)
    oof_clipped = [_clip_probs(p) for p in oof_prob_list]
    test_clipped = [_clip_probs(p) for p in test_prob_list] if test_prob_list is not None else None

    oof_blend = np.zeros((n, 3), dtype=np.float64)
    fold_weights = np.zeros((len(splits), m), dtype=np.float64)

    for k, s in enumerate(splits):
        te = np.asarray(s["test"], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        fit_m = tr_mask & valid_mask

        yt = y_true[fit_m].astype(int)
        tr_stack = np.stack([p[fit_m] for p in oof_clipped], axis=0)  # (M, N_fit, 3)

        def nll(w: np.ndarray, stack: np.ndarray = tr_stack, y_arr: np.ndarray = yt) -> float:
            w = np.maximum(w, 0.0)
            w = w / np.maximum(w.sum(), 1e-12)
            p_mix = np.tensordot(w, stack, axes=(0, 0))
            return float(
                -np.mean(np.log(np.clip(p_mix[np.arange(len(y_arr)), y_arr], 1e-12, 1.0)))
            )

        res = minimize(
            nll,
            x0=np.ones(m) / m,
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        w = np.maximum(res.x, 0.0)
        w /= w.sum()
        fold_weights[k] = w

        te_stack = np.stack([p[te] for p in oof_clipped], axis=0)
        oof_blend[te] = np.tensordot(w, te_stack, axes=(0, 0))

    mean_w = fold_weights.mean(axis=0)
    mean_w /= mean_w.sum()
    test_blend = None
    if test_clipped is not None:
        test_stack = np.stack(test_clipped, axis=0)
        test_blend = np.tensordot(mean_w, test_stack, axes=(0, 0))

    labels = names if names is not None else [f"head_{i}" for i in range(m)]
    meta = {
        "weights": {lbl: round(float(val), 4) for lbl, val in zip(labels, mean_w)},
        "fold_weights": np.round(fold_weights, 4).tolist(),
    }
    return oof_blend, test_blend, meta


def nested_cv_stacking_meta(
    y_true: np.ndarray,
    oof_features: np.ndarray,
    valid_mask: np.ndarray,
    splits: list[dict[str, list[int]]],
    test_features: np.ndarray | None = None,
    c_grid: tuple[float, ...] = (0.01, 0.05, 0.2, 1.0),
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Strictly nested-CV L2-regularized multinomial LogisticRegression stacker."""
    n = len(y_true)
    best_c = c_grid[0]
    best_nll = float("inf")
    # Select C using only nested OOF NLL across the small grid
    candidates = {}
    for c_val in c_grid:
        oof_p = np.zeros((n, 3), dtype=np.float64)
        te_folds: list[np.ndarray] = []
        for s in splits:
            te = np.asarray(s["test"], dtype=int)
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[te] = False
            fit_m = tr_mask & valid_mask

            scaler = StandardScaler()
            x_tr = scaler.fit_transform(oof_features[fit_m])
            x_te = scaler.transform(oof_features[te])
            clf = LogisticRegression(C=c_val, max_iter=1000)
            clf.fit(x_tr, y_true[fit_m].astype(int))
            oof_p[te] = clf.predict_proba(x_te)
            if test_features is not None:
                te_folds.append(clf.predict_proba(scaler.transform(test_features)))
        yt = y_true[valid_mask].astype(int)
        nll = float(
            -np.mean(np.log(np.clip(oof_p[valid_mask][np.arange(len(yt)), yt], 1e-12, 1.0)))
        )
        candidates[c_val] = (oof_p, np.mean(te_folds, axis=0) if te_folds else None, nll)
        if nll < best_nll:
            best_nll = nll
            best_c = c_val

    oof_best, test_best, _ = candidates[best_c]
    meta = {
        "best_C": best_c,
        "oof_nll": round(best_nll, 5),
        "nll_by_C": {str(k): round(v[2], 5) for k, v in candidates.items()},
    }
    return oof_best, test_best, meta
