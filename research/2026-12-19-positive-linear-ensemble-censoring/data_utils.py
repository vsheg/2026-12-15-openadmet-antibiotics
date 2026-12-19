"""Shared data, censoring bounds, feature cache, and truncated-distribution calibration utilities."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf, erfinv
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SMILES_COL,
)
from src.splits import load_splits

# Configure offline TFM workspace caches consistently across all scripts
EXT_ROOT = (MODELS_DIR / "external").resolve()
os.environ.setdefault("HF_HOME", str(EXT_ROOT / "hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(EXT_ROOT / "hf_cache" / "hub"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(EXT_ROOT / "tabpfn_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(EXT_ROOT / "xdg_cache"))
os.environ.setdefault("TABICL_CACHE_DIR", str(EXT_ROOT / "xdg_cache" / "tabicl"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HOME", "/tmp")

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

CENSORED_TARGETS = [
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
    "RPTEC_Cytotoxicity",
]
ALL_REG_TARGETS = [
    "hERG_Inhibition",
    "RPTEC_Cytotoxicity",
    "PPB_fu",
    "HLM_CLint",
    "MDCK-MDR1_Papp",
]

# Exact assay LOD/LOQ bounds in modeling scale (log10 for LOG10_TARGETS, linear for RPTEC)
ASSAY_BOUNDS: dict[str, tuple[float, float]] = {
    "HLM_CLint": (float(np.log10(23.1)), float(np.log10(1108.8))),
    "MDCK-MDR1_Papp": (float(np.log10(0.001)), float(np.log10(80.0))),
    "PPB_fu": (float(np.log10(0.001)), float(np.log10(0.999))),
    "RPTEC_Cytotoxicity": (0.0, 99.0),
    "hERG_Inhibition": (-300.0, 300.0),
}

FEAT_CACHE_PATH = PROCESSED_DATA_DIR / "gnina" / "full_1253_features.npz"


def load_aligned_datasets() -> dict:
    """Load train, raw (with < / > modifiers), test, frozen 5-fold splits, and modeling-scale targets."""
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    raw = (
        pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv")
        .set_index(ID_COL)
        .loc[tr[ID_COL]]
        .reset_index()
    )
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    splits = load_splits()
    fold_id = np.full(len(tr), -1, dtype=int)
    for k, s in enumerate(splits):
        fold_id[s["test"]] = k
    assert (fold_id >= 0).all()

    # Modeling-scale evaluation targets (uncensored '=' only, matching official evaluator)
    y_eval = tr.copy()
    for c in LOG10_TARGETS:
        y_eval[c] = np.log10(y_eval[c])

    # Raw censoring arrays per endpoint in modeling scale
    censor_data: dict[str, dict[str, np.ndarray]] = {}
    for c in ALL_REG_TARGETS:
        vals = raw[c].to_numpy(dtype=np.float64)
        mc = f"{c}_modifier"
        mods = raw[mc].fillna("").to_numpy() if mc in raw.columns else np.full(len(tr), "=", dtype=object)
        eq_m = (mods == "=") & np.isfinite(vals)
        lt_m = (mods == "<") & np.isfinite(vals)
        gt_m = (mods == ">") & np.isfinite(vals)

        lo_b, hi_b = ASSAY_BOUNDS[c]
        y_mod = np.full(len(tr), np.nan, dtype=np.float32)
        if c in LOG10_TARGETS:
            y_mod[eq_m] = np.log10(np.clip(vals[eq_m], 1e-6, None)).astype(np.float32)
            # Left-censored MDCK raw value is 0.0 -> map to exact assay floor lo_b
            y_mod[lt_m] = np.where(vals[lt_m] > 0, np.log10(np.clip(vals[lt_m], 1e-6, None)), lo_b).astype(
                np.float32
            )
            y_mod[gt_m] = np.log10(np.clip(vals[gt_m], 1e-6, None)).astype(np.float32)
        else:
            y_mod[eq_m] = vals[eq_m].astype(np.float32)
            y_mod[lt_m] = vals[lt_m].astype(np.float32)
            y_mod[gt_m] = vals[gt_m].astype(np.float32)

        censor_data[c] = {
            "y": y_mod,
            "eq": eq_m,
            "lt": lt_m,
            "gt": gt_m,
            "any": eq_m | lt_m | gt_m,
            "bounds": np.array([lo_b, hi_b], dtype=np.float64),
        }

    return {
        "train": tr,
        "raw": raw,
        "test": te,
        "splits": splits,
        "fold_id": fold_id,
        "y_eval": y_eval,
        "censor": censor_data,
        "herg_tier": tr["hERG_Tier"].to_numpy(dtype=np.float64),
    }


def load_or_build_feature_matrices(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build or load cached 15-featurizer numeric matrix (6509 x D, 2789 x D) + feature names."""
    if FEAT_CACHE_PATH.exists():
        z = np.load(FEAT_CACHE_PATH, allow_pickle=True)
        return z["X_train"], z["X_test"], [str(c) for c in z["feature_names"].tolist()]

    from docking_featurizers import make_full_feature_generator

    t0 = time.monotonic()
    fg = make_full_feature_generator()
    x_tr_df = fg.fit_transform(tr[[SMILES_COL]])
    x_te_df = fg.transform(te[[SMILES_COL]])
    num_cols = [c for c in x_tr_df.columns if c != SMILES_COL]
    x_tr = np.nan_to_num(x_tr_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x_te = np.nan_to_num(x_te_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    FEAT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEAT_CACHE_PATH, X_train=x_tr, X_test=x_te, feature_names=np.array(num_cols))
    print(f"Cached full numeric feature matrix {x_tr.shape} / {x_te.shape} -> {FEAT_CACHE_PATH} ({time.monotonic() - t0:.1f}s)")
    return x_tr, x_te, num_cols


def load_unimol2_docked_matrices(
    tr: pd.DataFrame, te: pd.DataFrame, x_tr: np.ndarray, x_te: np.ndarray, feat_names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Build full 6,570d UniMol2 (vac+docked) + non-PCA tabular matrix for UniMol2DockedResMLP."""
    from docking_featurizers import get_docking_cache
    from unimol2_featurizer import get_unimol2_cache

    u_cache = get_unimol2_cache()
    d_cache = get_docking_cache()
    keep_idx = [
        i
        for i, c in enumerate(feat_names)
        if c.startswith(("r2d_", "sand_sim_", "dclip_sim_", "gnina_", "dclip_docked_", "u2_dock_"))
        and "_pca_" not in c
    ]

    def _build(smis: list[str], x_num: np.ndarray) -> np.ndarray:
        u_vac = u_cache.embeddings(smis, mode="both")
        u_dock = np.hstack([d_cache.unimol2_mean(smis), d_cache.unimol2_cls(smis)])
        extra = x_num[:, keep_idx]
        return np.hstack([u_vac, u_dock, extra]).astype(np.float32)

    return _build(tr[SMILES_COL].astype(str).tolist(), x_tr), _build(te[SMILES_COL].astype(str).tolist(), x_te)


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Relative Absolute Error (MAE / MAD) matching official challenge metric."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    mad = float(np.mean(np.abs(yt - np.mean(yt))))
    return float(np.mean(np.abs(yt - yp)) / max(mad, 1e-12))


# ── Exact Analytical Truncated-Distribution Conditional Medians ──────────────


def _laplace_cdf(z: np.ndarray) -> np.ndarray:
    return np.where(z < 0.0, 0.5 * np.exp(np.clip(z, -60.0, 0.0)), 1.0 - 0.5 * np.exp(np.clip(-z, -60.0, 0.0)))


def _laplace_ppf(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.where(p < 0.5, np.log(2.0 * p), -np.log(2.0 * (1.0 - p)))


def truncated_laplace_median(mu: np.ndarray, scale: float, lo: float, hi: float) -> np.ndarray:
    """Closed-form Bayes-optimal L1 prediction Median(Y | mu, scale, lo < Y < hi) for Laplace(mu, scale)."""
    b = max(float(scale), 1e-4)
    fl = _laplace_cdf((lo - mu) / b)
    fh = _laplace_cdf((hi - mu) / b)
    # Numerically stable handling when mu is far beyond bounds
    mid_p = 0.5 * (fl + fh)
    res = mu + b * _laplace_ppf(mid_p)
    # Exact asymptotic limit: as mu -> -inf, Median(Y | Y > lo) = lo + b * ln(2)
    far_lo = (lo - mu) / b > 20.0
    far_hi = (mu - hi) / b > 20.0
    res = np.where(far_lo, min(lo + b * np.log(2.0), 0.5 * (lo + hi)), res)
    res = np.where(far_hi, max(hi - b * np.log(2.0), 0.5 * (lo + hi)), res)
    return np.clip(res, lo, hi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.sqrt(2.0) * erfinv(2.0 * p - 1.0)


def truncated_normal_median(mu: np.ndarray, sigma: float, lo: float, hi: float) -> np.ndarray:
    """Closed-form Bayes-optimal L1 prediction Median(Y | mu, sigma, lo < Y < hi) for Normal(mu, sigma^2)."""
    s = max(float(sigma), 1e-4)
    fl = _norm_cdf((lo - mu) / s)
    fh = _norm_cdf((hi - mu) / s)
    mid_p = 0.5 * (fl + fh)
    res = mu + s * _norm_ppf(mid_p)
    # Safe asymptotic fallback when both CDFs saturate near 0 or 1
    bad = ~np.isfinite(res) | ((fh - fl) < 1e-9)
    fallback = np.where(mu < lo, lo + 0.15 * s, np.where(mu > hi, hi - 0.15 * s, mu))
    res = np.where(bad, fallback, res)
    return np.clip(res, lo, hi)


def nested_l1_spline_calibrate(
    oof_raw: np.ndarray,
    test_raw: np.ndarray,
    y_true_eq: np.ndarray,
    eq_mask: np.ndarray,
    fold_id: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Nested 5-fold scaffold-CV monotone-smooth L1 spline calibration to uncensored conditional median."""
    oof_cal = np.full_like(oof_raw, np.nan, dtype=np.float64)
    test_preds = []
    for k in range(5):
        tr_m = (fold_id != k) & eq_mask & np.isfinite(oof_raw)
        va_m = fold_id == k
        pipe = make_pipeline(
            SplineTransformer(n_knots=5, degree=2, extrapolation="linear"),
            QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs"),
        )
        pipe.fit(oof_raw[tr_m, None], y_true_eq[tr_m])
        oof_cal[va_m] = np.clip(pipe.predict(oof_raw[va_m, None]), lo, hi)
        test_preds.append(np.clip(pipe.predict(test_raw[:, None]), lo, hi))
    return oof_cal, np.mean(test_preds, axis=0)


if __name__ == "__main__":
    d = load_aligned_datasets()
    x_tr, x_te, cols = load_or_build_feature_matrices(d["train"], d["test"])
    print(f"Verified feature cache: X_train={x_tr.shape}, X_test={x_te.shape}, n_cols={len(cols)}")
