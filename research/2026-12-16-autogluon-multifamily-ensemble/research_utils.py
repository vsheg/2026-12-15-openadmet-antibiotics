"""Shared helper utilities for the AutoGluon multi-family ensemble experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef

from src.config import MODELS_DIR
from src.features import load_or_build_features


def get_fold_ids(splits: list[dict[str, list[int]]]) -> np.ndarray:
    n = sum(len(s["test"]) for s in splits)
    fold_ids = np.full(n, -1, dtype=int)
    for k, s in enumerate(splits):
        fold_ids[np.asarray(s["test"])] = k
    assert (fold_ids >= 0).all()
    return fold_ids


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def load_mol_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compact zero-leakage molecular features: RDKit2D (211) + MACCS (167) + PCA-64 ChemBERTa + PCA-64 MoLFormer (506 dims)."""
    feats = load_or_build_features()
    embs = np.load(MODELS_DIR / "pretrained_mol_embeddings/embeddings.npz")

    tr_2d = _signed_log1p(feats["train_rdkit2d"].astype(np.float32))
    te_2d = _signed_log1p(feats["test_rdkit2d"].astype(np.float32))
    tr_maccs = feats["train_maccs"].astype(np.float32)
    te_maccs = feats["test_maccs"].astype(np.float32)

    pca_cb = PCA(n_components=64, random_state=42)
    tr_cb = pca_cb.fit_transform(embs["train_chemberta"].astype(np.float32)).astype(np.float32)
    te_cb = pca_cb.transform(embs["test_chemberta"].astype(np.float32)).astype(np.float32)

    pca_mf = PCA(n_components=64, random_state=42)
    tr_mf = pca_mf.fit_transform(embs["train_molformer"].astype(np.float32)).astype(np.float32)
    te_mf = pca_mf.transform(embs["test_molformer"].astype(np.float32)).astype(np.float32)

    x_tr = np.hstack([tr_2d, tr_maccs, tr_cb, tr_mf])
    x_te = np.hstack([te_2d, te_maccs, te_cb, te_mf])
    cols = (
        [f"r2d_{i}" for i in range(tr_2d.shape[1])]
        + [f"maccs_{i}" for i in range(tr_maccs.shape[1])]
        + [f"cb_pca_{i}" for i in range(tr_cb.shape[1])]
        + [f"mf_pca_{i}" for i in range(tr_mf.shape[1])]
    )
    return pd.DataFrame(x_tr, columns=cols), pd.DataFrame(x_te, columns=cols)


def load_top_physchem(n_top: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compact high-variance RDKit2D physchem descriptors for context-aware ensembling."""
    feats = load_or_build_features()
    tr_2d = _signed_log1p(feats["train_rdkit2d"].astype(np.float32))
    te_2d = _signed_log1p(feats["test_rdkit2d"].astype(np.float32))
    # Pick top-n_top highest-IQR descriptors on train (unsupervised, stable physchem axes)
    iqr = np.percentile(tr_2d, 75, axis=0) - np.percentile(tr_2d, 25, axis=0)
    top_idx = np.argsort(-iqr)[:n_top]
    cols = [f"phys_{i}" for i in range(len(top_idx))]
    return pd.DataFrame(tr_2d[:, top_idx], columns=cols), pd.DataFrame(
        te_2d[:, top_idx], columns=cols
    )


def nested_l1_blend(
    y_true: np.ndarray,
    cand_oof: dict[str, np.ndarray],
    cand_test: dict[str, np.ndarray],
    fold_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Strictly nested 5-fold CV non-negative simplex blend minimizing L1/MAE (directly optimizes RAE)."""
    names = list(cand_oof.keys())
    p_oof = np.column_stack([cand_oof[n] for n in names])
    p_te = np.column_stack([cand_test[n] for n in names])
    out_oof = np.full(len(y_true), np.nan, dtype=np.float64)
    out_te = np.zeros(len(p_te), dtype=np.float64)
    ws = []
    valid = np.isfinite(y_true) & np.isfinite(p_oof).all(axis=1)

    for k in range(5):
        tr_m = (fold_ids != k) & valid
        te_m = fold_ids == k
        yt_tr = y_true[tr_m]
        x_tr = p_oof[tr_m]

        def loss(w: np.ndarray, _y: np.ndarray = yt_tr, _x: np.ndarray = x_tr) -> float:
            return float(np.mean(np.abs(_y - _x @ w)))

        w0 = np.ones(len(names)) / len(names)
        res = minimize(
            loss,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 300, "ftol": 1e-9},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w = w / max(w.sum(), 1e-12)
        ws.append(w)
        out_oof[te_m] = p_oof[te_m] @ w
        out_te += (p_te @ w) / 5.0

    mean_w = np.mean(ws, axis=0)
    return out_oof, out_te, dict(zip(names, mean_w.tolist()))


def reg_to_probs_nested(
    reg_oof: np.ndarray,
    reg_test: np.ndarray,
    y_cls: np.ndarray,
    fold_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map scalar hERG_Inhibition predictions to 3-class probabilities via strictly nested logistic regression."""
    mask = np.isfinite(y_cls)
    p_oof = np.zeros((len(y_cls), 3), dtype=np.float64)
    p_te = np.zeros((len(reg_test), 3), dtype=np.float64)
    x_all = np.column_stack([reg_oof, reg_oof**2])
    x_te = np.column_stack([reg_test, reg_test**2])
    for k in range(5):
        tr_m = (fold_ids != k) & mask
        te_m = fold_ids == k
        mu, sd = x_all[tr_m].mean(axis=0), x_all[tr_m].std(axis=0) + 1e-8
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit((x_all[tr_m] - mu) / sd, y_cls[tr_m].astype(int))
        p_oof[te_m] = clf.predict_proba((x_all[te_m] - mu) / sd)
        p_te += clf.predict_proba((x_te - mu) / sd) / 5.0
    return p_oof, p_te


def nested_mcc_mult(
    y_cls: np.ndarray,
    probs_oof: np.ndarray,
    fold_ids: np.ndarray,
    min_t1_frac: float = 0.0,
) -> tuple[float, np.ndarray, list[list[float]]]:
    """Strictly nested 5-fold CV class multiplier tuning maximizing 3-class MCC."""
    mask = np.isfinite(y_cls)
    pred_oof = np.zeros(len(y_cls), dtype=int)
    mults: list[list[float]] = []

    grid_m1 = np.linspace(0.4, 2.2, 37)
    grid_m2 = np.linspace(0.5, 2.0, 31)

    for k in range(5):
        tr_m = (fold_ids != k) & mask
        te_m = fold_ids == k
        yt = y_cls[tr_m].astype(int)
        p_tr = probs_oof[tr_m]

        best_mcc = -1.0
        best_pair = (1.0, 1.0)
        for m1 in grid_m1:
            for m2 in grid_m2:
                pred = np.argmax(p_tr * np.array([1.0, m1, m2])[None, :], axis=1)
                if min_t1_frac > 0 and (pred == 1).mean() < min_t1_frac:
                    continue
                score = matthews_corrcoef(yt, pred)
                if score > best_mcc:
                    best_mcc = score
                    best_pair = (float(m1), float(m2))
        m_vec = [1.0, best_pair[0], best_pair[1]]
        mults.append(m_vec)
        pred_oof[te_m] = np.argmax(probs_oof[te_m] * np.array(m_vec)[None, :], axis=1)

    overall_mcc = float(matthews_corrcoef(y_cls[mask].astype(int), pred_oof[mask]))
    return overall_mcc, pred_oof, mults


def nested_mcc_thresh(
    y_cls: np.ndarray,
    reg_oof: np.ndarray,
    fold_ids: np.ndarray,
) -> tuple[float, np.ndarray, list[tuple[float, float]]]:
    """Strictly nested 5-fold CV scalar threshold tuning (t1, t2) maximizing 3-class MCC."""
    mask = np.isfinite(y_cls)
    pred_oof = np.zeros(len(y_cls), dtype=int)
    ths: list[tuple[float, float]] = []
    grid_t1 = np.linspace(22.0, 48.0, 27)
    grid_t2 = np.linspace(40.0, 68.0, 29)

    for k in range(5):
        tr_m = (fold_ids != k) & mask
        te_m = fold_ids == k
        yt = y_cls[tr_m].astype(int)
        x_tr = reg_oof[tr_m]

        best_mcc = -1.0
        best_th = (30.0, 70.0)
        for t1 in grid_t1:
            for t2 in grid_t2:
                if t2 <= t1 + 1.0:
                    continue
                pred = np.where(x_tr < t1, 0, np.where(x_tr < t2, 1, 2))
                score = matthews_corrcoef(yt, pred)
                if score > best_mcc:
                    best_mcc = score
                    best_th = (float(t1), float(t2))
        ths.append(best_th)
        pred_oof[te_m] = np.where(
            reg_oof[te_m] < best_th[0], 0, np.where(reg_oof[te_m] < best_th[1], 1, 2)
        )

    overall_mcc = float(matthews_corrcoef(y_cls[mask].astype(int), pred_oof[mask]))
    return overall_mcc, pred_oof, ths
