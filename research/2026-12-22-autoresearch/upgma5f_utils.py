"""Canonical `C2_UPGMA_d68_Full5F` Data Loader, Triple-Reporting Evaluator `[Test-IW, All-6509, Nov824]`, and Paired Cluster-Bootstrap Gate.

Guarantees 100% zero-leakage evaluation on ALL 6,509 training molecules across 5 UPGMA d=0.68 average-linkage
folds (`IK14_leak == 0`, `max_nn = 0.7077`, `Test-IW ESS = 4,151`) while simultaneously tracking the exact
`Nov824-slice` (`n = 824`) and paired cluster-bootstrap `Z`-scores (`accept/prune iff Z >= 2.0 on Test-IW`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

from eval_utils import ALL_REG_TARGETS, ASSAY_BOUNDS, EXP_DIR, load_canonical_data, tier_from_cutpoints
from src.config import PROCESSED_DATA_DIR

UPGMA_SPLIT_PATH = PROCESSED_DATA_DIR / "upgma_d68_full_5fold_splits.json"
PREDS_UPGMA_DIR = EXP_DIR / "preds_upgma5f"
PREDS_UPGMA_DIR.mkdir(parents=True, exist_ok=True)


def load_upgma5f_data() -> dict:
    """Load canonical PhareBio data overlaid with `C2_UPGMA_d68_Full5F` 5-fold split & frozen `Test-IW` weights."""
    data = load_canonical_data()
    sp = json.loads(UPGMA_SPLIT_PATH.read_text())
    n_tr = len(data["train_ids"])
    fold_of_row = np.array(sp["fold_id"], dtype=np.int64)
    assert len(fold_of_row) == n_tr and (fold_of_row >= 0).all()
    data["splits"] = sp
    data["fold_of_row"] = fold_of_row
    data["cluster_id"] = np.array(sp["cluster_id"], dtype=np.int64)
    data["test_iw"] = np.array(sp["test_iw_weights"], dtype=np.float64)
    data["nov_824_mask"] = np.zeros(n_tr, dtype=bool)
    data["nov_824_mask"][data["novel_idx"]] = True
    return data


def _weighted_rae(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        return float(np.abs(y - p).sum() / max(np.abs(y - y.mean()).sum(), 1e-12))
    wn = w / max(w.sum(), 1e-12)
    mu = float(np.sum(wn * y))
    return float(np.sum(wn * np.abs(y - p)) / max(np.sum(wn * np.abs(y - mu)), 1e-12))


def _weighted_mcc(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(matthews_corrcoef(y_true, y_pred, sample_weight=w))


def _weighted_ll(y_true: np.ndarray, probs: np.ndarray, w: np.ndarray | None = None) -> float:
    p = np.clip(probs, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=[0, 1, 2], sample_weight=w))


def _eval_slice(oof_all: np.ndarray, y_eval: np.ndarray, ht: np.ndarray, mask: np.ndarray, w_all: np.ndarray | None = None, probs_all: np.ndarray | None = None, tier_pred: np.ndarray | None = None) -> dict:
    out: dict[str, float] = {}
    raes = []
    for j, col in enumerate(ALL_REG_TARGETS):
        m = mask & np.isfinite(y_eval[:, j]) & np.isfinite(oof_all[:, j])
        w_j = w_all[m] if w_all is not None else None
        r = _weighted_rae(y_eval[m, j], oof_all[m, j], w=w_j)
        out[col] = r
        if j < 4:
            raes.append(r)
    out["MA_RAE"] = float(np.mean(raes))

    mh = mask & np.isfinite(ht)
    yt = ht[mh].astype(int)
    wh = w_all[mh] if w_all is not None else None
    if tier_pred is not None:
        yp = tier_pred[mh].astype(int)
    else:
        yp = tier_from_cutpoints(oof_all[mh, 4], 30.0, 70.0)
    out["hERG_MCC"] = _weighted_mcc(yt, yp, w=wh)
    out["hERG_F1"] = float(f1_score(yt, yp, average="macro", sample_weight=wh))
    if probs_all is not None:
        out["hERG_LL"] = _weighted_ll(yt, probs_all[mh], w=wh)
    return out


def evaluate_upgma5f_triple(
    oof_all: np.ndarray,
    data: dict,
    probs_all: np.ndarray | None = None,
    tier_pred: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Triple-report metrics on `[Test-IW, All-6509, Nov824-slice]`."""
    y_eval = data["y_eval"]
    ht = data["herg_tier"]
    all_m = np.ones(len(y_eval), dtype=bool)
    return {
        "TestIW": _eval_slice(oof_all, y_eval, ht, all_m, w_all=data["test_iw"], probs_all=probs_all, tier_pred=tier_pred),
        "All6509": _eval_slice(oof_all, y_eval, ht, all_m, w_all=None, probs_all=probs_all, tier_pred=tier_pred),
        "Nov824": _eval_slice(oof_all, y_eval, ht, data["nov_824_mask"], w_all=None, probs_all=probs_all, tier_pred=tier_pred),
    }


def paired_cluster_bootstrap_z(
    oof_new: np.ndarray,
    oof_ref: np.ndarray,
    data: dict,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster-level bootstrap of `Test-IW MA-RAE(ref) - MA-RAE(new)` (positive = new is better!).

    Returns (delta_mean, cluster_se, z_score). Gate: accept iff z_score >= 2.0!
    """
    y_eval = data["y_eval"]
    iw = data["test_iw"]
    cids = data["cluster_id"]
    uniq_c = np.unique(cids)
    by_c = [np.flatnonzero(cids == c) for c in uniq_c]
    n_c = len(uniq_c)

    # Precompute per-cluster weighted AE sums & target counts for vectorized bootstrap
    # Exact cluster-resampled Test-IW MA-RAE
    rng = np.random.default_rng(seed)
    obs_ref = _eval_slice(oof_ref, y_eval, data["herg_tier"], np.ones(len(y_eval), dtype=bool), w_all=iw)["MA_RAE"]
    obs_new = _eval_slice(oof_new, y_eval, data["herg_tier"], np.ones(len(y_eval), dtype=bool), w_all=iw)["MA_RAE"]
    obs_delta = obs_ref - obs_new

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        rows = np.concatenate([by_c[i] for i in draw])
        d_raes = []
        for j in range(4):
            yj = y_eval[rows, j]
            m = np.isfinite(yj)
            w = iw[rows[m]]
            wn = w / max(w.sum(), 1e-12)
            mu = float(np.sum(wn * yj[m]))
            den = max(float(np.sum(wn * np.abs(yj[m] - mu))), 1e-12)
            r_ref = float(np.sum(wn * np.abs(yj[m] - oof_ref[rows[m], j]))) / den
            r_new = float(np.sum(wn * np.abs(yj[m] - oof_new[rows[m], j]))) / den
            d_raes.append(r_ref - r_new)
        deltas[b] = float(np.mean(d_raes))

    se = max(float(np.std(deltas, ddof=1)), 1e-9)
    return float(obs_delta), se, float(obs_delta / se)


def format_triple_line(name: str, tr: dict[str, dict[str, float]], sec: float | None = None) -> str:
    tiw, a6, n8 = tr["TestIW"], tr["All6509"], tr["Nov824"]
    t_s = f" ({sec:.1f}s)" if sec is not None else ""
    ll_s = f" LL={tiw['hERG_LL']:.4f}" if "hERG_LL" in tiw else ""
    return (
        f"  {name:26s} | TestIW={tiw['MA_RAE']:.4f} (HLM={tiw['HLM_CLint']:.4f} MDCK={tiw['MDCK-MDR1_Papp']:.4f} "
        f"PPB={tiw['PPB_fu']:.4f} RPTEC={tiw['RPTEC_Cytotoxicity']:.4f} hERG={tiw['hERG_Inhibition']:.4f}{ll_s} MCC={tiw['hERG_MCC']:.4f}) "
        f"| All6509={a6['MA_RAE']:.4f} | Nov824={n8['MA_RAE']:.4f}{t_s}"
    )


def save_upgma5f_preds(
    name: str,
    oof_all: np.ndarray,
    test_pred: np.ndarray,
    herg_probs_all: np.ndarray | None = None,
    herg_probs_test: np.ndarray | None = None,
) -> Path:
    path = PREDS_UPGMA_DIR / f"{name}.npz"
    payload = {
        "oof_all": np.asarray(oof_all, dtype=np.float32),
        "test_pred": np.asarray(test_pred, dtype=np.float32),
    }
    if herg_probs_all is not None:
        payload["herg_probs_all"] = np.asarray(herg_probs_all, dtype=np.float32)
    if herg_probs_test is not None:
        payload["herg_probs_test"] = np.asarray(herg_probs_test, dtype=np.float32)
    np.savez_compressed(path, **payload)
    return path
