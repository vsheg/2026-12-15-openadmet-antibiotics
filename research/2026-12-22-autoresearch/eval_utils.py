"""Canonical official OpenADMET x Phare Bio evaluation & target utilities (zero leakage).

Exact match to https://huggingface.co/spaces/openadmet/phare-challenge and src/metrics.py:
- HLM_CLint, MDCK-MDR1_Papp, PPB_fu evaluated on log10(x) scale.
- RPTEC_Cytotoxicity (and aux hERG_Inhibition) evaluated on linear scale.
- RAE_m = sum(|y - y_hat|) / sum(|y - mean(y)|)   [mean denominator, NOT median]
- MA-RAE = unweighted mean of RAE_m over the 4 Track-1 endpoints.
- hERG_Tier = 3-class Matthews Correlation Coefficient (MCC) on {0, 1, 2}.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from src.config import ID_COL, LOG10_TARGETS, RAW_DATA_DIR
from src.metrics import regression_metrics
from src.splits import load_butina_splits

EXP_DIR = Path(__file__).resolve().parent
PREDS_DIR = EXP_DIR / "preds"
CACHE_DIR = EXP_DIR / "cache"

ALL_REG_TARGETS = [
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
    "RPTEC_Cytotoxicity",
    "hERG_Inhibition",
]
TRACK1_TARGETS = ALL_REG_TARGETS[:4]
ASSAY_BOUNDS = {
    "HLM_CLint": (float(np.log10(23.1)), float(np.log10(1108.8))),
    "MDCK-MDR1_Papp": (float(np.log10(0.001)), float(np.log10(80.0))),
    "PPB_fu": (float(np.log10(0.001)), float(np.log10(0.999))),
    "RPTEC_Cytotoxicity": (0.0, 99.0),
    "hERG_Inhibition": (-300.0, 300.0),
}


def load_canonical_data() -> dict:
    """Load aligned train/test metadata, uncensored eval targets, censoring intervals, and 7-fold Butina splits."""
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    raw = (
        pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv")
        .set_index(ID_COL)
        .loc[tr[ID_COL]]
        .reset_index()
    )
    splits = load_butina_splits()

    train_ids = tr[ID_COL].astype(str).tolist()
    test_ids = te[ID_COL].astype(str).tolist()
    all_ids = train_ids + test_ids
    n_tr = len(train_ids)
    n_t = len(ALL_REG_TARGETS)

    y_eval = np.full((n_tr, n_t), np.nan, dtype=np.float32)
    lo = np.full((n_tr, n_t), -np.inf, dtype=np.float32)
    hi = np.full((n_tr, n_t), np.inf, dtype=np.float32)
    w = np.zeros((n_tr, n_t), dtype=np.float32)
    eq_mask = np.zeros((n_tr, n_t), dtype=bool)
    lt_mask = np.zeros((n_tr, n_t), dtype=bool)
    gt_mask = np.zeros((n_tr, n_t), dtype=bool)

    for j, col in enumerate(ALL_REG_TARGETS):
        ev = tr[col].to_numpy(dtype=np.float64)
        if col in LOG10_TARGETS:
            ok = np.isfinite(ev) & (ev > 0)
            y_eval[ok, j] = np.log10(ev[ok]).astype(np.float32)
        else:
            ok = np.isfinite(ev)
            y_eval[ok, j] = ev[ok].astype(np.float32)

        vals = raw[col].to_numpy(dtype=np.float64)
        mc = f"{col}_modifier"
        mods = raw[mc].fillna("").to_numpy() if mc in raw.columns else np.full(n_tr, "=", dtype=object)
        eq_m = (mods == "=") & np.isfinite(vals)
        lt_m = (mods == "<") & np.isfinite(vals)
        gt_m = (mods == ">") & np.isfinite(vals)
        lo_b, _ = ASSAY_BOUNDS[col]

        if col in LOG10_TARGETS:
            y_eq = np.log10(np.clip(vals[eq_m], 1e-6, None))
            # Fix MDCK raw `< 0` artificial `-3.0` bound -> physically calibrated `-0.50` (verified via ASAP MDR1-MDCKII)
            lt_fallback = -0.50 if col == "MDCK-MDR1_Papp" else lo_b
            b_lt = np.where(vals[lt_m] > 0, np.log10(np.clip(vals[lt_m], 1e-6, None)), lt_fallback)
            b_gt = np.log10(np.clip(vals[gt_m], 1e-6, None))
        else:
            y_eq, b_lt, b_gt = vals[eq_m], vals[lt_m], vals[gt_m]

        lo[eq_m, j], hi[eq_m, j], w[eq_m, j] = y_eq, y_eq, 1.0
        hi[lt_m, j], w[lt_m, j] = b_lt, 0.25
        lo[gt_m, j], w[gt_m, j] = b_gt, 0.25
        eq_mask[:, j], lt_mask[:, j], gt_mask[:, j] = eq_m, lt_m, gt_m

    novel_idx = np.array(splits["novel_idx"], dtype=np.int64)
    fold_of_row = np.full(n_tr, -1, dtype=np.int64)
    for k in range(splits["meta"]["n_folds"]):
        fold_of_row[splits["folds"][str(k)]["val_idx"]] = k

    return {
        "train_df": tr,
        "test_df": te,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "all_ids": all_ids,
        "id_to_all": {lid: i for i, lid in enumerate(all_ids)},
        "id_to_tr": {lid: i for i, lid in enumerate(train_ids)},
        "y_eval": y_eval,
        "L": lo,
        "U": hi,
        "W": w,
        "eq_mask": eq_mask,
        "lt_mask": lt_mask,
        "gt_mask": gt_mask,
        "herg_tier": tr["hERG_Tier"].to_numpy(dtype=np.float64),
        "splits": splits,
        "novel_idx": novel_idx,
        "fold_of_row": fold_of_row,
    }


def official_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official OpenADMET RAE: sum(|y - y_hat|) / sum(|y - mean(y)|)."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m].astype(np.float64), y_pred[m].astype(np.float64)
    denom = float(np.abs(yt - yt.mean()).sum())
    return float(np.abs(yt - yp).sum() / max(denom, 1e-12))


def tier_from_cutpoints(pred: np.ndarray, t1: float = 30.0, t2: float = 70.0) -> np.ndarray:
    return np.digitize(pred, [t1, t2]).astype(np.int64)


def prior_matched_cutpoints(tr_pred: np.ndarray, tr_tier: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(tr_tier) & np.isfinite(tr_pred)
    p0 = float(np.mean(tr_tier[m] == 0))
    p01 = float(np.mean(tr_tier[m] <= 1))
    t1, t2 = np.quantile(tr_pred[m], [p0, p01])
    return float(t1), float(t2)


def evaluate_novel_oof(
    oof_novel: np.ndarray,
    data: dict,
    herg_tier_pred: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Evaluate (824, 5) OOF predictions on the canonical 7-fold pure-novel Butina split.

    Strictly checks finite predictions on all 824 novel rows and uses official src/metrics.py RAE.
    """
    nov_idx = data["novel_idx"]
    assert oof_novel.shape == (len(nov_idx), len(ALL_REG_TARGETS)), (
        f"Expected ({len(nov_idx)}, 5), got {oof_novel.shape}"
    )
    assert np.isfinite(oof_novel).all(), "Non-finite values in oof_novel!"

    y_nov = data["y_eval"][nov_idx]
    raes = {}
    for j, col in enumerate(ALL_REG_TARGETS):
        m = np.isfinite(y_nov[:, j])
        raes[col] = regression_metrics(y_nov[m, j], oof_novel[m, j], col)["rae"]
    ma_rae = float(np.mean([raes[c] for c in TRACK1_TARGETS]))

    # 7-fold breakdown
    fold_ids = data["fold_of_row"][nov_idx]
    fold_maraes = []
    for k in range(data["splits"]["meta"]["n_folds"]):
        fm = fold_ids == k
        fold_maraes.append(float(np.mean([official_rae(y_nov[fm, j], oof_novel[fm, j]) for j in range(4)])))

    # hERG MCC
    ht_nov = data["herg_tier"][nov_idx]
    mh = np.isfinite(ht_nov)
    yt_h = ht_nov[mh].astype(np.int64)
    pred_3070 = tier_from_cutpoints(oof_novel[mh, 4], 30.0, 70.0)
    mcc_3070 = float(matthews_corrcoef(yt_h, pred_3070))
    if herg_tier_pred is not None:
        assert len(herg_tier_pred) == len(nov_idx)
        pred_tier_full = np.asarray(herg_tier_pred, dtype=np.int64)
        assert set(np.unique(pred_tier_full[mh])).issubset({0, 1, 2}), (
            f"Invalid hERG_Tier predictions: {np.unique(pred_tier_full[mh])}"
        )
        mcc_tier = float(matthews_corrcoef(yt_h, pred_tier_full[mh]))
    else:
        pred_tier_full = tier_from_cutpoints(oof_novel[:, 4], 30.0, 70.0)
        mcc_tier = mcc_3070

    # Paired bootstrap SE (matching HF leaderboard +/- SE)
    rng = np.random.default_rng(seed)
    boot_mr, boot_mcc = [], []
    n_nov = len(nov_idx)
    for _ in range(n_boot):
        bi = rng.integers(0, n_nov, size=n_nov)
        b_raes = [official_rae(y_nov[bi, j], oof_novel[bi, j]) for j in range(4)]
        boot_mr.append(float(np.mean(b_raes)))
        bh = np.isfinite(ht_nov[bi])
        boot_mcc.append(
            float(matthews_corrcoef(ht_nov[bi][bh].astype(np.int64), pred_tier_full[bi][bh]))
        )

    return {
        "MA_RAE": ma_rae,
        "MA_RAE_boot_se": float(np.std(boot_mr)),
        "fold_mean": float(np.mean(fold_maraes)),
        "fold_sd": float(np.std(fold_maraes, ddof=1)),
        **raes,
        "hERG_MCC_3070": mcc_3070,
        "hERG_MCC": mcc_tier,
        "hERG_MCC_boot_se": float(np.std(boot_mcc)),
    }


def save_model_preds(
    name: str,
    oof_novel: np.ndarray,
    test_pred: np.ndarray,
    oof_tier_pm: np.ndarray | None = None,
    herg_probs_novel: np.ndarray | None = None,
    herg_probs_test: np.ndarray | None = None,
) -> Path:
    """Save standardized model predictions under research/2026-12-22-autoresearch/preds/."""
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "oof_novel": oof_novel.astype(np.float32),
        "test_pred": test_pred.astype(np.float32),
    }
    if oof_tier_pm is not None:
        payload["oof_tier_pm"] = oof_tier_pm.astype(np.int64)
    if herg_probs_novel is not None:
        payload["herg_probs_novel"] = herg_probs_novel.astype(np.float32)
    if herg_probs_test is not None:
        payload["herg_probs_test"] = herg_probs_test.astype(np.float32)
    out = PREDS_DIR / f"{name}.npz"
    np.savez_compressed(out, **payload)
    return out


def format_metrics_line(name: str, m: dict, sec: float | None = None) -> str:
    t_str = f" ({sec:.1f}s)" if sec is not None else ""
    return (
        f"  {name:34s} | MA-RAE={m['MA_RAE']:.4f} ± {m['MA_RAE_boot_se']:.4f} "
        f"(fold ±{m['fold_sd']:.4f}) | HLM={m['HLM_CLint']:.4f} MDCK={m['MDCK-MDR1_Papp']:.4f} "
        f"PPB={m['PPB_fu']:.4f} RPTEC={m['RPTEC_Cytotoxicity']:.4f} hERG={m['hERG_Inhibition']:.4f} | "
        f"MCC={m['hERG_MCC']:.4f} ± {m['hERG_MCC_boot_se']:.4f}{t_str}"
    )
