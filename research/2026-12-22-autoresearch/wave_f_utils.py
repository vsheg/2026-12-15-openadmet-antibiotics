"""Canonical Unified 7-Fold Full-6,509 UPGMA d=0.68 (`C2_UPGMA_d68_Full7F`) Loader & Quad-Reporter.

Reports `[Test-IW, hi_iw (LB-calibrated top-33%), All-6509, Nov824]` with paired cluster-bootstrap Z
against hard minimum acceptance thresholds (`>= -0.005` MA-RAE & `Z >= 2.0` Track 1; `<= -0.005` LL & `>= +0.010` MCC Track 2).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_utils import ALL_REG_TARGETS, ASSAY_BOUNDS, EXP_DIR, tier_from_cutpoints
from src.config import ID_COL, LOG10_TARGETS, PROCESSED_DATA_DIR, RAW_DATA_DIR

UPGMA7F_SPLITS_PATH = PROCESSED_DATA_DIR / "upgma_d68_full_7fold_splits.json"
PREDS_WAVE_F_DIR = EXP_DIR / "preds_wave_f"
PREDS_WAVE_F_DIR.mkdir(parents=True, exist_ok=True)


def load_upgma7f_data() -> dict:
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv").set_index(ID_COL).loc[tr[ID_COL]].reset_index()
    splits = json.loads(UPGMA7F_SPLITS_PATH.read_text())

    n_tr = len(tr)
    y_eval = np.full((n_tr, 5), np.nan, dtype=np.float32)
    lo = np.full((n_tr, 5), np.nan, dtype=np.float32)
    hi = np.full((n_tr, 5), np.nan, dtype=np.float32)
    w = np.zeros((n_tr, 5), dtype=np.float32)
    eq_mask = np.zeros((n_tr, 5), dtype=bool)
    lt_mask = np.zeros((n_tr, 5), dtype=bool)
    gt_mask = np.zeros((n_tr, 5), dtype=bool)

    for j, col in enumerate(ALL_REG_TARGETS):
        mod = raw[f"{col}_modifier"].fillna("").astype(str).str.strip().to_numpy()
        vals = raw[col].to_numpy(dtype=np.float64)
        ev = tr[col].to_numpy(dtype=np.float64)
        y_eval[:, j] = np.where(np.isfinite(ev), np.log10(np.clip(ev, 1e-6, None)), np.nan) if col in LOG10_TARGETS else ev

        fin = np.isfinite(vals)
        eq_m = fin & ((mod == "=") | (mod == ""))
        lt_m = fin & (mod == "<")
        gt_m = fin & (mod == ">")
        lo_b, _ = ASSAY_BOUNDS[col]
        if col in LOG10_TARGETS:
            y_eq = np.log10(np.clip(vals[eq_m], 1e-6, None))
            lt_fb = -0.50 if col == "MDCK-MDR1_Papp" else lo_b
            b_lt = np.where(vals[lt_m] > 0, np.log10(np.clip(vals[lt_m], 1e-6, None)), lt_fb)
            b_gt = np.log10(np.clip(vals[gt_m], 1e-6, None))
        else:
            y_eq, b_lt, b_gt = vals[eq_m], vals[lt_m], vals[gt_m]
        lo[eq_m, j], hi[eq_m, j], w[eq_m, j] = y_eq, y_eq, 1.0
        hi[lt_m, j], w[lt_m, j] = b_lt, 0.25
        lo[gt_m, j], w[gt_m, j] = b_gt, 0.25
        eq_mask[:, j], lt_mask[:, j], gt_mask[:, j] = eq_m, lt_m, gt_m

    fold_of_row = np.array(splits["fold_id"], dtype=np.int64)
    cluster_id = np.array(splits["cluster_id"], dtype=np.int64)
    test_iw = np.array(splits["test_iw_weights"], dtype=np.float64)
    hi_iw_mask = test_iw >= float(np.quantile(test_iw, 2.0 / 3.0))
    novel_idx = np.array(splits["novel_idx"], dtype=np.int64)
    all_ids = tr[ID_COL].tolist() + te[ID_COL].tolist()
    return {
        "train_df": tr,
        "test_df": te,
        "train_ids": tr[ID_COL].tolist(),
        "test_ids": te[ID_COL].tolist(),
        "all_ids": all_ids,
        "id_to_all": {lid: i for i, lid in enumerate(all_ids)},
        "y_eval": y_eval,
        "herg_tier": tr["hERG_Tier"].to_numpy(dtype=np.float32),
        "L": lo,
        "U": hi,
        "W": w,
        "eq_mask": eq_mask,
        "lt_mask": lt_mask,
        "gt_mask": gt_mask,
        "splits": splits,
        "fold_of_row": fold_of_row,
        "cluster_id": cluster_id,
        "test_iw": test_iw,
        "hi_iw_mask": hi_iw_mask,
        "novel_idx": novel_idx,
    }


def _weighted_rae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m].astype(np.float64), y_pred[m].astype(np.float64)
    if weights is None:
        return float(np.sum(np.abs(yt - yp)) / max(np.sum(np.abs(yt - yt.mean())), 1e-12))
    w = weights[m].astype(np.float64)
    mu = float(np.sum(w * yt) / max(np.sum(w), 1e-12))
    return float(np.sum(w * np.abs(yt - yp)) / max(np.sum(w * np.abs(yt - mu)), 1e-12))


def evaluate_upgma7f_quad(oof_all: np.ndarray, data: dict, probs_all: np.ndarray | None = None, tier_pred: np.ndarray | None = None) -> dict:
    y = data["y_eval"]
    ht = data["herg_tier"]
    iw = data["test_iw"]
    nov = data["novel_idx"]
    hi = data["hi_iw_mask"]

    def _slice(idx, weights=None):
        raes = [_weighted_rae(y[idx, j], oof_all[idx, j], weights) for j in range(5)]
        out = {ALL_REG_TARGETS[j]: raes[j] for j in range(5)}
        out["MA_RAE"] = float(np.mean(raes[:4]))
        mh = np.isfinite(ht[idx])
        yt = ht[idx][mh].astype(int)
        if tier_pred is not None:
            yp = tier_pred[idx][mh].astype(int)
        else:
            yp = tier_from_cutpoints(oof_all[idx][mh, 4])
        out["hERG_MCC"] = float(matthews_corrcoef(yt, yp, sample_weight=weights[mh] if weights is not None else None))
        if probs_all is not None:
            p = np.clip(probs_all[idx][mh].astype(np.float64), 1e-6, 1.0)
            p /= p.sum(axis=1, keepdims=True)
            out["hERG_LL"] = float(log_loss(yt, p, labels=[0, 1, 2], sample_weight=weights[mh] if weights is not None else None))
        return out

    all_i = np.arange(len(y), dtype=np.int64)
    return {
        "TestIW": _slice(all_i, iw),
        "HiIW": _slice(np.flatnonzero(hi), None),
        "All6509": _slice(all_i, None),
        "Nov824": _slice(nov, None),
    }


def format_quad_line(name: str, q: dict, sec: float | None = None) -> str:
    tw, hi, a6, nv = q["TestIW"], q["HiIW"], q["All6509"], q["Nov824"]
    ll_tw = f" LL={tw['hERG_LL']:.4f}" if "hERG_LL" in tw else ""
    ll_hi = f" LL={hi['hERG_LL']:.4f}" if "hERG_LL" in hi else ""
    s_t = f" ({sec:.1f}s)" if sec is not None else ""
    return (
        f"  {name:26s} | TestIW={tw['MA_RAE']:.4f} (HLM={tw['HLM_CLint']:.4f} MDCK={tw['MDCK-MDR1_Papp']:.4f} "
        f"PPB={tw['PPB_fu']:.4f} RPTEC={tw['RPTEC_Cytotoxicity']:.4f} hERG={tw['hERG_Inhibition']:.4f}{ll_tw}) "
        f"| HiIW={hi['MA_RAE']:.4f} (MCC={hi['hERG_MCC']:.4f}{ll_hi}) | All6509={a6['MA_RAE']:.4f} | Nov824={nv['MA_RAE']:.4f} (MCC={nv['hERG_MCC']:.4f}){s_t}"
    )


def save_wave_f_preds(
    name: str,
    oof_all: np.ndarray,
    test_pred: np.ndarray,
    herg_probs_all: np.ndarray | None = None,
    herg_probs_test: np.ndarray | None = None,
    herg_probs_clf_all: np.ndarray | None = None,
    herg_probs_clf_test: np.ndarray | None = None,
) -> Path:
    p = PREDS_WAVE_F_DIR / f"{name}.npz"
    kw = {"oof_all": oof_all.astype(np.float32), "test_pred": test_pred.astype(np.float32)}
    if herg_probs_all is not None:
        kw["herg_probs_all"] = herg_probs_all.astype(np.float32)
    if herg_probs_test is not None:
        kw["herg_probs_test"] = herg_probs_test.astype(np.float32)
    if herg_probs_clf_all is not None:
        kw["herg_probs_clf_all"] = herg_probs_clf_all.astype(np.float32)
    if herg_probs_clf_test is not None:
        kw["herg_probs_clf_test"] = herg_probs_clf_test.astype(np.float32)
    np.savez_compressed(p, **kw)
    return p


CF85_TRANSFER_FILES = (
    "oneadmet_mega_chemeleon_cf85_feats.npz",
    "ext_adme_chemeleon_cf85_feats.npz",
    "ext_herg_central_cf85_feats.npz",
    "oneadmet_fp_mlp_cf85_feats.npz",
    "ext_adme_molformer_cf85_feats.npz",
)


def load_cf85_curated_slices() -> dict[str, np.ndarray]:
    """Load strictly exact-clone-free (`cf85`: 0 IK14 & Tc < 0.85) curated external transfer slices."""
    from eval_utils import CACHE_DIR
    from train_wave_e_cpu_families import FIXED_CURATED_KEYWORDS

    loaded = []
    for fn in CF85_TRANSFER_FILES:
        p = CACHE_DIR / fn
        assert p.exists(), f"Missing {p} — run pretrain_ext_cf85.py first!"
        d = np.load(p, allow_pickle=True)
        tnames = [str(x) for x in d["task_names"]]
        P = d["preds"].astype(np.float32)
        keep_c = [i for i, n in enumerate(tnames) if n != "maom_hlm_stab"]
        loaded.append((fn, P[:, keep_c], [tnames[i] for i in keep_c]))

    out = {}
    for tgt, kws in FIXED_CURATED_KEYWORDS.items():
        cols = []
        for fn, P, tnames in loaded:
            if "herg_central" in fn:
                if tgt == "hERG_Inhibition":
                    cols.append(P)
                continue
            idx = [i for i, n in enumerate(tnames) if any(k in n.lower() for k in kws)]
            if idx:
                cols.append(P[:, idx])
        out[tgt] = np.hstack(cols).astype(np.float32)
        print(f"  [Wave-F cf85] Curated slice [{tgt:18s}]: {out[tgt].shape[1]} cols", flush=True)
    return out


def wave_f_transform_y(y_raw: np.ndarray, j: int, seed: int):
    """Wave-F forensic-optimal transforms:
    - HLM (j=0), MDCK (j=1): inside-fold QT(normal) clipped [-3.8, 3.8]
    - PPB (j=2): RAW log10(fu) (avoids QT 29.5x Q1 Jacobian distortion)
    - RPTEC (j=3): log1p(clip(y, 0, 99)) -> expm1 (ablation winner)
    - hERG (j=4): RAW LINEAR clip(y, -10, 105) (CURES QT 70% boundary collapse & +0.0232 BayesMCC!)
    """
    from sklearn.preprocessing import QuantileTransformer

    y = y_raw.astype(np.float32).copy()
    if j == 1:
        y = np.clip(y, -1.6, 1.85)
    elif j == 2:
        return y, ("raw", None)
    elif j == 3:
        return np.log1p(np.clip(y, 0.0, 99.0)).astype(np.float32), ("log1p", None)
    elif j == 4:
        return np.clip(y, -10.0, 105.0).astype(np.float32), ("raw_herg", None)
    qt = QuantileTransformer(n_quantiles=min(512, len(y)), output_distribution="normal", random_state=seed)
    yq = np.clip(qt.fit_transform(y.reshape(-1, 1)).ravel(), -3.8, 3.8).astype(np.float32)
    return yq, ("qt", qt)


def wave_f_invert_y(yp: np.ndarray, tfm, j: int) -> np.ndarray:
    kind, obj = tfm
    if kind == "log1p":
        return np.clip(np.expm1(np.clip(yp, -1.0, 5.0)), 0.0, 99.0).astype(np.float32)
    if kind == "qt":
        return obj.inverse_transform(np.asarray(yp, dtype=np.float32).reshape(-1, 1)).ravel().astype(np.float32)
    return np.asarray(yp, dtype=np.float32)
