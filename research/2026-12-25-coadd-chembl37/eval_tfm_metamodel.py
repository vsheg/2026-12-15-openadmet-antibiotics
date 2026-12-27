"""Evaluate best Tabular Foundation Models (`Kumo-Tabular Large` & `Causilo 1.5`) as the metamodel aggregating leg outputs.

Strictly nested 7-fold pure-novel Taylor-Butina CV (`N = 824`, zero outer-fold peeking):
  - Context for fold k: `fold_ids != k` (~706 novel out-of-fold rows)
  - Query for fold k:   `fold_ids == k` (~118 novel rows) and `test_2789` (2,789 test rows)
  - Tests replacing Checkpoint #3's linear metamodel (`Sparse_PerTarget` / `SparseShrunkLL`) with:
      1. `Kumo-Tabular Large` (`q500` L1 median for regression; 3-class + 999-quantile posteriors -> `BayesMCC` for hERG)
      2. `Causilo 1.5` (`median` for regression; 3-class + 999-quantile posteriors -> `BayesMCC` for hERG)
      3. `50/50 Kumo-Large + Causilo 1.5` TFM meta-ensemble
  - Compares two leg-feature views (`compact` target+summary view vs `full` all-endpoint leg matrix) across:
      - `Ckpt3_16m` (original 16 Checkpoint #3 legs)
      - `OptionA_16m` (replace 5 full legs that improved >= 0.01)
      - `OptionB_16m` (replace only the track output that improved >= 0.01)
      - `Union_21m` (original 16 legs + 5 >= 0.01 CO-ADD/ChEMBL-37 legs)
"""

from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP_DIR = Path(__file__).resolve().parent
PREDS_DIR = EXP_DIR / "preds"
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
BASE_PREDS_DIR = AUTORESEARCH_DIR / "preds"
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from src.config import MODELS_DIR  # noqa: E402

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import log_loss, matthews_corrcoef  # noqa: E402

from eval_leaderboard import (  # noqa: E402
    _norm_probs,
    _tl1p_transform,
    bayes_expected_mcc_decode,
    build_family_balanced_probs,
    fit_sparse_ll_probs,
    fit_sparse_pertarget_ensemble,
)
from eval_utils import (  # noqa: E402
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    evaluate_novel_oof,
    load_canonical_data,
)
from train_causilo_kumo_v2 import _predict_kumo_n  # noqa: E402
from train_l2_adme_v2 import _predict_kumo_reg_with_qtier  # noqa: E402
from train_new_tfms import _predict_causilo, _predict_causilo_reg_with_qtier  # noqa: E402

warnings.filterwarnings("ignore")

QUAL_5_MAP = {
    "graphgps_cofold_ft": "graphgps_cofold_ft_cb37",
    "kumo_mega_v3": "kumo_mega_v3_cb37",
    "causilo_mega_v3": "causilo_mega_v3_cb37",
    "l2_causilo_adme_v2": "l2_causilo_adme_v2_cb37",
    "l2_kumo_adme_v2": "l2_kumo_adme_v2_cb37",
}


def _load_m(path: Path) -> dict:
    d = np.load(path)
    return {
        "oof": d["oof_novel"].astype(np.float64),
        "test": d["test_pred"].astype(np.float64),
        "probs": d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None,
        "probs_te": d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None,
    }


def _fast_reg_metrics(oof_pred: np.ndarray, y_nov: np.ndarray) -> tuple[float, list[float]]:
    raes = []
    for j in range(5):
        m = np.isfinite(y_nov[:, j])
        yv = y_nov[m, j]
        raes.append(float(np.abs(yv - oof_pred[m, j]).sum() / np.abs(yv - yv.mean()).sum()))
    return float(np.mean(raes[:4])), raes


def _row_stats(mat: np.ndarray) -> np.ndarray:
    med = np.median(mat, axis=1, keepdims=True)
    mn = np.mean(mat, axis=1, keepdims=True)
    sd = np.std(mat, axis=1, keepdims=True)
    iqr = np.percentile(mat, 75, axis=1, keepdims=True) - np.percentile(mat, 25, axis=1, keepdims=True)
    return np.hstack([med, mn, sd, iqr]).astype(np.float32)


def _build_fold_meta_features(
    oof_raw: np.ndarray,
    te_raw: np.ndarray,
    prob_oof_list: list[np.ndarray],
    prob_te_list: list[np.ndarray],
    y_nov: np.ndarray,
    tr_m_fold: np.ndarray,
    va_m_fold: np.ndarray,
    lo_hlm: float,
    hi_hlm: float,
):
    """Build inside-fold TL-1p-debiased leg tensors (fit strictly on tr_m_fold)."""
    n_m = oof_raw.shape[1]
    oof_k = oof_raw.copy()
    te_k = te_raw.copy()
    tr_hlm = tr_m_fold & np.isfinite(y_nov[:, 0])
    for mi in range(n_m):
        res = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_nov[tr_hlm, 0] - _tl1p_transform(oof_raw[tr_hlm, mi, 0], b, lo_hlm, hi_hlm)))),
            bounds=(0.05, 2.5),
            method="bounded",
        )
        bk = float(res.x)
        oof_k[:, mi, 0] = _tl1p_transform(oof_raw[:, mi, 0], bk, lo_hlm, hi_hlm)
        te_k[:, mi, 0] = _tl1p_transform(te_raw[:, mi, 0], bk, lo_hlm, hi_hlm)

    # Independent log-probs & expected-tier per classifier leg: p0, p2, p1+2*p2
    po_blocks, pt_blocks = [], []
    for po, pt in zip(prob_oof_list, prob_te_list, strict=True):
        pon, ptn = _norm_probs(po), _norm_probs(pt)
        po_blocks.append(np.column_stack([pon[:, 0], pon[:, 2], pon[:, 1] + 2.0 * pon[:, 2]]))
        pt_blocks.append(np.column_stack([ptn[:, 0], ptn[:, 2], ptn[:, 1] + 2.0 * ptn[:, 2]]))
    P_oof = np.hstack(po_blocks).astype(np.float32)
    P_te = np.hstack(pt_blocks).astype(np.float32)
    return oof_k.astype(np.float32), te_k.astype(np.float32), P_oof, P_te


def run_tfm_metamodel_on_pool(
    pool_name: str,
    pool: dict[str, dict],
    data: dict,
    kumo_cache: dict,
    view: str = "compact",
) -> None:
    t0 = time.monotonic()
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    mh_all = np.isfinite(ht_nov)
    yt_all = ht_nov[mh_all].astype(int)
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_nov = len(nov_idx)
    n_te = len(data["test_ids"])
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    names = sorted(pool.keys())
    oof_raw = np.stack([pool[n]["oof"] for n in names], axis=1)
    te_raw = np.stack([pool[n]["test"] for n in names], axis=1)
    pnames = [n for n in names if pool[n]["probs"] is not None and pool[n]["probs_te"] is not None]
    prob_oof_list = [pool[n]["probs"] for n in pnames]
    prob_te_list = [pool[n]["probs_te"] for n in pnames]

    oof_kumo = np.zeros((n_nov, 5), dtype=np.float64)
    te_kumo = np.zeros((n_te, 5), dtype=np.float64)
    oof_caus = np.zeros((n_nov, 5), dtype=np.float64)
    te_caus = np.zeros((n_te, 5), dtype=np.float64)

    pr_kumo_clf = np.zeros((n_nov, 3), dtype=np.float64)
    pt_kumo_clf = np.zeros((n_te, 3), dtype=np.float64)
    pr_caus_clf = np.zeros((n_nov, 3), dtype=np.float64)
    pt_caus_clf = np.zeros((n_te, 3), dtype=np.float64)

    pr_kumo_qt = np.zeros((n_nov, 3), dtype=np.float64)
    pt_kumo_qt = np.zeros((n_te, 3), dtype=np.float64)
    pr_caus_qt = np.zeros((n_nov, 3), dtype=np.float64)
    pt_caus_qt = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tr_f = fold_ids != k
        va_f = fold_ids == k
        oof_k, te_k, P_oof, P_te = _build_fold_meta_features(
            oof_raw, te_raw, prob_oof_list, prob_te_list, y_nov, tr_f, va_f, lo_hlm, hi_hlm
        )

        # Cross-endpoint medians across legs: (N, 5)
        med_oof = np.median(oof_k, axis=1)
        med_te = np.median(te_k, axis=1)
        flat_oof = oof_k.reshape(n_nov, -1)
        flat_te = te_k.reshape(n_te, -1)

        for j in range(5):
            if view == "compact":
                other_cols = [c for c in range(5) if c != j]
                extra_o = P_oof if j == 4 else np.empty((n_nov, 0), dtype=np.float32)
                extra_t = P_te if j == 4 else np.empty((n_te, 0), dtype=np.float32)
                X_o = np.hstack([oof_k[:, :, j], _row_stats(oof_k[:, :, j]), med_oof[:, other_cols], extra_o]).astype(np.float32)
                X_t = np.hstack([te_k[:, :, j], _row_stats(te_k[:, :, j]), med_te[:, other_cols], extra_t]).astype(np.float32)
            else:
                X_o = np.hstack([flat_oof, _row_stats(oof_k[:, :, j]), P_oof]).astype(np.float32)
                X_t = np.hstack([flat_te, _row_stats(te_k[:, :, j]), P_te]).astype(np.float32)

            tr_j = tr_f & np.isfinite(y_nov[:, j])
            yj = y_nov[tr_j, j].astype(np.float32)
            if j == 3:
                yj = np.clip(yj, 0.0, 99.0)

            if j == 4:
                kv, kt, qkv, qkt = _predict_kumo_reg_with_qtier(
                    X_o[tr_j], yj, X_o[va_f], X_t, model_cache=kumo_cache, seed=700 + k, num_estimators=16
                )
                cv, ct, qcv, qct = _predict_causilo_reg_with_qtier(
                    X_o[tr_j], yj, X_o[va_f], X_t, seed=700 + k
                )
                pr_kumo_qt[va_f] = qkv
                pt_kumo_qt += qkt / n_folds
                pr_caus_qt[va_f] = qcv
                pt_caus_qt += qct / n_folds
            else:
                kv, kt = _predict_kumo_n(
                    X_o[tr_j], yj, X_o[va_f], X_t, is_clf=False, model_cache=kumo_cache, seed=700 + 10 * j + k, num_estimators=16
                )
                cv, ct = _predict_causilo(
                    X_o[tr_j], yj, X_o[va_f], X_t, is_clf=False, seed=700 + 10 * j + k
                )

            if j == 3:
                kv, kt = np.clip(kv, 0.0, 99.0), np.clip(kt, 0.0, 99.0)
                cv, ct = np.clip(cv, 0.0, 99.0), np.clip(ct, 0.0, 99.0)
            oof_kumo[va_f, j] = kv
            te_kumo[:, j] += kt / n_folds
            oof_caus[va_f, j] = cv
            te_caus[:, j] += ct / n_folds

        # Track-2 direct 3-class TFM metamodel
        if view == "compact":
            X_ho = np.hstack([P_oof, oof_k[:, :, 4], _row_stats(oof_k[:, :, 4]), med_oof[:, :4]]).astype(np.float32)
            X_ht = np.hstack([P_te, te_k[:, :, 4], _row_stats(te_k[:, :, 4]), med_te[:, :4]]).astype(np.float32)
        else:
            X_ho = np.hstack([P_oof, flat_oof, _row_stats(oof_k[:, :, 4])]).astype(np.float32)
            X_ht = np.hstack([P_te, flat_te, _row_stats(te_k[:, :, 4])]).astype(np.float32)

        tr_h = tr_f & mh_all
        yh = ht_nov[tr_h].astype(int)
        ck_v, ck_t = _predict_kumo_n(
            X_ho[tr_h], yh, X_ho[va_f], X_ht, is_clf=True, model_cache=kumo_cache, seed=900 + k, num_estimators=16
        )
        cc_v, cc_t = _predict_causilo(
            X_ho[tr_h], yh, X_ho[va_f], X_ht, is_clf=True, seed=900 + k
        )
        pr_kumo_clf[va_f] = _norm_probs(ck_v)
        pt_kumo_clf += _norm_probs(ck_t) / n_folds
        pr_caus_clf[va_f] = _norm_probs(cc_v)
        pt_caus_clf += _norm_probs(cc_t) / n_folds

    # Compare linear baseline metamodel vs Kumo-Large vs Causilo 1.5 vs 50/50 Kumo+Causilo on this exact pool
    ens_lin, _, _ = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds)
    _, _, br_o, _, _ = build_family_balanced_probs(pool, names, ens_lin, ht_nov, fold_ids, n_folds)
    psh_o, _ = fit_sparse_ll_probs(prob_oof_list + [br_o], ht_nov, fold_ids, n_folds, max_ll_gap=0.028, l2=0.04)
    pll_o, _ = fit_sparse_ll_probs(prob_oof_list + [br_o], ht_nov, fold_ids, n_folds, max_ll_gap=1.0, l2=0.0)

    dt = time.monotonic() - t0
    print(f"\n=== Pool: {pool_name} ({len(names)} legs, view={view}, {dt:.1f}s) ===", flush=True)

    for lbl, r_pred, p_pred in [
        ("Linear Meta (Sparse_PerTarget / SparseShrunkLL)", ens_lin, psh_o),
        ("Linear Meta (Sparse_PerTarget / Full LLBlend)  ", ens_lin, pll_o),
        ("Kumo-Large Meta (q500 reg / 3-class clf)       ", oof_kumo, pr_kumo_clf),
        ("Kumo-Large Meta (q500 reg / 999-Q tier)        ", oof_kumo, pr_kumo_qt),
        ("Kumo-Large Meta (q500 reg / 50-50 Clf+999Q)    ", oof_kumo, 0.5 * pr_kumo_clf + 0.5 * pr_kumo_qt),
        ("Causilo 1.5 Meta (median reg / 3-class clf)    ", oof_caus, pr_caus_clf),
        ("Causilo 1.5 Meta (median reg / 999-Q tier)     ", oof_caus, pr_caus_qt),
        ("Causilo 1.5 Meta (median reg / 50-50 Clf+999Q) ", oof_caus, 0.5 * pr_caus_clf + 0.5 * pr_caus_qt),
        ("50/50 Kumo+Causilo TFM Meta (Clf+999Q)         ", 0.5 * (oof_kumo + oof_caus), 0.25 * (pr_kumo_clf + pr_kumo_qt + pr_caus_clf + pr_caus_qt)),
        ("50/50 Linear + TFM Meta Hybrid                 ", 0.5 * ens_lin + 0.25 * (oof_kumo + oof_caus), 0.5 * pll_o + 0.125 * (pr_kumo_clf + pr_kumo_qt + pr_caus_clf + pr_caus_qt)),
    ]:
        ma, raes = _fast_reg_metrics(r_pred, y_nov)
        pn = _norm_probs(p_pred)
        ll = float(log_loss(yt_all, pn[mh_all]))
        bmcc = float(matthews_corrcoef(yt_all, bayes_expected_mcc_decode(pn)[mh_all]))
        amcc = float(matthews_corrcoef(yt_all, pn[mh_all].argmax(1)))
        print(
            f"  {lbl} | MA-RAE={ma:.4f} [HLM={raes[0]:.4f} MDCK={raes[1]:.4f} PPB={raes[2]:.4f} RPTEC={raes[3]:.4f}] | "
            f"LL={ll:.4f} BayesMCC={bmcc:.4f} (ArgMCC={amcc:.4f})",
            flush=True,
        )


def main() -> None:
    data = load_canonical_data()
    base = {p.stem: _load_m(p) for p in sorted(BASE_PREDS_DIR.glob("*.npz")) if not p.name.startswith("ablate_")}
    cb5 = {k: _load_m(PREDS_DIR / f"{v}.npz") for k, v in QUAL_5_MAP.items()}

    opt_a = {k: (dict(cb5[k]) if k in cb5 else dict(v)) for k, v in base.items()}
    opt_b = {k: dict(v) for k, v in base.items()}
    opt_b["graphgps_cofold_ft"]["oof"] = cb5["graphgps_cofold_ft"]["oof"]
    opt_b["graphgps_cofold_ft"]["test"] = cb5["graphgps_cofold_ft"]["test"]
    for k2 in ("kumo_mega_v3", "causilo_mega_v3", "l2_causilo_adme_v2", "l2_kumo_adme_v2"):
        opt_b[k2]["probs"] = cb5[k2]["probs"]
        opt_b[k2]["probs_te"] = cb5[k2]["probs_te"]

    union_21 = {**{k: dict(v) for k, v in base.items()}, **{QUAL_5_MAP[k]: dict(cb5[k]) for k in QUAL_5_MAP}}

    kumo_cache: dict = {}
    for view in ("compact", "full"):
        for pname, pdict in (
            ("Ckpt3_16m", base),
            ("OptionA_16m", opt_a),
            ("OptionB_16m", opt_b),
            ("Union_21m", union_21),
        ):
            run_tfm_metamodel_on_pool(pname, pdict, data, kumo_cache, view=view)

    kumo_cache.clear()
    del kumo_cache
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
