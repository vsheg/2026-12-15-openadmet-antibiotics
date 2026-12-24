"""Strictly nested 7-fold pure-novel leaderboard & ensemble evaluator with TL-1p + Sparse_PerTarget + Ordinal Track-2."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

from eval_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    PREDS_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
)

warnings.filterwarnings("ignore", category=UserWarning)


def _laplace_cdf(x: np.ndarray, mu: np.ndarray, b: float) -> np.ndarray:
    z = (x - mu) / b
    return np.where(z <= 0.0, 0.5 * np.exp(np.clip(z, -60.0, 0.0)), 1.0 - 0.5 * np.exp(np.clip(-z, -60.0, 0.0)))


def _laplace_ppf(p: np.ndarray, mu: np.ndarray, b: float) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.where(p <= 0.5, mu + b * np.log(2.0 * p), mu - b * np.log(2.0 * (1.0 - p)))


def _tl1p_transform(mu: np.ndarray, b: float, lo: float, hi: float) -> np.ndarray:
    p_mid = 0.5 * (_laplace_cdf(lo, mu, b) + _laplace_cdf(hi, mu, b))
    return _laplace_ppf(p_mid, mu, b)


def _fit_tl1p_nested(oof_col: np.ndarray, y_col: np.ndarray, fold_ids: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Strictly nested 1-parameter Truncated-Laplace conditional median calibration (zero shift param)."""
    out = np.zeros_like(oof_col, dtype=np.float64)
    for k in np.unique(fold_ids):
        tr = (fold_ids != k) & np.isfinite(y_col)
        va = fold_ids == k
        res = minimize_scalar(
            lambda b: float(np.mean(np.abs(y_col[tr] - _tl1p_transform(oof_col[tr], b, lo, hi)))),
            bounds=(0.05, 2.5),
            method="bounded",
        )
        out[va] = _tl1p_transform(oof_col[va], float(res.x), lo, hi)
    return out


def _fit_pos_l1_weights(
    X: np.ndarray, y: np.ndarray, l2: float = 0.02, use_intercept: bool = True, simplex: bool = False
) -> tuple[np.ndarray, float]:
    n_m = X.shape[1]
    scale = max(float(np.mean(np.abs(y - np.mean(y)))), 1e-6)
    if simplex:
        def obj_s(logits):
            e = np.exp(logits - np.max(logits))
            w = e / e.sum()
            return float(np.mean(np.abs(y - X @ w)) / scale + l2 * np.sum((w - 1.0 / n_m) ** 2))
        res = minimize(obj_s, np.zeros(n_m), method="BFGS", options={"maxiter": 300})
        e = np.exp(res.x - np.max(res.x))
        return e / e.sum(), 0.0

    w0 = np.full(n_m, 1.0 / n_m, dtype=np.float64)
    p0 = np.concatenate([w0, [0.0]]) if use_intercept else w0
    bounds = [(0.0, 2.0)] * n_m + ([(-10.0, 10.0)] if use_intercept else [])

    def obj(p):
        w = p[:n_m]
        b = p[n_m] if use_intercept else 0.0
        pred = X @ w + b
        return float(np.mean(np.abs(y - pred)) / scale + l2 * np.sum(w * w) + 0.005 * (b / scale) ** 2)

    res = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    w = np.maximum(res.x[:n_m], 0.0)
    b = float(res.x[n_m]) if use_intercept else 0.0
    return w, b


def _fit_prob_blend_weights(probs_list: list[np.ndarray], y: np.ndarray, l2: float = 0.0) -> np.ndarray:
    n_m = len(probs_list)

    def obj(logits):
        e = np.exp(logits - np.max(logits))
        w = e / e.sum()
        p = sum(wi * pi for wi, pi in zip(w, probs_list, strict=True))
        p = np.clip(p, 1e-6, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        return float(log_loss(y, p) + l2 * np.sum((w - 1.0 / n_m) ** 2))

    res = minimize(obj, np.zeros(n_m), method="BFGS", options={"maxiter": 200})
    e = np.exp(res.x - np.max(res.x))
    return e / e.sum()


def _norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def ordinal_median_decode(probs: np.ndarray) -> np.ndarray:
    """Zero-parameter Bayes-optimal L1 ordinal median decoder: 0 if p0>=0.5, 2 if p2>0.5, else 1."""
    p = _norm_probs(probs)
    return np.where(p[:, 0] >= 0.5, 0, np.where(p[:, 2] > 0.5, 2, 1)).astype(int)


def prior_adj_argmax_decode(probs: np.ndarray, gamma: float = 0.20) -> np.ndarray:
    """Zero-MCC-tuning prior-adjusted argmax: argmax(P / P_mean**gamma) prevents both Tier-1 & Tier-2 starvation."""
    p = _norm_probs(probs)
    pm = np.clip(p.mean(axis=0, keepdims=True), 1e-4, 1.0)
    return (p / np.power(pm, gamma)).argmax(axis=1).astype(int)


def hybrid_ord_arg_decode(probs: np.ndarray) -> np.ndarray:
    """Zero-parameter hybrid ordinal/argmax: 0 if p0>=0.5 else (2 if p2>=p1 else 1); preserves Tier-2 recall."""
    p = _norm_probs(probs)
    return np.where(p[:, 0] >= 0.5, 0, np.where(p[:, 2] >= p[:, 1], 2, 1)).astype(int)


def exp_tier_decode(probs: np.ndarray, t1: float = 0.5, t2: float = 1.5) -> np.ndarray:
    """Zero-parameter ordinal expected-tier decoder: E[tier] = p1 + 2*p2 cut at (t1, t2)."""
    p = _norm_probs(probs)
    et = p[:, 1] + 2.0 * p[:, 2]
    return np.where(et < t1, 0, np.where(et >= t2, 2, 1)).astype(int)


def bayes_expected_mcc_decode(probs: np.ndarray, n_sweeps: int = 8) -> np.ndarray:
    """Zero-parameter, zero-label Bayes-optimal multiclass MCC decoder given calibrated posterior P (N, 3)."""
    P = _norm_probs(probs)
    N, K = P.shape
    yhat = P.argmax(axis=1).astype(np.int64)
    C = np.zeros((K, K), dtype=np.float64)
    for j in range(K):
        C[:, j] = P[yhat == j].sum(axis=0)
    t = C.sum(axis=1)
    sum_t2 = float(np.sum(t * t))
    denom_t = np.sqrt(max(N * N - sum_t2, 1e-12))

    for _ in range(n_sweeps):
        changed = 0
        c_cur = float(np.trace(C))
        p_cur = C.sum(axis=0)
        for n in range(N):
            old_j = yhat[n]
            pn = P[n]
            c_base = c_cur - pn[old_j]
            p_cur[old_j] -= 1.0
            sum_p2_base = float(np.dot(p_cur, p_cur))
            tp_base = float(np.dot(t, p_cur))
            best_j, best_v = old_j, -1e9
            for j in range(K):
                c_new = c_base + pn[j]
                tp_new = tp_base + t[j]
                sp2_new = sum_p2_base + 2.0 * p_cur[j] + 1.0
                v = (c_new * N - tp_new) / (denom_t * np.sqrt(max(N * N - sp2_new, 1e-12)))
                if v > best_v:
                    best_v, best_j = v, j
            p_cur[best_j] += 1.0
            c_cur = c_base + pn[best_j]
            if best_j != old_j:
                C[:, old_j] -= pn
                C[:, best_j] += pn
                yhat[n] = best_j
                changed += 1
        if changed == 0:
            break
    return yhat.astype(int)


def select_sparse_pertarget_indices(X_tr: np.ndarray, y_tr: np.ndarray, max_rel_gap: float = 0.08, min_k: int = 5) -> np.ndarray:
    """Strictly inside-fold per-target model filter: keep models within (1 + max_rel_gap) of best fold MAE."""
    maes = np.mean(np.abs(X_tr - y_tr[:, None]), axis=0)
    order = np.argsort(maes)
    best = float(maes[order[0]])
    keep = order[maes[order] <= best * (1.0 + max_rel_gap)]
    if len(keep) < min(min_k, len(order)):
        keep = order[: min(min_k, len(order))]
    return np.sort(keep)


def fit_sparse_pertarget_ensemble(
    oof_raw: np.ndarray, y_nov: np.ndarray, fold_ids: np.ndarray, n_folds: int,
    te_raw: np.ndarray | None = None,
):
    """100% strictly nested per-target sparse meta-learner (TL-1p on HLM fit strictly inside each fold k!)."""
    n_nov, n_m, _ = oof_raw.shape
    ens_oof = np.zeros((n_nov, 5), dtype=np.float64)
    ens_te = np.zeros((len(te_raw), 5), dtype=np.float64) if te_raw is not None else None
    w_acc = np.zeros((n_m, 5), dtype=np.float64)
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    gaps = (0.045, 0.080, 0.045, 0.060, 0.055)
    min_ks = (6, 8, 6, 7, 7)

    for j in range(5):
        use_simplex = True
        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
            va_m = fold_ids == k
            if j == 0:
                Xo_tr = np.zeros((int(tr_m.sum()), n_m), dtype=np.float64)
                Xo_va = np.zeros((int(va_m.sum()), n_m), dtype=np.float64)
                Xt_k = np.zeros((len(te_raw), n_m), dtype=np.float64) if te_raw is not None else None
                for mi in range(n_m):
                    res = minimize_scalar(
                        lambda b: float(np.mean(np.abs(y_nov[tr_m, 0] - _tl1p_transform(oof_raw[tr_m, mi, 0], b, lo_hlm, hi_hlm)))),
                        bounds=(0.05, 2.5), method="bounded",
                    )
                    bk = float(res.x)
                    Xo_tr[:, mi] = _tl1p_transform(oof_raw[tr_m, mi, 0], bk, lo_hlm, hi_hlm)
                    Xo_va[:, mi] = _tl1p_transform(oof_raw[va_m, mi, 0], bk, lo_hlm, hi_hlm)
                    if Xt_k is not None:
                        Xt_k[:, mi] = _tl1p_transform(te_raw[:, mi, 0], bk, lo_hlm, hi_hlm)
            else:
                Xo_tr = oof_raw[tr_m, :, j]
                Xo_va = oof_raw[va_m, :, j]
                Xt_k = te_raw[:, :, j] if te_raw is not None else None

            keep = select_sparse_pertarget_indices(Xo_tr, y_nov[tr_m, j], max_rel_gap=gaps[j], min_k=min_ks[j])
            w_sub, b = _fit_pos_l1_weights(
                Xo_tr[:, keep], y_nov[tr_m, j],
                l2=0.02 if use_simplex else 0.015,
                use_intercept=not use_simplex,
                simplex=use_simplex,
            )
            pred_va = Xo_va[:, keep] @ w_sub + b
            if j == 3:
                pred_va = np.clip(pred_va, 0.0, 99.0)
            ens_oof[va_m, j] = pred_va
            if ens_te is not None and Xt_k is not None:
                pred_te = Xt_k[:, keep] @ w_sub + b
                if j == 3:
                    pred_te = np.clip(pred_te, 0.0, 99.0)
                ens_te[:, j] += pred_te / n_folds
            w_acc[keep, j] += w_sub / n_folds
    return ens_oof, ens_te, w_acc


def build_family_balanced_probs(models: dict, names: list[str], ens_oof: np.ndarray, ht_nov: np.ndarray, fold_ids: np.ndarray, n_folds: int, ens_te: np.ndarray | None = None):
    """Zero-meta-overfit Family-Balanced probability blend + continuous hERG_Inhibition logistic bridge."""
    mh = np.isfinite(ht_nov)
    n_nov = len(ht_nov)
    n_te = len(ens_te) if ens_te is not None else 0

    bridge_oof = np.zeros((n_nov, 3), dtype=np.float64)
    bridge_te = np.zeros((n_te, 3), dtype=np.float64) if ens_te is not None else None
    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(ens_oof[tr, 4:5], ht_nov[tr].astype(int))
        bridge_oof[va] = lr.predict_proba(ens_oof[va, 4:5])
        if bridge_te is not None:
            bridge_te += lr.predict_proba(ens_te[:, 4:5]) / n_folds

    # Group available classifiers into orthogonal architectural families and average inside each family first!
    def _family(nm: str) -> str:
        if "boltz2" in nm or "chai1" in nm:
            return "struct3d_cofold"
        if "causilo" in nm:
            return "causilo"
        if "kumo" in nm:
            return "kumo"
        if "tabpfn" in nm or "tabfm" in nm:
            return "tabfm"
        if "catboost" in nm or "lgb" in nm or "xgb" in nm:
            return "gbdt"
        if "delta_qsar" in nm or "kernel" in nm or "svr" in nm or "gp" in nm:
            return "kernel_sar"
        if "molformer" in nm:
            return "molformer"
        if "graphgps" in nm:
            return "graphgps"
        if "chemprop" in nm or "gnn" in nm or "atom_attn" in nm or "e2e_graph" in nm or "pure_atom" in nm:
            return "gnn"
        if "unimol2" in nm:
            return "unimol2"
        if "tabm" in nm or "resmlp" in nm or "gated_attn" in nm or "moljepa" in nm:
            return "neural_tab"
        return "other"

    fam_buckets_oof: dict[str, list[np.ndarray]] = {}
    fam_buckets_te: dict[str, list[np.ndarray]] = {}
    for n in names:
        if models[n]["probs"] is None:
            continue
        f = _family(n)
        fam_buckets_oof.setdefault(f, []).append(_norm_probs(models[n]["probs"]))
        if ens_te is not None and models[n].get("probs_te") is not None:
            fam_buckets_te.setdefault(f, []).append(_norm_probs(models[n]["probs_te"]))

    fam_oofs = [np.mean(v, axis=0) for v in fam_buckets_oof.values()] + [bridge_oof, bridge_oof]
    p_eq_oof = _norm_probs(np.mean(fam_oofs, axis=0))
    p_eq_te = None
    if ens_te is not None and fam_buckets_te:
        fam_tes = [np.mean(v, axis=0) for v in fam_buckets_te.values()] + [bridge_te, bridge_te]
        p_eq_te = _norm_probs(np.mean(fam_tes, axis=0))
    return p_eq_oof, p_eq_te, bridge_oof, bridge_te, sorted(fam_buckets_oof.keys())


def _temp_scale_probs(p: np.ndarray, temp: float) -> np.ndarray:
    lp = np.log(np.clip(_norm_probs(p), 1e-6, 1.0)) / max(temp, 1e-3)
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def fit_sparse_ll_probs(
    prob_list_oof: list[np.ndarray],
    ht_nov: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    prob_list_te: list[np.ndarray] | None = None,
    max_ll_gap: float = 0.028,
    l2: float = 0.04,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Strictly inside-fold LL-filtered shrunk simplex probability ensemble (zero outer-val peeking, zero MCC tuning)."""
    mh = np.isfinite(ht_nov)
    n_nov = len(ht_nov)
    p_oof = np.zeros((n_nov, 3), dtype=np.float64)
    p_te = np.zeros((len(prob_list_te[0]), 3), dtype=np.float64) if prob_list_te is not None else None
    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        y_tr = ht_nov[tr].astype(int)
        lls = np.array([float(log_loss(y_tr, _norm_probs(p[tr]))) for p in prob_list_oof])
        best_ll = float(lls.min())
        keep = [i for i, v in enumerate(lls) if v <= best_ll + max_ll_gap]
        if len(keep) < min(4, len(prob_list_oof)):
            keep = np.argsort(lls)[: min(4, len(prob_list_oof))].tolist()
        w = _fit_prob_blend_weights([_norm_probs(prob_list_oof[i][tr]) for i in keep], y_tr, l2=l2)
        p_oof[va] = _norm_probs(sum(wi * _norm_probs(prob_list_oof[i][va]) for wi, i in zip(w, keep, strict=True)))
        if p_te is not None and prob_list_te is not None:
            p_te += _norm_probs(sum(wi * _norm_probs(prob_list_te[i]) for wi, i in zip(w, keep, strict=True))) / n_folds
    return p_oof, p_te


def main() -> None:
    data = load_canonical_data()
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]

    files = sorted(p for p in PREDS_DIR.glob("*.npz") if not p.name.startswith("ablate_"))
    models = {}
    for p in files:
        d = np.load(p)
        models[p.stem] = {
            "oof": d["oof_novel"].astype(np.float64),
            "test": d["test_pred"].astype(np.float64),
            "probs": d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None,
            "probs_te": d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None,
        }

    print(f"=== Single-Model Leaderboard ({len(models)} zero-leakage models) ===")
    rows = []
    for name, d in models.items():
        m = evaluate_novel_oof(d["oof"], data)
        rows.append({"model": name, **m})
    df = pd.DataFrame(rows).sort_values("MA_RAE")
    for _, r in df.iterrows():
        print(format_metrics_line(r["model"], r.to_dict()))

    names = df["model"].tolist()
    oof_raw = np.stack([models[n]["oof"] for n in names], axis=1)

    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]
    oof_tl = oof_raw.copy()
    for mi in range(len(names)):
        oof_tl[:, mi, 0] = _fit_tl1p_nested(oof_raw[:, mi, 0], y_nov[:, 0], fold_ids, lo_hlm, hi_hlm)

    # 1. Baseline Flat TL-1p + Adaptive
    ens_flat = np.zeros_like(y_nov, dtype=np.float64)
    for j in range(5):
        X_src = oof_tl[:, :, j] if j == 0 else oof_raw[:, :, j]
        use_simplex = j in (0, 1)
        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_nov[:, j])
            va_m = fold_ids == k
            w_sub, b = _fit_pos_l1_weights(
                X_src[tr_m], y_nov[tr_m, j], l2=0.02 if use_simplex else 0.015, use_intercept=not use_simplex, simplex=use_simplex
            )
            ens_flat[va_m, j] = X_src[va_m] @ w_sub + b
    m_flat = evaluate_novel_oof(ens_flat, data)

    # 2. Sparse_PerTarget + strict inside-fold TL-1p
    ens_sparse, _, w_acc = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds)
    m_sparse = evaluate_novel_oof(ens_sparse, data)

    print("\n=== Strictly Nested 7-Fold Ensembles ===")
    print(format_metrics_line(f"Flat TL-1p ({len(names)}m)", m_flat))
    print(format_metrics_line(f"Sparse_PerTarget + TL-1p ({len(names)}m)", m_sparse))

    # Track-2 evaluation: LL-weighted vs Family-Balanced + Bridge + Ordinal decoders
    prob_names = [n for n in names if models[n]["probs"] is not None]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)
    if prob_names:
        p_fam, _, bridge_oof, _, fams = build_family_balanced_probs(models, names, ens_sparse, ht_nov, fold_ids, n_folds)
        all_p = [models[n]["probs"] for n in prob_names] + [bridge_oof]
        ens_probs, _ = fit_sparse_ll_probs(all_p, ht_nov, fold_ids, n_folds, max_ll_gap=1.0, l2=0.0)
        ens_probs_sh, _ = fit_sparse_ll_probs(all_p, ht_nov, fold_ids, n_folds, max_ll_gap=0.028, l2=0.04)
        print(f"\n=== Track-2 hERG_Tier Strictly Nested ({len(prob_names)} clfs + Bridge across {len(fams)} families: {','.join(fams)}) ===")
        for label, probs_mat, pred in [
            ("LL-Weighted+Bridge Argmax", ens_probs, ens_probs.argmax(1)),
            ("LL-Weighted+Bridge BayesMCC", ens_probs, bayes_expected_mcc_decode(ens_probs)),
            ("SparseShrunkLL+Bridge Argmax", ens_probs_sh, ens_probs_sh.argmax(1)),
            ("SparseShrunkLL+Bridge BayesMCC", ens_probs_sh, bayes_expected_mcc_decode(ens_probs_sh)),
            ("SparseShrunkLL+Bridge PriorAdj(0.15)", ens_probs_sh, prior_adj_argmax_decode(ens_probs_sh, 0.15)),
            ("FamBalanced+Bridge Argmax", p_fam, p_fam.argmax(1)),
            ("FamBalanced+Bridge BayesMCC", p_fam, bayes_expected_mcc_decode(p_fam)),
            ("FamBalanced+Bridge OrdinalMedian", p_fam, ordinal_median_decode(p_fam)),
        ]:
            ll = float(log_loss(yt, _norm_probs(probs_mat[mh])))
            mcc = float(matthews_corrcoef(yt, pred[mh]))
            f1 = float(f1_score(yt, pred[mh], average="macro"))
            dist = np.round(100 * np.array([(pred[mh] == c).mean() for c in range(3)]), 1)
            print(f"  {label:36s}: LL={ll:.4f} | MCC={mcc:.4f} | MacroF1={f1:.4f} | OOF%={dist}")

    print("\n=== Top Mean Weights per Target (Sparse_PerTarget + TL-1p) ===")
    for j, col in enumerate(ALL_REG_TARGETS):
        top = np.argsort(-w_acc[:, j])[:6]
        s = ", ".join(f"{names[i]}={w_acc[i, j]:.2f}" for i in top if w_acc[i, j] >= 0.02)
        print(f"  {col:18s}: {s}")


if __name__ == "__main__":
    main()
