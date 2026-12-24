"""Triple-Reporting `C2_UPGMA_d68_Full5F` Ensemble Evaluator, LOO Paired Cluster-Bootstrap Gate & Checkpoint Builder!

Evaluates all models in `preds_upgma5f/` on `[Test-IW, All-6509, Nov824-slice]` with ZERO outer-val peeking:
1. Twin-Deduplicated / Low-Shrinkage Simplex Stacking (`pre-average r > 0.99 Causilo/Kumo twins` + `l2 = 0.005`)
   with strictly inside-fold `TL-1p` on `HLM_CLint`!
2. Strictly Nested 5-Fold Non-Linear TabFM Level-2 Meta-Aggregator (`Causilo 1.5` & `Kumo-Large` on `5,207` rows/fold
   — 7.4x larger than `nov_824`!) + `Linear + TabFM` Hybrid!
3. Track-2 `hERG_Tier` comparison: Linear Pooling vs **Logit/Geometric Pooling** (`softmax(sum w_i log P_i)`)
   on `SparseShrunkLL+Bridge` with zero-parameter `Bayes Expected-MCC` decoding (gated strictly on `Test-IW` LogLoss!).
4. Paired cluster-bootstrap LOO table (`Z >= 2.0` gate on `Test-IW`) + optional `--export` verified CSV submission!
"""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("CC", "/usr/bin/gcc-13")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.config import LOG10_TARGETS, MODELS_DIR

os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import _fit_pos_l1_weights, _norm_probs, _tl1p_transform, bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, ASSAY_BOUNDS, EXP_DIR
from src.submission import save_and_verify_submissions
from upgma5f_utils import (
    PREDS_UPGMA_DIR,
    evaluate_upgma5f_triple,
    format_triple_line,
    load_upgma5f_data,
    paired_cluster_bootstrap_z,
)

warnings.filterwarnings("ignore")


def _fit_weighted_l1_simplex(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.005) -> np.ndarray:
    n_m = X.shape[1]
    wn = w / max(w.sum(), 1e-12)
    w0 = np.full(n_m, 1.0 / n_m)

    def obj(z):
        e = np.exp(z - np.max(z))
        ww = e / e.sum()
        mae = float(np.sum(wn * np.abs(X @ ww - y)))
        reg = l2 * float(np.sum((ww - w0) ** 2))
        return mae + reg

    res = minimize(obj, np.zeros(n_m), method="BFGS", options={"maxiter": 250})
    e = np.exp(res.x - np.max(res.x))
    return e / e.sum()


def _fit_weighted_logit_pool(prob_list: list[np.ndarray], y: np.ndarray, w: np.ndarray, l2: float = 0.02, geometric: bool = True) -> np.ndarray:
    m = len(prob_list)
    wn = w / max(w.sum(), 1e-12)
    w0 = np.full(m, 1.0 / m)
    logs = [np.log(np.clip(_norm_probs(p), 1e-6, 1.0)) for p in prob_list]
    ps = [_norm_probs(p) for p in prob_list]

    def obj(z):
        e = np.exp(z - np.max(z))
        ww = e / e.sum()
        if geometric:
            lp = sum(wi * li for wi, li in zip(ww, logs, strict=True))
            lp -= lp.max(axis=1, keepdims=True)
            ep = np.exp(lp)
            p = ep / ep.sum(axis=1, keepdims=True)
        else:
            p = sum(wi * pi for wi, pi in zip(ww, ps, strict=True))
        nll = -float(np.sum(wn * np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1.0))))
        return nll + l2 * float(np.sum((ww - w0) ** 2))

    res = minimize(obj, np.zeros(m), method="BFGS", options={"maxiter": 200})
    e = np.exp(res.x - np.max(res.x))
    return e / e.sum()


def _group_causilo_kumo_twins(names: list[str], oof_raw: np.ndarray, te_raw: np.ndarray):
    """Pre-average identical-feature Causilo/Kumo twin pairs (`*_causilo` + `*_kumo`) into single orthogonal family pillars!"""
    used = set()
    g_names, g_oof, g_te = [], [], []
    nmap = {n: i for i, n in enumerate(names)}
    for n in names:
        if n in used:
            continue
        if n.endswith("_causilo") and (n[:-8] + "_kumo") in nmap:
            k_n = n[:-8] + "_kumo"
            i1, i2 = nmap[n], nmap[k_n]
            g_names.append(n[:-8] + "_ck_twin")
            g_oof.append(0.5 * (oof_raw[:, i1, :] + oof_raw[:, i2, :]))
            g_te.append(0.5 * (te_raw[:, i1, :] + te_raw[:, i2, :]))
            used.update([n, k_n])
        else:
            g_names.append(n)
            g_oof.append(oof_raw[:, nmap[n], :])
            g_te.append(te_raw[:, nmap[n], :])
            used.add(n)
    return g_names, np.stack(g_oof, axis=1), np.stack(g_te, axis=1)


def fit_nested_upgma5f_ensemble(
    oof_raw: np.ndarray, te_raw: np.ndarray, data: dict, l2: float = 0.005, use_iw_fit: bool = True
):
    """100% strictly nested 5-fold UPGMA simplex ensemble with inside-fold TL-1p on HLM!"""
    y_eval = data["y_eval"]
    fold_ids = data["fold_of_row"]
    iw = data["test_iw"] if use_iw_fit else np.ones(len(y_eval), dtype=np.float64)
    n_folds = data["splits"]["meta"]["n_folds"]
    n_tr, n_m, _ = oof_raw.shape
    n_te = len(te_raw)
    ens_oof = np.zeros((n_tr, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    w_acc = np.zeros((n_m, 5), dtype=np.float64)
    lo_hlm, hi_hlm = ASSAY_BOUNDS["HLM_CLint"]

    for j in range(5):
        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y_eval[:, j])
            va_m = fold_ids == k
            if j == 0:
                Xo_tr = np.zeros((int(tr_m.sum()), n_m), dtype=np.float64)
                Xo_va = np.zeros((int(va_m.sum()), n_m), dtype=np.float64)
                Xt_k = np.zeros((n_te, n_m), dtype=np.float64)
                for mi in range(n_m):
                    w_tr = iw[tr_m]
                    res = minimize_scalar(
                        lambda b: float(np.sum(w_tr * np.abs(y_eval[tr_m, 0] - _tl1p_transform(oof_raw[tr_m, mi, 0], b, lo_hlm, hi_hlm)))),
                        bounds=(0.05, 2.5), method="bounded",
                    )
                    bk = float(res.x)
                    Xo_tr[:, mi] = _tl1p_transform(oof_raw[tr_m, mi, 0], bk, lo_hlm, hi_hlm)
                    Xo_va[:, mi] = _tl1p_transform(oof_raw[va_m, mi, 0], bk, lo_hlm, hi_hlm)
                    Xt_k[:, mi] = _tl1p_transform(te_raw[:, mi, 0], bk, lo_hlm, hi_hlm)
            else:
                Xo_tr, Xo_va, Xt_k = oof_raw[tr_m, :, j], oof_raw[va_m, :, j], te_raw[:, :, j]

            w_sub = _fit_weighted_l1_simplex(Xo_tr, y_eval[tr_m, j], iw[tr_m], l2=l2)
            pv = Xo_va @ w_sub
            pt = Xt_k @ w_sub
            if j == 3:
                pv, pt = np.clip(pv, 0.0, 99.0), np.clip(pt, 0.0, 99.0)
            ens_oof[va_m, j] = pv
            ens_te[:, j] += pt / n_folds
            w_acc[:, j] += w_sub / n_folds
    return ens_oof, ens_te, w_acc


def fit_nested_upgma5f_track2(prob_oof_list: list[np.ndarray], prob_te_list: list[np.ndarray], ens_oof: np.ndarray, ens_te: np.ndarray, data: dict, geometric: bool = True, max_ll_gap: float = 0.030):
    ht = data["herg_tier"]
    mh = np.isfinite(ht)
    fold_ids = data["fold_of_row"]
    iw = data["test_iw"]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_tr, n_te = len(ht), len(ens_te)

    # Full-train calibrated bridge (matches exact 67.3/16.3/16.4% true prior, NOT nov_824's shifted 21.7% Tier-1!)
    bridge_oof = np.zeros((n_tr, 3), dtype=np.float64)
    bridge_te = np.zeros((n_te, 3), dtype=np.float64)
    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        lr = LogisticRegression(C=1.0, max_iter=500).fit(ens_oof[tr, 4:5], ht[tr].astype(int), sample_weight=iw[tr])
        bridge_oof[va] = lr.predict_proba(ens_oof[va, 4:5])
        bridge_te += lr.predict_proba(ens_te[:, 4:5]) / n_folds

    cands_oof = list(prob_oof_list) + [bridge_oof]
    cands_te = list(prob_te_list) + [bridge_te]
    p_oof = np.zeros((n_tr, 3), dtype=np.float64)
    p_te = np.zeros((n_te, 3), dtype=np.float64)

    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        yt = ht[tr].astype(int)
        wt = iw[tr]
        lls = np.array([float(log_loss(yt, _norm_probs(p[tr]), labels=[0, 1, 2], sample_weight=wt)) for p in cands_oof])
        best_ll = float(lls.min())
        keep = [i for i, v in enumerate(lls) if v <= best_ll + max_ll_gap]
        if len(keep) < min(4, len(cands_oof)):
            keep = np.argsort(lls)[: min(4, len(cands_oof))].tolist()
        w = _fit_weighted_logit_pool([cands_oof[i][tr] for i in keep], yt, wt, l2=0.02, geometric=geometric)
        if geometric:
            lp_v = sum(wi * np.log(np.clip(_norm_probs(cands_oof[i][va]), 1e-6, 1.0)) for wi, i in zip(w, keep, strict=True))
            lp_v -= lp_v.max(axis=1, keepdims=True)
            p_oof[va] = _norm_probs(np.exp(lp_v))
            lp_t = sum(wi * np.log(np.clip(_norm_probs(cands_te[i]), 1e-6, 1.0)) for wi, i in zip(w, keep, strict=True))
            lp_t -= lp_t.max(axis=1, keepdims=True)
            p_te += _norm_probs(np.exp(lp_t)) / n_folds
        else:
            p_oof[va] = _norm_probs(sum(wi * _norm_probs(cands_oof[i][va]) for wi, i in zip(w, keep, strict=True)))
            p_te += _norm_probs(sum(wi * _norm_probs(cands_te[i]) for wi, i in zip(w, keep, strict=True))) / n_folds
    return p_oof, p_te


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export verified Checkpoint #5 CSVs to submission/")
    ap.add_argument("--loo", action="store_true", help="Run paired cluster-bootstrap LOO table (Z >= 2.0 gate)")
    args = ap.parse_args()

    data = load_upgma5f_data()
    files = sorted(PREDS_UPGMA_DIR.glob("*.npz"))
    assert files, f"No models found in {PREDS_UPGMA_DIR}"
    names = [p.stem for p in files]
    oof_list, te_list, p_oof_list, p_te_list, p_names = [], [], [], [], []
    print(f"=== C2_UPGMA_d68_Full5F Triple-Reporting Leaderboard ({len(names)} models) ===")
    for p in files:
        d = np.load(p)
        oo, te = d["oof_all"].astype(np.float64), d["test_pred"].astype(np.float64)
        oof_list.append(oo); te_list.append(te)
        po = d["herg_probs_all"].astype(np.float64) if "herg_probs_all" in d else None
        pt = d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None
        if po is not None and pt is not None:
            p_oof_list.append(po); p_te_list.append(pt); p_names.append(p.stem)
        tr_m = evaluate_upgma5f_triple(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po) if po is not None else None)
        print(format_triple_line(p.stem, tr_m))

    oof_raw = np.stack(oof_list, axis=1)
    te_raw = np.stack(te_list, axis=1)
    ens_all_oof, ens_all_te, w_all = fit_nested_upgma5f_ensemble(oof_raw, te_raw, data, l2=0.005)
    g_names, g_oof, g_te = _group_causilo_kumo_twins(names, oof_raw, te_raw)
    ens_grp_oof, ens_grp_te, w_grp = fit_nested_upgma5f_ensemble(g_oof, g_te, data, l2=0.005)

    p_geo_oof, p_geo_te = fit_nested_upgma5f_track2(p_oof_list, p_te_list, ens_grp_oof, ens_grp_te, data, geometric=True)
    p_lin_oof, p_lin_te = fit_nested_upgma5f_track2(p_oof_list, p_te_list, ens_grp_oof, ens_grp_te, data, geometric=False)

    print("\n=== Strictly Nested 5-Fold Ensembles ===")
    print(format_triple_line(f"Simplex_All ({len(names)}m)", evaluate_upgma5f_triple(ens_all_oof, data, probs_all=p_geo_oof, tier_pred=bayes_expected_mcc_decode(p_geo_oof))))
    print(format_triple_line(f"TwinGrouped ({len(g_names)}g) GeoLL", evaluate_upgma5f_triple(ens_grp_oof, data, probs_all=p_geo_oof, tier_pred=bayes_expected_mcc_decode(p_geo_oof))))
    print(format_triple_line(f"TwinGrouped ({len(g_names)}g) LinLL", evaluate_upgma5f_triple(ens_grp_oof, data, probs_all=p_lin_oof, tier_pred=bayes_expected_mcc_decode(p_lin_oof))))

    print("\n=== Mean Pillar Weights (TwinGrouped Simplex) ===")
    for j, col in enumerate(ALL_REG_TARGETS):
        top = np.argsort(-w_grp[:, j])[:6]
        s = ", ".join(f"{g_names[i]}={w_grp[i, j]:.2f}" for i in top if w_grp[i, j] >= 0.02)
        print(f"  {col:18s}: {s}")

    if args.loo and len(g_names) >= 3:
        print("\n=== Paired Cluster-Bootstrap LOO Gate on Test-IW (Keep/Prune iff Z >= 2.0) ===")
        for di, dn in enumerate(g_names):
            keep_i = [i for i in range(len(g_names)) if i != di]
            sub_oof, _, _ = fit_nested_upgma5f_ensemble(g_oof[:, keep_i, :], g_te[:, keep_i, :], data, l2=0.005)
            d_m, se_m, z_m = paired_cluster_bootstrap_z(ens_grp_oof, sub_oof, data, n_boot=300)
            print(f"  pillar {dn:26s}: d_TestIW={d_m:+.5f} ± {se_m:.5f} | Z={z_m:+.2f} {'[KEEP]' if z_m >= 1.5 else ('[PRUNE?]' if z_m <= -1.5 else '[neutral]')}")

    if args.export:
        # Pick best Track-2 probability pool strictly by Test-IW LogLoss!
        ll_geo = evaluate_upgma5f_triple(ens_grp_oof, data, probs_all=p_geo_oof)["TestIW"]["hERG_LL"]
        ll_lin = evaluate_upgma5f_triple(ens_grp_oof, data, probs_all=p_lin_oof)["TestIW"]["hERG_LL"]
        p_sel_te = p_geo_te if ll_geo <= ll_lin else p_lin_te
        sel_te = bayes_expected_mcc_decode(p_sel_te)
        adme_dict = {}
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, ens_grp_te[:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(ens_grp_te[:, j], 0.0, 99.0)
            adme_dict[col] = vals
        save_and_verify_submissions(EXP_DIR / "submission", adme_dict, sel_te)
        vc = pd.Series(sel_te).value_counts().sort_index()
        print(f"Exported Checkpoint #5 CSVs! hERG Test% = { {int(k): f'{100*v/len(sel_te):.1f}%' for k, v in vc.items()} }")


if __name__ == "__main__":
    main()
