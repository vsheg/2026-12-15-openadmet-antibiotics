"""Strict zero-leakage per-fold C6a censoring probability features (+14 dims per outer fold).

Anti-leakage guarantee:
For EACH outer fold k in 0..6:
  - Builds a 5-subfold cluster-disjoint CV strictly inside tr_idx_k (using splits['cluster_id']).
  - Produces strictly out-of-cluster probabilities for tr_idx_k (ZERO in-sample overfit, ZERO outer val_idx_k leakage!).
  - Fits full tr_idx_k LightGBM binary classifier -> predicts val_idx_k and test_idx.
  - Saves cache/c6a_per_fold.npz with shapes:
      c6a_fold: (7, 9298, 14) float32 where slice [k] is strictly valid for outer fold k!
"""

from __future__ import annotations

import time
from collections import defaultdict

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from eval_utils import ALL_REG_TARGETS, CACHE_DIR, load_canonical_data
from feature_store import load_all_feature_blocks


def _cluster_subfolds(tr_idx: np.ndarray, cluster_ids: np.ndarray, n_sub: int = 5, seed: int = 42) -> np.ndarray:
    """Assign each position in tr_idx to a cluster-disjoint subfold 0..n_sub-1."""
    by_cl: dict[int, list[int]] = defaultdict(list)
    for pos, row_i in enumerate(tr_idx):
        by_cl[int(cluster_ids[row_i])].append(pos)
    rng = np.random.default_rng(seed)
    groups = list(by_cl.values())
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), float(rng.random())))
    sizes = [0] * n_sub
    sub = np.zeros(len(tr_idx), dtype=np.int64)
    for gi in order:
        b = int(np.argmin(sizes))
        for p in groups[gi]:
            sub[p] = b
        sizes[b] += len(groups[gi])
    return sub


def main() -> None:
    t0 = time.monotonic()
    data = load_canonical_data()
    feats = load_all_feature_blocks(data, include_oneadmet=True)
    n_tr = len(data["train_ids"])
    n_all = len(data["all_ids"])
    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)

    # Compact high-signal tabular feature matrix for fast, strong LightGBM censoring classifiers
    parts = [
        feats["rdkit_2d"],
        feats["gnina_scores"],
        feats["drugclip_sims"],
        feats["sand_sims"],
        feats["prolif_summary"],
        feats["u2_dock_shifts"],
        feats["fp_maccs"],
    ]
    for k in ("oa_chemeleon_preds", "oa_fp_mlp_preds"):
        if k in feats:
            parts.append(feats[k])
    X_all = np.hstack(parts).astype(np.float32)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)
    print(f"C6a feature matrix: {X_all.shape}", flush=True)

    # Identify active censoring tails (>=25 positives across train)
    tails: list[tuple[int, str, np.ndarray]] = []
    for j, col in enumerate(ALL_REG_TARGETS[:4]):
        any_obs = data["eq_mask"][:, j] | data["lt_mask"][:, j] | data["gt_mask"][:, j]
        if data["lt_mask"][:, j].sum() >= 25:
            tails.append((j, f"{col}_lt", data["lt_mask"][:, j], any_obs))
        if data["gt_mask"][:, j].sum() >= 25:
            tails.append((j, f"{col}_gt", data["gt_mask"][:, j], any_obs))
    n_tails = len(tails)
    print(f"Active censoring tails ({n_tails}): {[t[1] for t in tails]}", flush=True)

    c6a_fold = np.zeros((n_folds, n_all, n_tails * 2), dtype=np.float32)
    oof_probs_nov = np.full((n_tr, n_tails), np.nan, dtype=np.float32)

    params = dict(
        objective="binary",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=12,
        verbose=-1,
    )

    for k in range(n_folds):
        tk = time.monotonic()
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        va_idx = np.array(splits["folds"][str(k)]["val_idx"], dtype=np.int64)
        te_idx = np.arange(n_tr, n_all, dtype=np.int64)
        sub = _cluster_subfolds(tr_idx, cluster_ids, n_sub=5, seed=100 + k)

        for ti, (j, tname, pos_m, obs_m) in enumerate(tails):
            # Inner 5-subfold cluster-disjoint OOF strictly inside tr_idx
            p_tr_oof = np.zeros(len(tr_idx), dtype=np.float32)
            y_tr_all = pos_m[tr_idx].astype(np.int32)
            obs_tr_all = obs_m[tr_idx]
            for s in range(5):
                fit_m = (sub != s) & obs_tr_all
                val_m = sub == s
                clf = lgb.LGBMClassifier(**params, random_state=42 + 10 * k + s)
                clf.fit(X_all[tr_idx[fit_m]], y_tr_all[fit_m])
                p_tr_oof[val_m] = clf.predict_proba(X_all[tr_idx[val_m]])[:, 1]

            # Full outer train fit -> predict va_idx and te_idx
            clf_full = lgb.LGBMClassifier(**params, random_state=42 + k)
            clf_full.fit(X_all[tr_idx[obs_tr_all]], y_tr_all[obs_tr_all])
            p_va = clf_full.predict_proba(X_all[va_idx])[:, 1].astype(np.float32)
            p_te = clf_full.predict_proba(X_all[te_idx])[:, 1].astype(np.float32)

            oof_probs_nov[va_idx, ti] = p_va
            for idx_arr, p_arr in ((tr_idx, p_tr_oof), (va_idx, p_va), (te_idx, p_te)):
                pc = np.clip(p_arr, 1e-4, 1.0 - 1e-4)
                c6a_fold[k, idx_arr, 2 * ti] = pc
                c6a_fold[k, idx_arr, 2 * ti + 1] = np.log(pc / (1.0 - pc))

        print(f"  Fold {k}/{n_folds-1} C6a complete in {time.monotonic()-tk:.1f}s", flush=True)

    # Audit pure-novel AUROC
    nov_idx = data["novel_idx"]
    print("\nPure-novel 824 C6a tail AUROCs:")
    for ti, (_, tname, pos_m, obs_m) in enumerate(tails):
        m = obs_m[nov_idx]
        yt = pos_m[nov_idx][m].astype(int)
        yp = oof_probs_nov[nov_idx, ti][m]
        auc = roc_auc_score(yt, yp) if len(np.unique(yt)) == 2 else float("nan")
        print(f"  {tname:26s}: AUROC={auc:.4f} (pos={yt.sum()}/{len(yt)})")

    out_path = CACHE_DIR / "c6a_per_fold.npz"
    np.savez_compressed(out_path, c6a_fold=c6a_fold, tail_names=np.array([t[1] for t in tails]))
    print(f"Saved {out_path} {c6a_fold.shape} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
