"""Build Clean 7-Fold `C2_UPGMA_d68_Full7F` Censoring Probabilities (`cache/c6a_upgma7f.npz`, shape=(7, 9298, 8)).

- Uses ONLY exact-clone-free `*_cf85_feats.npz` + RDKit 2D + `adme_domain` (+ v2 + 3D physics) + 15/15 Boltz-2 + 5/5 Chai-1
  (DROPPING proven-negative `gnina_scores` and `prolif_summary` scalars!).
- Fit strictly inside each of the 7 UPGMA d=0.68 training folds (`tr_idx_k`) to predict P(< LOQ), P(> ULOQ).
"""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np

from eval_utils import ALL_REG_TARGETS, CACHE_DIR
from feature_store import load_all_feature_blocks
from train_finetune_gnn import _cluster_inner_folds
from wave_f_utils import load_upgma7f_data

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma7f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)

    parts = [feats["rdkit_2d"], feats["adme_domain"]]
    for k in ("boltz2_scores_all", "chai1_scores_all"):
        if k in feats:
            parts.append(feats[k])
    for fn in (
        "oneadmet_mega_chemeleon_cf85_feats.npz",
        "ext_adme_chemeleon_cf85_feats.npz",
        "ext_adme_molformer_cf85_feats.npz",
        "ext_herg_central_cf85_feats.npz",
        "oneadmet_fp_mlp_cf85_feats.npz",
    ):
        p = CACHE_DIR / fn
        assert p.exists(), f"Missing {p} — run pretrain_ext_cf85.py first!"
        parts.append(np.load(p)["preds"].astype(np.float32))
    X_all = np.hstack(parts).astype(np.float32)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)

    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    n_all = len(data["all_ids"])
    eq_m, lt_m, gt_m = data["eq_mask"], data["lt_mask"], data["gt_mask"]

    specs = []
    for j in range(4):
        if lt_m[:, j].sum() >= 30:
            specs.append((j, "lt"))
        if gt_m[:, j].sum() >= 30:
            specs.append((j, "gt"))
    print(f"[c6a_upgma7f] X={X_all.shape}, n_folds={n_folds}, n_censor_tasks={len(specs)} ({specs})", flush=True)

    cluster_ids = np.array(splits["cluster_id"], dtype=np.int64)
    c6a = np.zeros((n_folds, n_all, len(specs)), dtype=np.float32)
    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        non_tr = np.ones(n_all, dtype=bool)
        non_tr[tr_idx] = False
        sub = _cluster_inner_folds(tr_idx, cluster_ids, n_sub=4, seed=420 + k)
        for ci, (j, kind) in enumerate(specs):
            obs_tr = eq_m[tr_idx, j] | lt_m[tr_idx, j] | gt_m[tr_idx, j]
            y_all_tr = (lt_m[tr_idx, j] if kind == "lt" else gt_m[tr_idx, j]).astype(np.int32)
            # 4-fold cluster-disjoint inner-CV OOF on tr_idx (ZERO in-sample censoring memorization!)
            oof_tr = np.zeros(len(tr_idx), dtype=np.float64)
            pred_non_tr = np.zeros(int(non_tr.sum()), dtype=np.float64)
            for s in range(4):
                in_tr = (sub != s) & obs_tr
                in_va = sub == s
                clf = lgb.LGBMClassifier(
                    n_estimators=220, learning_rate=0.04, num_leaves=23, min_child_samples=30,
                    subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=42 + 100 * s + 17 * k + ci, verbose=-1,
                )
                clf.fit(X_all[tr_idx[in_tr]], y_all_tr[in_tr])
                oof_tr[in_va] = clf.predict_proba(X_all[tr_idx[in_va]])[:, 1]
                pred_non_tr += clf.predict_proba(X_all[non_tr])[:, 1] / 4.0
            c6a[k, tr_idx, ci] = oof_tr.astype(np.float32)
            c6a[k, non_tr, ci] = pred_non_tr.astype(np.float32)

    out = CACHE_DIR / "c6a_upgma7f.npz"
    np.savez_compressed(out, c6a_fold=c6a, specs=np.array([f"{ALL_REG_TARGETS[j]}_{k}" for j, k in specs]))
    print(f"Saved {out.name} shape={c6a.shape} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
