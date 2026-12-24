"""Build Clean 5-Fold `C2_UPGMA_d68_Full5F` Censoring Probabilities (`cache/c6a_upgma5f.npz`, shape=(5, 9298, 14)).

Follows `verifier` Safeguard #2 exact rebuild DAG:
- Uses ONLY symmetric de-memorized `*_demem_feats.npz` (when available) + RDKit 2D + `adme_domain` + `adme_domain_v2`
  + 15/15 Boltz-2 + Chai-1 scores (ZERO memorized external leakage!).
- Fit strictly inside each of the 5 UPGMA d=0.68 training folds (`tr_idx_k`) to predict censoring probabilities
  P(< LOQ), P(> ULOQ) for HLM, MDCK, PPB, RPTEC across all 9,298 molecules.
"""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np

from eval_utils import ALL_REG_TARGETS, CACHE_DIR
from feature_store import load_all_feature_blocks
from upgma5f_utils import load_upgma5f_data

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.monotonic()
    data = load_upgma5f_data()
    feats = load_all_feature_blocks(data, include_oneadmet=False)

    parts = [feats["rdkit_2d"], feats["adme_domain"], feats["gnina_scores"], feats["prolif_summary"]]
    if "boltz2_scores_all" in feats:
        parts.append(feats["boltz2_scores_all"])
    if "chai1_scores_all" in feats:
        parts.append(feats["chai1_scores_all"])
    for fn in (
        "ext_adme_chemeleon_demem_feats.npz",
        "ext_adme_molformer_demem_feats.npz",
        "ext_adme_graphgps_demem_feats.npz",
        "ext_herg_central_demem_feats.npz",
        "oneadmet_chemeleon_demem_feats.npz",
        "oneadmet_fp_mlp_demem_feats.npz",
    ):
        p = CACHE_DIR / fn
        if p.exists():
            parts.append(np.load(p)["preds"].astype(np.float32))
    X_all = np.hstack(parts).astype(np.float32)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)

    splits = data["splits"]
    n_folds = splits["meta"]["n_folds"]
    n_all = len(data["all_ids"])
    eq_m, lt_m, gt_m = data["eq_mask"], data["lt_mask"], data["gt_mask"]

    # Targets with meaningful censoring: (col_idx, mask_type)
    specs = []
    for j in range(4):
        if lt_m[:, j].sum() >= 30:
            specs.append((j, "lt"))
        if gt_m[:, j].sum() >= 30:
            specs.append((j, "gt"))
    print(f"Building c6a_upgma5f: X={X_all.shape}, n_folds={n_folds}, n_censor_tasks={len(specs)} ({specs})", flush=True)

    c6a = np.zeros((n_folds, n_all, len(specs)), dtype=np.float32)
    for k in range(n_folds):
        tr_idx = np.array(splits["folds"][str(k)]["train_idx"], dtype=np.int64)
        for ci, (j, kind) in enumerate(specs):
            obs = eq_m[tr_idx, j] | lt_m[tr_idx, j] | gt_m[tr_idx, j]
            y_bin = (lt_m[tr_idx, j] if kind == "lt" else gt_m[tr_idx, j])[obs].astype(np.int32)
            clf = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.04, num_leaves=23, min_child_samples=30,
                subsample=0.8, colsample_bytree=0.45, n_jobs=16, random_state=42 + 17 * k + ci, verbose=-1,
            )
            clf.fit(X_all[tr_idx[obs]], y_bin)
            c6a[k, :, ci] = clf.predict_proba(X_all)[:, 1].astype(np.float32)
    out = CACHE_DIR / "c6a_upgma5f.npz"
    np.savez_compressed(out, c6a_fold=c6a, specs=np.array([f"{ALL_REG_TARGETS[j]}_{k}" for j, k in specs]))
    print(f"Saved {out.name} shape={c6a.shape} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
