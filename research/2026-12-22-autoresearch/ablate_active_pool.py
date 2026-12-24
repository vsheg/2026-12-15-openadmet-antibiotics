"""Strict Nested 7-Fold Leave-One-Model-Out (LOO) & Leave-One-Family-Out (LOFO) Ablation on Active Pool.

Identifies models that genuinely improve Track-1 MA-RAE or Track-2 hERG_Tier MCC/LogLoss vs dead weight to retire.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import (
    _norm_probs,
    bayes_expected_mcc_decode,
    fit_sparse_ll_probs,
    fit_sparse_pertarget_ensemble,
)
from eval_utils import (
    ALL_REG_TARGETS,
    PREDS_DIR,
    evaluate_novel_oof,
    load_canonical_data,
)

warnings.filterwarnings("ignore", category=UserWarning)


def _eval_subset(sub_names: list[str], oof_raw_map: dict, y_nov: np.ndarray, fold_ids: np.ndarray, data: dict) -> dict:
    n_folds = data["splits"]["meta"]["n_folds"]
    oof_raw = np.stack([oof_raw_map[n] for n in sub_names], axis=1)
    ens, _, _ = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds)
    return evaluate_novel_oof(ens, data, n_boot=100)


def main() -> None:
    data = load_canonical_data()
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]

    files = sorted(p for p in PREDS_DIR.glob("*.npz") if not p.name.startswith("ablate_"))
    names = [p.stem for p in files]
    oof_raw_map, prob_map = {}, {}
    for p in files:
        d = np.load(p)
        oof_raw_map[p.stem] = d["oof_novel"].astype(np.float64)
        if "herg_probs_novel" in d:
            prob_map[p.stem] = d["herg_probs_novel"].astype(np.float64)

    base = _eval_subset(names, oof_raw_map, y_nov, fold_ids, data)
    print(f"Baseline Active Pool Sparse_PerTarget+TL1p ({len(names)} models): MA-RAE={base['MA_RAE']:.5f} "
          f"(HLM={base['HLM_CLint']:.4f} MDCK={base['MDCK-MDR1_Papp']:.4f} PPB={base['PPB_fu']:.4f} RPTEC={base['RPTEC_Cytotoxicity']:.4f} hERG={base['hERG_Inhibition']:.4f})")

    # Leave-One-Model-Out ablation directly on Sparse_PerTarget + Inside-Fold TL-1p
    rows = []
    for drop_m in names:
        sub = [n for n in names if n != drop_m]
        m = _eval_subset(sub, oof_raw_map, y_nov, fold_ids, data)
        rows.append({
            "dropped_model": drop_m,
            "d_MA_RAE": m["MA_RAE"] - base["MA_RAE"],  # >0 means model HELPS; <0 means dropping IMPROVES!
            "d_HLM": m["HLM_CLint"] - base["HLM_CLint"],
            "d_MDCK": m["MDCK-MDR1_Papp"] - base["MDCK-MDR1_Papp"],
            "d_PPB": m["PPB_fu"] - base["PPB_fu"],
            "d_RPTEC": m["RPTEC_Cytotoxicity"] - base["RPTEC_Cytotoxicity"],
            "d_hERG": m["hERG_Inhibition"] - base["hERG_Inhibition"],
            "has_clf": drop_m in prob_map,
        })
    df = pd.DataFrame(rows).sort_values("d_MA_RAE", ascending=False)
    print("\n=== Leave-One-Model-Out Ablation (+d_MA_RAE = HELPS Sparse_PerTarget, -d_MA_RAE = HURTS) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    # Track-2 Clf LOO (SparseShrunkLL + BayesMCC)
    pnames = sorted(prob_map.keys())
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    def _eval_clf(p_sub):
        ep, _ = fit_sparse_ll_probs([prob_map[n] for n in p_sub], ht_nov, fold_ids, n_folds, max_ll_gap=0.028, l2=0.04)
        ll = float(log_loss(yt, _norm_probs(ep[mh])))
        mcc = float(matthews_corrcoef(yt, bayes_expected_mcc_decode(ep[mh])))
        return ll, mcc

    base_ll, base_mcc = _eval_clf(pnames)
    print(f"\n=== Track-2 Classifier LOO ({len(pnames)} clfs | Base SparseShrunkLL={base_ll:.5f}, BayesMCC={base_mcc:.4f}) ===")
    for dm in pnames:
        ll, mcc = _eval_clf([n for n in pnames if n != dm])
        print(f"  drop {dm:26s}: d_LL={ll - base_ll:+.5f} (+helps) | d_MCC={mcc - base_mcc:+.4f} (-helps)")


if __name__ == "__main__":
    main()
