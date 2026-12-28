"""Final Mixture of Experts (MoE) Metamodel Verification & Submission Export (Frozen Legs Only).

Exports the winning 5-weight MoE metamodel on the EXACT 16 frozen Restored Checkpoint #3 legs
(verified 0.66 / 0.44 public LB anchor — zero base-leg changes, zero outer-val peeking):

  - Explicit 5-weight layout: [HLM, MDCK, PPB, RPTEC, hERG]
    * 14 General models (active across their available slots)
    * 3 1-Weight Specialist Experts (locked to 1 active weight, 0 everywhere else):
        1. `causilo_mega`      -> [0, 0, 0, 1, 0] (RPTEC specialist, #1 RPTEC leg at 0.8598)
        2. `kernel_rbf_mm_svr` -> [1, 0, 0, 0, 0] (HLM specialist, orthogonal kernel leg)
        3. `herg_reg_bridge`   -> [0, 0, 0, 0, 1] (nested continuous hERG_Inhibition logistic bridge)
  - Track 1 (Regression): Inside-fold TL-1p on HLM + positive simplex weights (inner-CV L2) + inner-CV shrunk 2-param affine.
  - Track 2 (hERG):       5-weight linear probability blend with automatic Hybrid(Corr + BrierCov) diversity penalty
                          (lambda chosen strictly via inner 6-fold CV) + zero-parameter Bayes Expected-MCC decoding.

Also reports the exact same MoE metamodel on the 16 frozen Option A (`cf85`) legs for cross-pool confirmation.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from moe_blender import (
    AUTORESEARCH_DIR,
    EXP_DIR,
    evaluate_ckpt3_control,
    format_weight_table,
    load_canonical_data,
    load_ckpt3_pool,
    load_option_a_pool,
)
from eval_utils import TRACK1_TARGETS
from src.config import LOG10_TARGETS
from src.submission import save_and_verify_submissions
from tune_moe_round3 import (
    apply_specialist_1w_masks,
    eval_herg_round3,
    eval_reg_round3,
    paired_win_rate_mcc,
    paired_win_rate_reg,
)

warnings.filterwarnings("ignore")

SUB_DIR = EXP_DIR / "submission"


def evaluate_and_print(pool_label: str, base_models: list, data: dict, n_boot: int = 2000) -> tuple[dict, dict, list]:
    print(f"\n{'=' * 100}")
    print(f"FINAL MoE METAMODEL VERIFICATION — {pool_label} ({len(base_models)} Frozen Legs, {n_boot} Bootstraps)")
    print(f"{'=' * 100}")

    ctrl = evaluate_ckpt3_control(base_models, data, n_boot=n_boot)["ckpt3_sparse_sh"]
    spec_models = apply_specialist_1w_masks(base_models)

    reg = eval_reg_round3(spec_models, data, mode="l2_affine_spec1w", n_boot=n_boot)
    herg = eval_herg_round3(spec_models, data, mode="5w_hybrid_spec1w", n_boot=n_boot)

    wr_reg = paired_win_rate_reg(reg["ens_oof"], ctrl["ens_oof"], data, n_boot=n_boot)
    wr_mcc = paired_win_rate_mcc(herg["sel_oof"], ctrl["sel_oof"], data, n_boot=n_boot)

    print(
        f"  Control (Ckpt3 Blender)  | MA-RAE={ctrl['MA_RAE']:.4f} ± {ctrl['MA_RAE_se']:.4f} "
        f"(HLM={ctrl['HLM']:.4f} MDCK={ctrl['MDCK']:.4f} PPB={ctrl['PPB']:.4f} RPTEC={ctrl['RPTEC']:.4f}) | "
        f"LL={ctrl['LL']:.4f} MCC={ctrl['MCC']:.4f} ± {ctrl['MCC_se']:.4f} ArgMCC={ctrl['Argmax_MCC']:.4f} F1={ctrl['MacroF1']:.4f}"
    )
    print(
        f"  MoE 5-Weight Metamodel   | MA-RAE={reg['MA_RAE']:.4f} ± {reg['MA_RAE_se']:.4f} ({reg['MA_RAE'] - ctrl['MA_RAE']:+.4f}, Win={wr_reg:.1f}%) "
        f"(HLM={reg['HLM']:.4f} MDCK={reg['MDCK']:.4f} PPB={reg['PPB']:.4f} RPTEC={reg['RPTEC']:.4f}) | "
        f"LL={herg['LL']:.4f} MCC={herg['MCC']:.4f} ± {herg['MCC_se']:.4f} ({herg['MCC'] - ctrl['MCC']:+.4f}, Win={wr_mcc:.1f}%) "
        f"ArgMCC={herg['Argmax_MCC']:.4f} F1={herg['MacroF1']:.4f}"
    )

    nov_idx = data["novel_idx"]
    ht_nov = data["herg_tier"][nov_idx]
    mh = np.isfinite(ht_nov)
    print("\n  Confusion Matrix on nov_824 (rows=true, cols=pred):")
    print(confusion_matrix(ht_nov[mh].astype(int), herg["sel_oof"][mh]))

    print("\n  Explicit 5-Weight Table (14 General Models + 3 1-Weight Experts):")
    print(format_weight_table(spec_models, reg["weights"], herg, layout="5w"))

    no_reg_t1 = reg["MA_RAE"] <= ctrl["MA_RAE"] + 1e-6
    no_reg_t2 = herg["MCC"] >= ctrl["MCC"] - 1e-6
    print(f"\n  [Non-Regression Gate] T1={no_reg_t1} | T2={no_reg_t2} | PASS={no_reg_t1 and no_reg_t2}")
    return reg, herg, spec_models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--pool", choices=["ckpt3", "option_a"], default="ckpt3")
    args = ap.parse_args()

    data = load_canonical_data()
    reg_c3, herg_c3, _ = evaluate_and_print("Restored Checkpoint #3 (LB 0.66 / 0.44)", load_ckpt3_pool(), data, n_boot=2000)
    reg_oa, herg_oa, _ = evaluate_and_print("CO-ADD + ChEMBL-37 cf85 Option A", load_option_a_pool(), data, n_boot=2000)

    if args.export:
        reg_sel, herg_sel = (reg_c3, herg_c3) if args.pool == "ckpt3" else (reg_oa, herg_oa)
        print(f"\n=== Exporting Submission CSVs from pool={args.pool} -> {SUB_DIR} ===")
        adme_dict = {}
        for j, col in enumerate(TRACK1_TARGETS):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, reg_sel["ens_te"][:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(reg_sel["ens_te"][:, j], 0.0, 99.0)
            adme_dict[col] = vals
            print(f"  Test {col:20s} (linear): min={vals.min():.4f}, med={np.median(vals):.4f}, max={vals.max():.4f}")

        herg_out = herg_sel["sel_te"].astype(np.int64)
        save_and_verify_submissions(SUB_DIR, adme_dict, herg_out)

        vc = pd.Series(herg_out).value_counts().sort_index()
        print(f"  Final herg.csv counts: { {int(k): f'{int(v)} ({100*v/len(herg_out):.1f}%)' for k, v in vc.items()} }")

        c3_adme_p = AUTORESEARCH_DIR / "submission" / "adme_rptec.csv"
        c3_herg_p = AUTORESEARCH_DIR / "submission" / "herg.csv"
        if c3_adme_p.exists() and c3_herg_p.exists():
            c3_a = pd.read_csv(c3_adme_p)
            c3_h = pd.read_csv(c3_herg_p)["hERG_Tier"].to_numpy(dtype=np.int64)
            corrs = []
            for col in TRACK1_TARGETS:
                r = float(np.corrcoef(c3_a[col].to_numpy(), adme_dict[col])[0, 1])
                corrs.append(f"{col}={r:.4f}")
            agree = 100.0 * float((c3_h == herg_out).mean())
            print(f"  Vs Restored Ckpt #3 (0.66 / 0.44 LB): Reg Pearson r ({', '.join(corrs)}) | hERG agreement = {agree:.2f}%")


if __name__ == "__main__":
    main()
