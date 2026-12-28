"""Strictly nested 7-fold MoE architecture benchmark.

Compares on the same models (Restored Checkpoint #3, verified 0.66 / 0.44 LB baseline, plus Option A cf85 cross-check):
  1. Weighting strategy:
     - Checkpoint #3 control (`ckpt3_sparse_sh`, `ckpt3_full_ll`)
     - Simple positive simplex weights summing to 1 (`static`)
     - Positive simplex weights + automatic twin-model diversity penalty (`diversity`)
     - Molecule router using 5 basic molecule traits (`router` & `router_forced`)
  2. Layout:
     - 5-weight layout: 4 regression assays + 1 shared hERG weight (`5w`)
     - 7-weight layout: 4 regression assays + 3 direct hERG class weights (`7w_joint`, `7w_ovr`, `7w_vote`)
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from moe_blender import (
    compute_molecule_traits,
    evaluate_ckpt3_control,
    fit_moe_herg,
    fit_moe_regression,
    format_weight_table,
    load_canonical_data,
    load_ckpt3_pool,
    load_option_a_pool,
)

warnings.filterwarnings("ignore")


def run_benchmark(pool_name: str, models: list, data: dict, traits: dict) -> dict:
    print(f"\n{'=' * 95}")
    print(f"POOL: {pool_name} ({len(models)} models) — Strictly Nested 7-Fold Novel CV (N = 824)")
    print(f"{'=' * 95}")

    ctrl = evaluate_ckpt3_control(models, data, n_boot=500)
    c_sh = ctrl["ckpt3_sparse_sh"]
    c_ll = ctrl["ckpt3_full_ll"]
    print("\n--- 1. Track-1 Regression (4 targets: HLM, MDCK, PPB, RPTEC) ---")
    print(
        f"  {'Control: Ckpt3 Sparse_PerTarget':36s} | MA-RAE={c_sh['MA_RAE']:.4f} ± {c_sh['MA_RAE_se']:.4f} | "
        f"HLM={c_sh['HLM']:.4f} MDCK={c_sh['MDCK']:.4f} PPB={c_sh['PPB']:.4f} RPTEC={c_sh['RPTEC']:.4f}"
    )

    reg_results = {}
    for strat, prune, label in (
        ("static", None, "Static Simplex (inner-CV L2)"),
        ("static", 0.06, "Static Simplex (pruned 6%)"),
        ("diversity", None, "Diversity Penalty w^T R_+ w"),
        ("diversity", 0.06, "Diversity Penalty (pruned 6%)"),
        ("router", 0.06, "Molecule Router (5 traits, inner-CV)"),
        ("router_forced", 0.06, "Molecule Router (forced active)"),
    ):
        t0 = time.monotonic()
        r = fit_moe_regression(models, data, strategy=strat, traits=traits, prune_rel_gap=prune, n_boot=500)
        dt = time.monotonic() - t0
        reg_results[(strat, prune)] = r
        print(
            f"  {label:36s} | MA-RAE={r['MA_RAE']:.4f} ± {r['MA_RAE_se']:.4f} ({r['MA_RAE'] - c_sh['MA_RAE']:+.4f}) | "
            f"HLM={r['HLM']:.4f} MDCK={r['MDCK']:.4f} PPB={r['PPB']:.4f} RPTEC={r['RPTEC']:.4f} | {dt:.1f}s",
            flush=True,
        )

    print("\n--- 2. Track-2 hERG: 5-Weight vs 7-Weight Layouts x Weighting Strategies ---")
    print(
        f"  {'Control: Ckpt3 SparseShrunkLL (5w)':36s} | LL={c_sh['LL']:.4f} | "
        f"BayesMCC={c_sh['MCC']:.4f} ± {c_sh['MCC_se']:.4f} | ArgmaxMCC={c_sh['Argmax_MCC']:.4f} | F1={c_sh['MacroF1']:.4f}"
    )
    print(
        f"  {'Control: Ckpt3 Full LLBlend (5w)':36s} | LL={c_ll['LL']:.4f} | "
        f"BayesMCC={c_ll['MCC']:.4f} ± {c_ll['MCC_se']:.4f} | ArgmaxMCC={c_ll['Argmax_MCC']:.4f} | F1={c_ll['MacroF1']:.4f}"
    )

    herg_results = {}
    configs = [
        ("5w", "static", "5w Static Simplex (inner-CV L2)"),
        ("5w", "diversity", "5w Diversity Penalty w^T R_+ w"),
        ("5w", "router", "5w Molecule Router (5 traits)"),
        ("5w", "router_forced", "5w Molecule Router (forced active)"),
        ("7w_joint", "static", "7w Joint Prob Static"),
        ("7w_joint", "diversity", "7w Joint Prob Diversity"),
        ("7w_joint", "router", "7w Joint Prob Router"),
        ("7w_ovr", "static", "7w OvR Binary Static"),
        ("7w_ovr", "diversity", "7w OvR Binary Diversity"),
        ("7w_vote", "static", "7w Direct Class Voting Static"),
        ("7w_vote", "diversity", "7w Direct Class Voting Diversity"),
    ]
    for layout, strat, label in configs:
        t0 = time.monotonic()
        h = fit_moe_herg(models, data, layout=layout, strategy=strat, traits=traits, n_boot=500)
        dt = time.monotonic() - t0
        herg_results[(layout, strat)] = h
        print(
            f"  {label:36s} | LL={h['LL']:.4f} ({h['LL'] - c_sh['LL']:+.4f}) | "
            f"BayesMCC={h['MCC']:.4f} ± {h['MCC_se']:.4f} ({h['MCC'] - c_sh['MCC']:+.4f}) | "
            f"ArgmaxMCC={h['Argmax_MCC']:.4f} | F1={h['MacroF1']:.4f} | {dt:.1f}s"
        )

    print("\n--- 3. Explicit 5-Weight Table (Diversity Penalty Pruned) ---")
    print(format_weight_table(models, reg_results[("diversity", 0.06)]["weights"], herg_results[("5w", "diversity")], layout="5w"))

    print("\n--- 4. Explicit 7-Weight Table (Joint Prob Diversity) ---")
    print(format_weight_table(models, reg_results[("diversity", 0.06)]["weights"], herg_results[("7w_joint", "diversity")], layout="7w_joint"))

    return {"ctrl": ctrl, "reg": reg_results, "herg": herg_results}


def main() -> None:
    data = load_canonical_data()
    traits = compute_molecule_traits(data)
    ckpt3 = load_ckpt3_pool()
    opt_a = load_option_a_pool()

    run_benchmark("Restored Checkpoint #3 (LB 0.66 / 0.44)", ckpt3, data, traits)
    run_benchmark("CO-ADD + ChEMBL-37 cf85 Option A", opt_a, data, traits)


if __name__ == "__main__":
    main()
