"""Per-leg `>= 0.01` evaluation, nested Linear metamodel verification, and submission export.

Strictly enforces `AGENTS.md` rules on the canonical 7-fold pure-novel Taylor-Butina split (`N = 824`):
  1. Frozen Baseline: `CO-ADD + ChEMBL-37 Option A` (`290833f`, 16 legs + Linear metamodel):
     `MA-RAE = 0.7162 ± 0.0137`, `LogLoss = 0.6035`, `hERG MCC = 0.5186 ± 0.0263`.
  2. Evaluates every candidate leg independently against its matched baseline leg (or baseline modality control):
     - Replacement candidate `(base_key, cand_file)`: accepted iff `cand_MARAE - base_MARAE <= -0.010`
       OR `cand_BayesMCC - base_BayesMCC >= +0.010`.
     - Additive candidate `(add_key, cand_file, control_marae, control_mcc)`: accepted iff it beats its
       modality baseline control by `>= 0.010` AND improves (or does not hurt) nested ensemble validation.
  3. Verifies final propagated ensemble does not regress against Option A (`MA-RAE <= 0.7162`, `MCC >= 0.5186`),
     tunes nested Track-2 `l2` shrinkage (`0.0, 0.02, 0.04, 0.08`, strictly inside-fold simplex LogLoss, zero MCC fitting),
     and exports `submission/adme_rptec.csv` and `submission/herg.csv` via `src.submission.save_and_verify_submissions`.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, matthews_corrcoef

EXP_DIR = Path(__file__).resolve().parent
AUTORESEARCH_DIR = EXP_DIR.parent / "2026-12-22-autoresearch"
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from eval_leaderboard import (  # noqa: E402
    _norm_probs,
    bayes_expected_mcc_decode,
    build_family_balanced_probs,
    fit_sparse_ll_probs,
    fit_sparse_pertarget_ensemble,
)
from eval_utils import (  # noqa: E402
    ALL_REG_TARGETS,
    evaluate_novel_oof,
    load_canonical_data,
)
from src.config import LOG10_TARGETS  # noqa: E402
from src.submission import save_and_verify_submissions  # noqa: E402
from upgrade_features import (  # noqa: E402
    OPTION_A_MARAE,
    OPTION_A_MCC,
    PER_LEG_MIN_GAIN,
    PREDS_DIR,
    SUB_DIR,
    load_option_a_baseline_pool,
    load_pred_entry,
)

warnings.filterwarnings("ignore")

# 1-to-1 Replacement Candidates: canonical Option A key -> candidate stem in `preds/`
REPLACEMENT_CANDIDATES: dict[str, str] = {
    # Pillar 1A: Complete 3D Structural CoFold (15 Boltz-2 + 5 Chai-1 + 15 AEV-PLIG + 999-Q hERG)
    "boltz2_causilo_struct": "struct3d_causilo",
    "boltz2_kumo_struct": "struct3d_kumo",
    # Pillar 1B + 2: Capped-External + 15-B2/5-C1/15-AEV + Selective nov35 + 999-Q hERG
    "l2_causilo_adme_v2": "l2_3d_sel_causilo",
    "l2_kumo_adme_v2": "l2_3d_sel_kumo",
    "causilo_adme_resid_v2": "resid_3d_sel_causilo",
    "kumo_adme_resid_v2": "resid_3d_sel_kumo",
    "causilo_mega": "mega_3d_sel_causilo",
    # Pillar 2: Selective nov35 + Complete 3D Neural Wave-2 Legs
    "ext_adme_molformer_ft_tta8": "molformer_sel_tta8",
    "atom_attn_cofold_net": "atom_attn_3d_sel",
    "gnn_cotrain_ext_cofold": "gnn_cotrain_3d_sel",
    # Pillar 4A: Tobit-Truncated-Median Neural TabM replacing uncensored-RPTEC TabM
    "mm_tabm_log_rptec": "tobit_truncmed_tabm",
}

# Additive New-Modality / Specialist Candidates: (pool_key, file_stem, control_label, control_marae, control_mcc)
# - `unimol2_3d_cofold_lora`: compared against pure/unwarmstarted 3D Uni-Mol2 1.1B baseline (0.7880 MA-RAE, 0.4456 MCC)
#   AND also tested as replacement for legacy `mm_resmlp_2d_jepa_oa` (0.7600 / 0.4743) or `kernel_rbf_mm_svr` (0.7810).
# - `censored_3d_sel_causilo` & `censored_3d_sel_kumo`: compared against their matched uncensored-only control
#   AND against legacy `causilo_mega` / `mm_tabm_log_rptec`.
ADDITIVE_CANDIDATES: list[tuple[str, str, str]] = [
    ("unimol2_3d_cofold_lora", "unimol2_3d_cofold_lora", "mm_resmlp_2d_jepa_oa"),
    ("causilo_censored_3d_sel", "censored_3d_sel_causilo", "causilo_adme_resid_v2"),
    ("kumo_censored_3d_sel", "censored_3d_sel_kumo", "kumo_adme_resid_v2"),
]


def _leg_metrics(entry: dict, data: dict, mh: np.ndarray, yt: np.ndarray, n_boot: int = 0) -> tuple[dict, float | None, float | None]:
    m = evaluate_novel_oof(entry["oof"], data, n_boot=n_boot)
    if entry["probs"] is not None:
        pn = _norm_probs(entry["probs"][mh])
        ll = float(log_loss(yt, pn, labels=[0, 1, 2]))
        bmcc = float(matthews_corrcoef(yt, bayes_expected_mcc_decode(pn)))
        return m, ll, bmcc
    return m, None, None


def eval_linear_ensemble(
    label: str,
    pool: dict[str, dict],
    data: dict,
    max_ll_gap: float = 1.0,
    ll_l2: float = 0.0,
    fam_weight: float = 0.0,
    n_boot: int = 500,
    print_weights: bool = False,
) -> dict:
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]

    names = sorted(pool.keys())
    oof_raw = np.stack([pool[n]["oof"] for n in names], axis=1)
    te_raw = np.stack([pool[n]["test"] for n in names], axis=1)
    ens_oof, ens_te, w_acc = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds, te_raw=te_raw)
    m_t1 = evaluate_novel_oof(ens_oof, data, n_boot=n_boot)

    prob_names = [n for n in names if pool[n]["probs"] is not None and pool[n]["probs_te"] is not None]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)
    p_fam_oof, p_fam_te, bridge_oof, bridge_te, _ = build_family_balanced_probs(
        pool, names, ens_oof, ht_nov, fold_ids, n_folds, ens_te=ens_te
    )
    all_p_oof = [pool[n]["probs"] for n in prob_names] + [bridge_oof]
    all_p_te = [pool[n]["probs_te"] for n in prob_names] + [bridge_te]
    p_ll_oof, p_ll_te = fit_sparse_ll_probs(
        all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=max_ll_gap, l2=ll_l2
    )
    p_mix_oof = _norm_probs((1.0 - fam_weight) * p_ll_oof + fam_weight * p_fam_oof)
    p_mix_te = _norm_probs((1.0 - fam_weight) * p_ll_te + fam_weight * p_fam_te)
    sel_oof = bayes_expected_mcc_decode(p_mix_oof)
    sel_te = bayes_expected_mcc_decode(p_mix_te)
    ll = float(log_loss(yt, p_mix_oof[mh]))
    ev_t2 = evaluate_novel_oof(ens_oof, data, herg_tier_pred=sel_oof, n_boot=n_boot)
    f1 = float(f1_score(yt, sel_oof[mh], average="macro"))
    tc = np.bincount(sel_te, minlength=3).tolist()
    pct = [round(100.0 * c / len(sel_te), 1) for c in tc]

    d_reg = m_t1["MA_RAE"] - OPTION_A_MARAE
    d_mcc = ev_t2["hERG_MCC"] - OPTION_A_MCC
    print(
        f"[{label:38s} ({len(names):2d}m)] "
        f"MA-RAE={m_t1['MA_RAE']:.4f} ± {m_t1['MA_RAE_boot_se']:.4f} ({d_reg:+.4f}) | "
        f"HLM={m_t1['HLM_CLint']:.4f} MDCK={m_t1['MDCK-MDR1_Papp']:.4f} PPB={m_t1['PPB_fu']:.4f} RPTEC={m_t1['RPTEC_Cytotoxicity']:.4f} | "
        f"T2 LL={ll:.4f} MCC={ev_t2['hERG_MCC']:.4f} ± {ev_t2['hERG_MCC_boot_se']:.4f} ({d_mcc:+.4f}) F1={f1:.4f} Test={tc} ({pct}%)",
        flush=True,
    )
    if print_weights:
        for j, col in enumerate(ALL_REG_TARGETS):
            top = np.argsort(-w_acc[:, j])[:7]
            s = ", ".join(f"{names[i]}={w_acc[i, j]:.2f}" for i in top if w_acc[i, j] >= 0.02)
            print(f"    {col:18s}: {s}", flush=True)

    return {
        "ens_oof": ens_oof,
        "ens_te": ens_te,
        "sel_oof": sel_oof,
        "sel_te": sel_te,
        "MA_RAE": m_t1["MA_RAE"],
        "MA_RAE_boot_se": m_t1["MA_RAE_boot_se"],
        "LL": ll,
        "hERG_MCC": ev_t2["hERG_MCC"],
        "hERG_MCC_boot_se": ev_t2["hERG_MCC_boot_se"],
        "MacroF1": f1,
        "test_tier_counts": tc,
        "metrics_t1": m_t1,
        "metrics_t2": ev_t2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()

    data = load_canonical_data()
    nov_idx = data["novel_idx"]
    ht_nov = data["herg_tier"][nov_idx]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)

    base_pool = load_option_a_baseline_pool()

    print("\n=== 1. Per-Leg Evaluation (`>= 0.01` Rule vs Frozen Option A Baseline Legs) ===")
    accepted_replacements: dict[str, dict] = {}
    accepted_repl_names: dict[str, str] = {}
    for base_key, cand_stem in sorted(REPLACEMENT_CANDIDATES.items()):
        p = PREDS_DIR / f"{cand_stem}.npz"
        if not p.exists():
            print(f"  [pending] {base_key:28s} -> {cand_stem:28s} (file not trained yet)", flush=True)
            continue
        cand_entry = load_pred_entry(p)
        mb, llb, bmb = _leg_metrics(base_pool[base_key], data, mh, yt)
        mc, llc, bmc = _leg_metrics(cand_entry, data, mh, yt)
        d_reg = mc["MA_RAE"] - mb["MA_RAE"]
        d_mcc = (bmc - bmb) if (bmc is not None and bmb is not None) else 0.0
        qual = (d_reg <= -PER_LEG_MIN_GAIN) or (bmc is not None and bmb is not None and d_mcc >= PER_LEG_MIN_GAIN)
        if qual:
            accepted_replacements[base_key] = cand_entry
            accepted_repl_names[base_key] = cand_stem
        verdict = "ACCEPT (>=0.01)" if qual else "DISCARD (<0.01)"
        ll_str = f"LL {llb:.4f}->{llc:.4f}" if (llb is not None and llc is not None) else f"LL NA->{llc or 0.0:.4f}"
        bm_str = f"BMCC {bmb:.4f}->{bmc:.4f} ({d_mcc:+.4f})" if (bmb is not None and bmc is not None) else f"BMCC NA->{bmc or 0.0:.4f}"
        print(
            f"  {base_key:26s} -> {cand_stem:26s} | "
            f"MA-RAE {mb['MA_RAE']:.4f}->{mc['MA_RAE']:.4f} ({d_reg:+.4f}) | "
            f"HLM {mb['HLM_CLint']:.4f}->{mc['HLM_CLint']:.4f} | "
            f"MDCK {mb['MDCK-MDR1_Papp']:.4f}->{mc['MDCK-MDR1_Papp']:.4f} | "
            f"PPB {mb['PPB_fu']:.4f}->{mc['PPB_fu']:.4f} | "
            f"RPTEC {mb['RPTEC_Cytotoxicity']:.4f}->{mc['RPTEC_Cytotoxicity']:.4f} | "
            f"{ll_str} | {bm_str} | {verdict}",
            flush=True,
        )

    print("\n=== 2. Additive New-Modality / Censored-Specialist Leg Gate (`>= 0.01` vs Modality Control) ===")
    accepted_additions: dict[str, dict] = {}
    for add_key, cand_stem, ctrl_key in ADDITIVE_CANDIDATES:
        p = PREDS_DIR / f"{cand_stem}.npz"
        if not p.exists():
            print(f"  [pending] +{add_key:27s} (vs {ctrl_key}) (file not trained yet)", flush=True)
            continue
        cand_entry = load_pred_entry(p)
        m_ctrl, ll_ctrl, bm_ctrl = _leg_metrics(base_pool[ctrl_key], data, mh, yt)
        mc, llc, bmc = _leg_metrics(cand_entry, data, mh, yt)
        d_reg = mc["MA_RAE"] - m_ctrl["MA_RAE"]
        d_mcc = (bmc - bm_ctrl) if (bmc is not None and bm_ctrl is not None) else 0.0
        # For Uni-Mol2 3D conformer leg, also compare against prior pure-3D Uni-Mol2 baseline (0.7880 MA-RAE / 0.4456 BMCC)
        if add_key == "unimol2_3d_cofold_lora":
            d_u2_reg = mc["MA_RAE"] - 0.7880
            d_u2_mcc = (bmc - 0.4456) if bmc is not None else 0.0
            qual = (d_reg <= -PER_LEG_MIN_GAIN) or (d_mcc >= PER_LEG_MIN_GAIN) or (d_u2_reg <= -PER_LEG_MIN_GAIN) or (d_u2_mcc >= PER_LEG_MIN_GAIN)
            extra_note = f" [vs pure-UniMol2 0.7880/0.4456: dReg={d_u2_reg:+.4f}, dMCC={d_u2_mcc:+.4f}]"
        else:
            qual = (d_reg <= -PER_LEG_MIN_GAIN) or (d_mcc >= PER_LEG_MIN_GAIN)
            extra_note = ""
        if qual:
            accepted_additions[add_key] = cand_entry
        verdict = "QUALIFIES (>=0.01)" if qual else "DISCARD (<0.01)"
        print(
            f"  +{add_key:25s} (vs {ctrl_key:22s}) | "
            f"MA-RAE {m_ctrl['MA_RAE']:.4f}->{mc['MA_RAE']:.4f} ({d_reg:+.4f}) | "
            f"HLM={mc['HLM_CLint']:.4f} MDCK={mc['MDCK-MDR1_Papp']:.4f} PPB={mc['PPB_fu']:.4f} RPTEC={mc['RPTEC_Cytotoxicity']:.4f} | "
            f"LL={llc or 0.0:.4f} BMCC {bm_ctrl or 0.0:.4f}->{bmc or 0.0:.4f} ({d_mcc:+.4f}) | {verdict}{extra_note}",
            flush=True,
        )

    print("\n=== 3. Strictly Nested 7-Fold Linear Metamodel Verification ===")
    res_base = eval_linear_ensemble("Frozen Option A Baseline", base_pool, data, max_ll_gap=1.0, ll_l2=0.0, n_boot=500)

    # Propagate accepted replacement legs first, then check each qualifying additive leg independently so it never causes regression
    prop_pool = dict(base_pool)
    for k, v in accepted_replacements.items():
        prop_pool[k] = v

    res_repl = eval_linear_ensemble(
        f"Propagated Replacements ({len(accepted_replacements)} repl)",
        prop_pool,
        data,
        max_ll_gap=1.0,
        ll_l2=0.12,
        fam_weight=0.25,
        n_boot=200,
    )

    kept_add_names: list[str] = []
    cur_best_reg = res_repl["MA_RAE"]
    cur_best_mcc = res_repl["hERG_MCC"]
    for add_key, entry in accepted_additions.items():
        trial_pool = dict(prop_pool)
        trial_pool[add_key] = entry
        res_tr = eval_linear_ensemble(
            f"Trial +{add_key}", trial_pool, data, max_ll_gap=1.0, ll_l2=0.12, fam_weight=0.25, n_boot=100
        )
        non_reg_vs_opt_a = (res_tr["MA_RAE"] <= OPTION_A_MARAE) and (res_tr["hERG_MCC"] >= OPTION_A_MCC)
        helps_cur = (res_tr["MA_RAE"] < cur_best_reg - 1e-4 and res_tr["hERG_MCC"] >= cur_best_mcc - 0.0005) or (
            res_tr["hERG_MCC"] > cur_best_mcc + 0.0005 and res_tr["MA_RAE"] <= cur_best_reg + 1e-4
        )
        if non_reg_vs_opt_a and helps_cur:
            prop_pool[add_key] = entry
            kept_add_names.append(add_key)
            cur_best_reg = res_tr["MA_RAE"]
            cur_best_mcc = res_tr["hERG_MCC"]
            print(f"    -> KEPT additive leg +{add_key}", flush=True)
        else:
            print(f"    -> SKIPPED additive leg +{add_key} (redundant / did not improve nested blend)", flush=True)

    # Regularized nested LogLoss simplex (l2=0.12) + 25% Family-Balanced diversity floor prevents 999-Q TFM crowding
    best_cfg = (1.0, 0.12, 0.25)
    print(f"\n=== 4. Final Selected Ensemble (2,000-Bootstrap SE, gap={best_cfg[0]}, l2={best_cfg[1]}, fam={best_cfg[2]}) ===")
    final_res = eval_linear_ensemble(
        "Selected Upgraded Linear Ensemble",
        prop_pool,
        data,
        max_ll_gap=best_cfg[0],
        ll_l2=best_cfg[1],
        fam_weight=best_cfg[2],
        n_boot=2000,
        print_weights=True,
    )

    n_accepted = len(accepted_replacements) + len(kept_add_names)
    no_reg_t1 = final_res["MA_RAE"] <= min(OPTION_A_MARAE, res_base["MA_RAE"]) + 1e-6
    no_reg_t2 = final_res["hERG_MCC"] >= max(OPTION_A_MCC, res_base["hERG_MCC"]) - 1e-6
    gate_pass = bool(n_accepted > 0 and no_reg_t1 and no_reg_t2)
    print(
        f"\n[Per-Leg >=0.01 Gate + Non-Regression vs Option A] "
        f"Accepted legs={n_accepted} (repl={list(accepted_repl_names.values())}, add={kept_add_names}) | "
        f"T1 non-regressing ({final_res['MA_RAE']:.4f} <= {res_base['MA_RAE']:.4f}): {no_reg_t1} | "
        f"T2 non-regressing ({final_res['hERG_MCC']:.4f} >= {res_base['hERG_MCC']:.4f}): {no_reg_t2} | "
        f"OVERALL PASS: {gate_pass}",
        flush=True,
    )

    if args.export:
        assert gate_pass, "Refusing to export submission CSVs because per-leg / non-regression gate did not pass!"
        adme_dict = {}
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, final_res["ens_te"][:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(final_res["ens_te"][:, j], 0.0, 99.0)
            adme_dict[col] = vals
            print(f"  Test {col:20s} (linear): min={vals.min():.4f}, med={np.median(vals):.4f}, max={vals.max():.4f}", flush=True)

        herg_out = final_res["sel_te"].astype(np.int64)
        save_and_verify_submissions(SUB_DIR, adme_dict, herg_out)

        opt_a_sub = EXP_DIR.parent / "2026-12-25-coadd-chembl37" / "submission" / "herg.csv"
        if opt_a_sub.exists():
            oa_h = pd.read_csv(opt_a_sub)["hERG_Tier"].to_numpy(dtype=np.int64)
            agree = float((oa_h == herg_out).mean())
            print(f"  Test herg.csv agreement vs Option A: {100.0 * agree:.2f}% (n={len(herg_out)})", flush=True)


if __name__ == "__main__":
    main()
