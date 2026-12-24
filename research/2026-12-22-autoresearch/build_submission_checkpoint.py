"""Build & rigorously verify checkpoint submissions (Track-1 Sparse_PerTarget + TL-1p; Track-2 Family-Balanced + Bridge + Ordinal).

Zero-leakage nested 7-fold pure-novel verification + full distribution sanity checks via src.submission.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score, log_loss, matthews_corrcoef

from eval_leaderboard import (
    _fit_prob_blend_weights,
    _norm_probs,
    bayes_expected_mcc_decode,
    build_family_balanced_probs,
    exp_tier_decode,
    fit_sparse_ll_probs,
    fit_sparse_pertarget_ensemble,
    hybrid_ord_arg_decode,
    ordinal_median_decode,
    prior_adj_argmax_decode,
)
from eval_utils import (
    ALL_REG_TARGETS,
    ASSAY_BOUNDS,
    EXP_DIR,
    PREDS_DIR,
    evaluate_novel_oof,
    format_metrics_line,
    load_canonical_data,
    tier_from_cutpoints,
)
from src.config import LOG10_TARGETS
from src.submission import save_and_verify_submissions

warnings.filterwarnings("ignore")


def _ordinal_prior_cutpoints(et_scores: np.ndarray, target_priors: np.ndarray) -> tuple[float, float]:
    """Find ordinal Expected-Tier cutpoints (t1, t2) matching target_priors (zero MCC fitting!)."""
    q1 = float(np.quantile(et_scores, target_priors[0]))
    q2 = float(np.quantile(et_scores, target_priors[0] + target_priors[1]))
    return q1, q2


def main() -> None:
    data = load_canonical_data()
    nov_idx = data["novel_idx"]
    y_nov = data["y_eval"][nov_idx]
    ht_nov = data["herg_tier"][nov_idx]
    ht_all = data["herg_tier"]
    fold_ids = data["fold_of_row"][nov_idx]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_te = len(data["test_ids"])

    files = sorted(p for p in PREDS_DIR.glob("*.npz") if not p.name.startswith("ablate_"))
    names = [p.stem for p in files]
    models = {}
    for p in files:
        d = np.load(p)
        models[p.stem] = {
            "oof": d["oof_novel"].astype(np.float64),
            "test": d["test_pred"].astype(np.float64),
            "probs": d["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in d else None,
            "probs_te": d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None,
        }

    # --- 1. Track-1 Regression Ensemble (Sparse_PerTarget + strictly inside-fold TL-1p on HLM) ---
    oof_raw = np.stack([models[n]["oof"] for n in names], axis=1)
    te_raw = np.stack([models[n]["test"] for n in names], axis=1)
    ens_oof, ens_te, w_acc = fit_sparse_pertarget_ensemble(oof_raw, y_nov, fold_ids, n_folds, te_raw=te_raw)
    m_t1 = evaluate_novel_oof(ens_oof, data)
    print("=== Track-1 Strictly Nested Checkpoint Ensemble (Sparse_PerTarget + Inside-Fold TL-1p) ===")
    print(format_metrics_line(f"T1_SPARSE ({len(names)}m)", m_t1))
    for j, col in enumerate(ALL_REG_TARGETS):
        top = np.argsort(-w_acc[:, j])[:6]
        s = ", ".join(f"{names[i]}={w_acc[i, j]:.2f}" for i in top if w_acc[i, j] >= 0.02)
        print(f"  {col:18s}: {s}")

    # --- 2. Track-2 hERG_Tier: Zero-Meta-Overfit Family-Balanced + Bridge + Ordinal Decoders ---
    prob_names = [n for n in names if models[n]["probs"] is not None and models[n]["probs_te"] is not None]
    mh = np.isfinite(ht_nov)
    yt = ht_nov[mh].astype(int)
    p_fam_oof, p_fam_te, bridge_oof, bridge_te, fams = build_family_balanced_probs(
        models, names, ens_oof, ht_nov, fold_ids, n_folds, ens_te=ens_te
    )

    # Also build LL-weighted, SparseShrunk-LL (inside-fold LL filter + l2=0.04), and 2-Pillar (75% TFM + 25% E2E-MolGraph) Clf+Bridge!
    all_p_oof = [models[n]["probs"] for n in prob_names] + [bridge_oof]
    all_p_te = [models[n]["probs_te"] for n in prob_names] + [bridge_te]
    p_ll_oof, p_ll_te = fit_sparse_ll_probs(all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=1.0, l2=0.0)
    p_sh_oof, p_sh_te = fit_sparse_ll_probs(all_p_oof, ht_nov, fold_ids, n_folds, prob_list_te=all_p_te, max_ll_gap=0.028, l2=0.04)

    # Zero-tuned-parameter 2-Pillar Track-2 blend: 75% SparseShrunkLL(TFM+Bridge) + 25% Mean(4 E2E Mol/Graph/SMILES pillars)!
    e2e_core = [n for n in ("atom_attn_cofold_net", "ext_adme_molformer_ft_tta8", "gnn_cotrain_ext_cofold", "graphgps_cofold_ft") if n in prob_names]
    tfm_only = [n for n in prob_names if n not in e2e_core and "chemprop" not in n]
    p_tfm_oof, p_tfm_te = fit_sparse_ll_probs(
        [models[n]["probs"] for n in tfm_only] + [bridge_oof], ht_nov, fold_ids, n_folds,
        prob_list_te=[models[n]["probs_te"] for n in tfm_only] + [bridge_te], max_ll_gap=0.028, l2=0.04,
    )
    p_e2e_oof = _norm_probs(np.mean([_norm_probs(models[n]["probs"]) for n in e2e_core], axis=0))
    p_e2e_te = _norm_probs(np.mean([_norm_probs(models[n]["probs_te"]) for n in e2e_core], axis=0))
    p_2p_oof = _norm_probs(0.75 * p_tfm_oof + 0.25 * p_e2e_oof)
    p_2p_te = _norm_probs(0.75 * p_tfm_te + 0.25 * p_e2e_te)

    m_all_h = np.isfinite(ht_all)
    train_priors = np.array([(ht_all[m_all_h] == c).mean() for c in range(3)])
    nov_priors = np.array([(yt == c).mean() for c in range(3)])
    print(f"\nClass Priors — Full Train (n={m_all_h.sum()}): {np.round(100*train_priors, 1)}% | Nov_824 (n={mh.sum()}): {np.round(100*nov_priors, 1)}%")
    print(f"Family-Balanced ({len(fams)} families: {','.join(fams)}) Mean Posterior — OOF: {np.round(100*p_fam_oof[mh].mean(0), 1)}% | Test: {np.round(100*p_fam_te.mean(0), 1)}%")

    # Nested ordinal Expected-Tier prior-matched decoder (zero MCC fitting!)
    et_oof = p_fam_oof[:, 1] + 2.0 * p_fam_oof[:, 2]
    et_te = p_fam_te[:, 1] + 2.0 * p_fam_te[:, 2]
    et_pm_oof = np.zeros(len(nov_idx), dtype=int)
    for k in range(n_folds):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        pr_k = np.array([(ht_nov[tr] == c).mean() for c in range(3)])
        t1k, t2k = _ordinal_prior_cutpoints(et_oof[tr], pr_k)
        et_pm_oof[va] = exp_tier_decode(p_fam_oof[va], t1k, t2k)
    # On test_2789, match calibrated test posterior mean (or full-train prior) — both are ~[68%, 18%, 14%]!
    t1_te, t2_te = _ordinal_prior_cutpoints(et_te, p_fam_te.mean(0))
    et_pm_te = exp_tier_decode(p_fam_te, t1_te, t2_te)

    print("\n=== Strictly Nested 7-Fold Track-2 Decoders Comparison ===")
    candidates = [
        ("LLBlend+Bridge_Argmax (old LB 0.39)", p_ll_oof, p_ll_oof.argmax(1), p_ll_te.argmax(1)),
        ("LLBlend+Bridge_BayesMCC", p_ll_oof, bayes_expected_mcc_decode(p_ll_oof), bayes_expected_mcc_decode(p_ll_te)),
        ("SparseShrunkLL+Bridge_Argmax", p_sh_oof, p_sh_oof.argmax(1), p_sh_te.argmax(1)),
        ("SparseShrunkLL+Bridge_BayesMCC", p_sh_oof, bayes_expected_mcc_decode(p_sh_oof), bayes_expected_mcc_decode(p_sh_te)),
        ("2Pillar_75TFM_25E2EMol_BayesMCC", p_2p_oof, bayes_expected_mcc_decode(p_2p_oof), bayes_expected_mcc_decode(p_2p_te)),
        ("2Pillar_75TFM_25E2EMol_Argmax", p_2p_oof, p_2p_oof.argmax(1), p_2p_te.argmax(1)),
        ("SparseShrunkLL+Bridge_PriorAdj(0.15)", p_sh_oof, prior_adj_argmax_decode(p_sh_oof, 0.15), prior_adj_argmax_decode(p_sh_te, 0.15)),
        ("FamBalanced+Bridge_Argmax", p_fam_oof, p_fam_oof.argmax(1), p_fam_te.argmax(1)),
        ("FamBalanced+Bridge_BayesMCC", p_fam_oof, bayes_expected_mcc_decode(p_fam_oof), bayes_expected_mcc_decode(p_fam_te)),
        ("FamBalanced+Bridge_OrdinalMedian", p_fam_oof, ordinal_median_decode(p_fam_oof), ordinal_median_decode(p_fam_te)),
        ("Reg3070_Cutpoints", bridge_oof, tier_from_cutpoints(ens_oof[:, 4], 30.0, 70.0), tier_from_cutpoints(ens_te[:, 4], 30.0, 70.0)),
    ]
    for cname, po, toof, tte in candidates:
        ll = float(log_loss(yt, _norm_probs(po[mh])))
        ev = evaluate_novel_oof(ens_oof, data, herg_tier_pred=toof)
        f1 = float(f1_score(yt, toof[mh], average="macro"))
        oof_dist = np.array([(toof[mh] == c).mean() for c in range(3)])
        te_dist = np.array([(tte == c).mean() for c in range(3)])
        print(
            f"  {cname:38s} | LL={ll:.4f} | MCC={ev['hERG_MCC']:.4f} ± {ev['hERG_MCC_boot_se']:.4f} | "
            f"MacroF1={f1:.4f} | OOF%={np.round(100*oof_dist,1)} | Test%={np.round(100*te_dist,1)}"
        )

    # Select zero-parameter Bayes-optimal Expected-MCC decoder on 2-Pillar (75% TFM 999Q + 25% E2E Mol/Graph)!
    sel_name, sel_po, sel_oof, sel_te = candidates[4]
    sel_ll = float(log_loss(yt, _norm_probs(sel_po[mh])))
    sel_ev = evaluate_novel_oof(ens_oof, data, herg_tier_pred=sel_oof)
    sel_f1 = float(f1_score(yt, sel_oof[mh], average="macro"))
    print(f"\n>>> SELECTED TRACK-2 SUBMISSION DECODER: {sel_name} | LL={sel_ll:.4f} | MCC={sel_ev['hERG_MCC']:.4f} ± {sel_ev['hERG_MCC_boot_se']:.4f} | MacroF1={sel_f1:.4f}")
    print("Confusion matrix on nov_824 (rows=true, cols=pred):")
    print(confusion_matrix(yt, sel_oof[mh]))

    # Convert Track-1 log10 endpoints back to linear training units
    adme_dict = {}
    for j, col in enumerate(ALL_REG_TARGETS[:4]):
        if col in LOG10_TARGETS:
            vals = np.power(10.0, ens_te[:, j])
            vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
        else:
            vals = np.clip(ens_te[:, j], 0.0, 99.0)
        adme_dict[col] = vals
        print(f"  Test {col:20s} (linear): min={vals.min():.4f}, med={np.median(vals):.4f}, max={vals.max():.4f}")

    sub_dir = EXP_DIR / "submission"
    save_and_verify_submissions(sub_dir, adme_dict, sel_te)

    prev_herg = EXP_DIR.parent / "2026-12-20-butina-published-novel-ensemble" / "submission" / "herg.csv"
    if prev_herg.exists():
        p_df = pd.read_csv(prev_herg)
        agree = float((p_df["hERG_Tier"].to_numpy() == sel_te).mean())
        print(f"  Agreement with 2026-12-20 herg.csv: {100*agree:.1f}% (n={len(sel_te)})")
    vc = pd.Series(sel_te).value_counts().sort_index()
    print(f"  Final herg.csv class counts: { {int(k): f'{int(v)} ({100*v/n_te:.1f}%)' for k, v in vc.items()} }")


if __name__ == "__main__":
    main()
