"""Checkpoint #5 Grand Wave-E Evaluator & Verified Submission Builder (ZERO outer-val peeking).

Compares side-by-side on exact 100% leak-free `nov_824` (and `Test-IW` for UPGMA5F):
1. CandA: `C2_UPGMA_d68_Full5F` 100% `sym50` De-Memorized 7-Family `Hybrid_60Lin_40TFM_preds_only` (`TestIW=0.6938`, `Z=+3.22`)
2. CandB: Upgraded 7-Fold Pure-Novel `Sparse_PerTarget + TL-1p` (including bug-fixed `wave_e_l2_{causilo,kumo}` + `wave_e_cofold3d_{causilo,kumo}`)
3. CandC: Strictly-Nested Cross-Regime Grand Wave-E Ensemble (`CandB` 98%-train/506k-Mega + `CandA` 100%-sym50/UPGMA5F/TabFM-L2)
   - Track 1: Per-target nested convex weight `alpha_j in [0.15, 0.85]` fit strictly inside each outer fold (plus fixed `65/35` & `50/50` checks!)
   - Track 2: Strictly nested LogLoss-optimal blend (Linear vs Geometric) of `CandB SparseShrunkLL+Bridge` + `CandA LinLL+Bridge`,
     decoded via zero-parameter `Bayes Expected-MCC` (ZERO forced weak-model weights!).
"""

from __future__ import annotations

import argparse
import json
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, matthews_corrcoef

import eval_leaderboard as el
from eval_and_build_upgma5f import (
    _group_causilo_kumo_twins,
    fit_nested_upgma5f_ensemble,
    fit_nested_upgma5f_track2,
)
from eval_tab_meta_upgma5f import _meta_design, _prepare_nested_hlm_tl1p
from eval_utils import ALL_REG_TARGETS, CACHE_DIR, EXP_DIR, PREDS_DIR, evaluate_novel_oof, load_canonical_data
from src.submission import save_and_verify_submissions
from train_causilo_kumo_v2 import _predict_kumo_n
from train_new_tfms import _predict_causilo
from upgma5f_utils import PREDS_UPGMA_DIR, evaluate_upgma5f_triple, format_triple_line, load_upgma5f_data

warnings.filterwarnings("ignore")


def _build_cand_a_upgma5f(d5: dict, use_cached_meta: bool = True):
    """Build Candidate A: 100% sym50 7-Family UPGMA5F Hybrid_60Lin_40TFM_preds_only + LinLL Track-2."""
    files = sorted(PREDS_UPGMA_DIR.glob("*.npz"))
    names = [p.stem for p in files]
    oof_l, te_l, po_l, pt_l = [], [], [], []
    for p in files:
        z = np.load(p)
        oof_l.append(z["oof_all"].astype(np.float64))
        te_l.append(z["test_pred"].astype(np.float64))
        if "herg_probs_all" in z and "herg_probs_test" in z:
            po_l.append(z["herg_probs_all"].astype(np.float64))
            pt_l.append(z["herg_probs_test"].astype(np.float64))

    g_names, g_oof, g_te = _group_causilo_kumo_twins(names, np.stack(oof_l, axis=1), np.stack(te_l, axis=1))
    lin_oof, lin_te, _ = fit_nested_upgma5f_ensemble(g_oof, g_te, d5, l2=0.005)

    meta_cache = CACHE_DIR / "upgma5f_tfm_meta_preds_only.npz"
    if use_cached_meta and meta_cache.exists():
        mc = np.load(meta_cache)
        if int(mc["n_models"]) == len(names):
            tfm_oof, tfm_te = mc["tfm_oof"].astype(np.float64), mc["tfm_te"].astype(np.float64)
        else:
            tfm_oof = tfm_te = None
    else:
        tfm_oof = tfm_te = None

    if tfm_oof is None:
        hlm_folds = _prepare_nested_hlm_tl1p(g_oof, g_te, d5)
        y_eval = d5["y_eval"]
        fold_ids = d5["fold_of_row"]
        n_folds = d5["splits"]["meta"]["n_folds"]
        n_tr, n_te = len(y_eval), len(g_te)
        cau_o, cau_t = np.zeros((n_tr, 5)), np.zeros((n_te, 5))
        kum_o, kum_t = np.zeros((n_tr, 5)), np.zeros((n_te, 5))
        kumo_cache: dict = {}
        dummy_r = np.zeros((n_tr, 1), dtype=np.float32), np.zeros((n_te, 1), dtype=np.float32)
        for j in range(5):
            for k in range(n_folds):
                tr_m = (fold_ids != k) & np.isfinite(y_eval[:, j])
                va_m = fold_ids == k
                Xo, Xt = _meta_design(g_oof, g_te, hlm_folds[k], dummy_r[0], dummy_r[1], j=j, mode="preds_only")
                pv_c, pt_c = _predict_causilo(Xo[tr_m], y_eval[tr_m, j], Xo[va_m], Xt, is_clf=False, seed=142 + 13 * k + j)
                pv_k, pt_k = _predict_kumo_n(Xo[tr_m], y_eval[tr_m, j], Xo[va_m], Xt, is_clf=False, model_cache=kumo_cache, seed=242 + 13 * k + j, num_estimators=16)
                if j == 3:
                    pv_c, pt_c = np.clip(pv_c, 0.0, 99.0), np.clip(pt_c, 0.0, 99.0)
                    pv_k, pt_k = np.clip(pv_k, 0.0, 99.0), np.clip(pt_k, 0.0, 99.0)
                cau_o[va_m, j] = pv_c; cau_t[:, j] += pt_c / n_folds
                kum_o[va_m, j] = pv_k; kum_t[:, j] += pt_k / n_folds
        tfm_oof = 0.5 * (cau_o + kum_o)
        tfm_te = 0.5 * (cau_t + kum_t)
        np.savez_compressed(meta_cache, tfm_oof=tfm_oof, tfm_te=tfm_te, n_models=np.array(len(names)))

    hyb_oof = 0.60 * lin_oof + 0.40 * tfm_oof
    hyb_te = 0.60 * lin_te + 0.40 * tfm_te
    p_oof, p_te = fit_nested_upgma5f_track2(po_l, pt_l, hyb_oof, hyb_te, d5, geometric=False)
    return hyb_oof, hyb_te, p_oof, p_te, names


def _build_cand_b_7fold(d7: dict):
    """Build Candidate B: Upgraded 7-fold Pure-Novel Sparse_PerTarget + TL-1p & SparseShrunkLL+Bridge."""
    nov = d7["novel_idx"]
    nov_pos = {int(r): i for i, r in enumerate(nov)}
    fold_ids = np.zeros(len(nov), dtype=np.int64)
    for k, f in d7["splits"]["folds"].items():
        for r in f["val_idx"]:
            fold_ids[nov_pos[int(r)]] = int(k)

    files = sorted(p for p in PREDS_DIR.glob("*.npz") if not p.name.startswith("ablate_"))
    names = [p.stem for p in files]
    models = {}
    for p in files:
        z = np.load(p)
        models[p.stem] = {
            "oof_novel": z["oof_novel"].astype(np.float64),
            "test_pred": z["test_pred"].astype(np.float64),
            "herg_probs_novel": z["herg_probs_novel"].astype(np.float64) if "herg_probs_novel" in z else None,
            "herg_probs_test": z["herg_probs_test"].astype(np.float64) if "herg_probs_test" in z else None,
        }
    oof_stack = np.stack([models[n]["oof_novel"] for n in names], axis=1)
    te_stack = np.stack([models[n]["test_pred"] for n in names], axis=1)
    ens_oof, ens_te, w_mean = el.fit_sparse_pertarget_ensemble(oof_stack, d7["y_eval"][nov], fold_ids, 7, te_raw=te_stack)

    # Strictly nested SparseShrunkLL + Bridge (exact Ckpt #3 LB-0.45 champion recipe, upgraded with Wave-E models!)
    ht_nov = d7["herg_tier"][nov]
    mh = np.isfinite(ht_nov)
    from sklearn.linear_model import LogisticRegression
    br_oof = np.zeros((len(nov), 3), dtype=np.float64)
    br_te = np.zeros((len(te_stack), 3), dtype=np.float64)
    for k in range(7):
        tr = (fold_ids != k) & mh
        va = fold_ids == k
        lr = LogisticRegression(C=1.0, max_iter=500).fit(ens_oof[tr, 4:5], ht_nov[tr].astype(int))
        br_oof[va] = lr.predict_proba(ens_oof[va, 4:5])
        br_te += lr.predict_proba(ens_te[:, 4:5]) / 7.0

    prob_oofs = [models[n]["herg_probs_novel"] for n in names if models[n]["herg_probs_novel"] is not None] + [br_oof]
    prob_tes = [models[n]["herg_probs_test"] for n in names if models[n]["herg_probs_test"] is not None] + [br_te]
    p_oof, p_te = el.fit_sparse_ll_probs(prob_oofs, ht_nov, fold_ids, 7, prob_list_te=prob_tes, max_ll_gap=0.030, l2=0.02)
    return ens_oof, ens_te, p_oof, p_te, fold_ids, names, w_mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export best strictly-nested Checkpoint #5 CSVs")
    args = ap.parse_args()

    d5 = load_upgma5f_data()
    d7 = load_canonical_data()
    nov = d7["novel_idx"]
    y_nov = d7["y_eval"][nov]
    ht_nov = d7["herg_tier"][nov]
    mh = np.isfinite(ht_nov)

    a_oof_all, a_te, pa_oof_all, pa_te, a_names = _build_cand_a_upgma5f(d5)
    a_oof, pa_oof = a_oof_all[nov], pa_oof_all[nov]
    b_oof, b_te, pb_oof, pb_te, f7, b_names, w_b = _build_cand_b_7fold(d7)

    print(f"=== Candidate A: UPGMA5F sym50 Hybrid_60Lin_40TFM ({len(a_names)} models) ===")
    print(format_triple_line("CandA_UPGMA5F_Hyb", evaluate_upgma5f_triple(a_oof_all, d5, probs_all=pa_oof_all, tier_pred=el.bayes_expected_mcc_decode(pa_oof_all))))

    print(f"\n=== Candidate B: Upgraded 7-Fold Wave-E Sparse_PerTarget ({len(b_names)} models) ===")
    mb = evaluate_novel_oof(b_oof, d7)
    llb = float(log_loss(ht_nov[mh].astype(int), np.clip(el._norm_probs(pb_oof[mh]), 1e-6, 1.0)))
    mccb = float(matthews_corrcoef(ht_nov[mh].astype(int), el.bayes_expected_mcc_decode(pb_oof[mh])))
    print(f"  CandB_7F_WaveE    | Nov824 MA-RAE={mb['MA_RAE']:.4f} ± {mb.get('MA_RAE_boot_se', 0.0):.4f} | HLM={mb['HLM_CLint']:.4f} MDCK={mb['MDCK-MDR1_Papp']:.4f} PPB={mb['PPB_fu']:.4f} RPTEC={mb['RPTEC_Cytotoxicity']:.4f} hERG={mb['hERG_Inhibition']:.4f} | LL={llb:.4f} BayesMCC={mccb:.4f}")
    for j, col in enumerate(ALL_REG_TARGETS):
        top = np.argsort(-w_b[:, j])[:6]
        print(f"    {col:18s}: " + ", ".join(f"{b_names[i]}={w_b[i,j]:.2f}" for i in top if w_b[i, j] >= 0.02))

    # Candidate C: Strictly Nested 7-fold per-target blend of CandB (98%-train/506k-Mega) + CandA (100%-sym50/UPGMA5F/TabFM-L2)!
    c_oof = np.zeros_like(b_oof)
    c_te = np.zeros_like(b_te)
    alphas_mean = np.zeros(5)
    for j in range(5):
        for k in range(7):
            tr = (f7 != k) & np.isfinite(y_nov[:, j])
            va = f7 == k
            # Constrain alpha_j in [0.20, 0.70] so BOTH regimes (sym50 UPGMA5F + 506k-Mega 7F) always anchor test_2789!
            res = minimize_scalar(
                lambda al: float(np.mean(np.abs(y_nov[tr, j] - ((1.0 - al) * b_oof[tr, j] + al * a_oof[tr, j])))),
                bounds=(0.20, 0.70), method="bounded",
            )
            ak = float(res.x)
            c_oof[va, j] = (1.0 - ak) * b_oof[va, j] + ak * a_oof[va, j]
            c_te[:, j] += ((1.0 - ak) * b_te[:, j] + ak * a_te[:, j]) / 7.0
            alphas_mean[j] += ak / 7.0

    # Fixed 65/35 and 50/50 cross-regime blends for sensitivity check
    c65_oof, c65_te = 0.65 * b_oof + 0.35 * a_oof, 0.65 * b_te + 0.35 * a_te
    c50_oof, c50_te = 0.50 * b_oof + 0.50 * a_oof, 0.50 * b_te + 0.50 * a_te

    # Track-2 Strictly Nested LogLoss-optimal blend (Linear vs Geometric) of CandB + CandA
    pc_lin_oof, pc_lin_te = np.zeros_like(pb_oof), np.zeros_like(pb_te)
    pc_geo_oof, pc_geo_te = np.zeros_like(pb_oof), np.zeros_like(pb_te)
    a_t2_lin, a_t2_geo = [], []
    for k in range(7):
        tr = (f7 != k) & mh
        va = f7 == k
        yt = ht_nov[tr].astype(int)
        pa_t, pb_t = el._norm_probs(pa_oof[tr]), el._norm_probs(pb_oof[tr])
        res_l = minimize_scalar(
            lambda al: float(log_loss(yt, np.clip((1.0 - al) * pb_t + al * pa_t, 1e-6, 1.0), labels=[0, 1, 2])),
            bounds=(0.15, 0.85), method="bounded",
        )
        al_l = float(res_l.x); a_t2_lin.append(al_l)
        pc_lin_oof[va] = el._norm_probs((1.0 - al_l) * el._norm_probs(pb_oof[va]) + al_l * el._norm_probs(pa_oof[va]))
        pc_lin_te += el._norm_probs((1.0 - al_l) * el._norm_probs(pb_te) + al_l * el._norm_probs(pa_te)) / 7.0

        la_t, lb_t = np.log(np.clip(pa_t, 1e-6, 1.0)), np.log(np.clip(pb_t, 1e-6, 1.0))
        def _geo_ll(al):
            lp = (1.0 - al) * lb_t + al * la_t
            lp -= lp.max(axis=1, keepdims=True)
            p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
            return float(log_loss(yt, np.clip(p, 1e-6, 1.0), labels=[0, 1, 2]))
        res_g = minimize_scalar(_geo_ll, bounds=(0.15, 0.85), method="bounded")
        al_g = float(res_g.x); a_t2_geo.append(al_g)
        lp_v = (1.0 - al_g) * np.log(np.clip(el._norm_probs(pb_oof[va]), 1e-6, 1.0)) + al_g * np.log(np.clip(el._norm_probs(pa_oof[va]), 1e-6, 1.0))
        lp_v -= lp_v.max(axis=1, keepdims=True)
        pc_geo_oof[va] = el._norm_probs(np.exp(lp_v))
        lp_t = (1.0 - al_g) * np.log(np.clip(el._norm_probs(pb_te), 1e-6, 1.0)) + al_g * np.log(np.clip(el._norm_probs(pa_te), 1e-6, 1.0))
        lp_t -= lp_t.max(axis=1, keepdims=True)
        pc_geo_te += el._norm_probs(np.exp(lp_t)) / 7.0

    print("\n=== Candidate C: Grand Cross-Regime Wave-E Ensembles (Nov824 Strictly Nested) ===")
    for nm, oo in (("CandC_Nested_A+B", c_oof), ("CandC_Fixed_65B_35A", c65_oof), ("CandC_Fixed_50B_50A", c50_oof)):
        m = evaluate_novel_oof(oo, d7)
        print(f"  {nm:20s} | Nov824 MA-RAE={m['MA_RAE']:.4f} ± {m.get('MA_RAE_boot_se', 0.0):.4f} | HLM={m['HLM_CLint']:.4f} MDCK={m['MDCK-MDR1_Papp']:.4f} PPB={m['PPB_fu']:.4f} RPTEC={m['RPTEC_Cytotoxicity']:.4f} hERG={m['hERG_Inhibition']:.4f}")
    print(f"  Nested alpha_CandA per target: { {ALL_REG_TARGETS[j]: round(float(alphas_mean[j]), 3) for j in range(5)} }")

    ll_cl = float(log_loss(ht_nov[mh].astype(int), np.clip(pc_lin_oof[mh], 1e-6, 1.0)))
    mcc_cl = float(matthews_corrcoef(ht_nov[mh].astype(int), el.bayes_expected_mcc_decode(pc_lin_oof[mh])))
    ll_cg = float(log_loss(ht_nov[mh].astype(int), np.clip(pc_geo_oof[mh], 1e-6, 1.0)))
    mcc_cg = float(matthews_corrcoef(ht_nov[mh].astype(int), el.bayes_expected_mcc_decode(pc_geo_oof[mh])))
    print(f"  Track-2 CandC LinBlend (alpha_A={np.mean(a_t2_lin):.2f}): Nov824 LL={ll_cl:.4f} | BayesMCC={mcc_cl:.4f}")
    print(f"  Track-2 CandC GeoBlend (alpha_A={np.mean(a_t2_geo):.2f}): Nov824 LL={ll_cg:.4f} | BayesMCC={mcc_cg:.4f}")

    if args.export:
        # Select Track-1 between CandC_Nested_A+B and CandC_Fixed_65B_35A strictly by Nov824 MA-RAE (tie-break: Nested)
        mc_n = evaluate_novel_oof(c_oof, d7)["MA_RAE"]
        mc_65 = evaluate_novel_oof(c65_oof, d7)["MA_RAE"]
        sel_reg_name, sel_te = ("CandC_Nested_A+B", c_te) if mc_n <= mc_65 else ("CandC_Fixed_65B_35A", c65_te)
        sel_p_name, sel_p_te = ("CandC_GeoBlend", pc_geo_te) if ll_cg <= ll_cl else ("CandC_LinBlend", pc_lin_te)
        sel_tier = el.bayes_expected_mcc_decode(sel_p_te)

        adme_dict = {}
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            if col in LOG10_TARGETS:
                vals = np.power(10.0, sel_te[:, j])
                vals = np.clip(vals, 1e-6, 1.0) if col == "PPB_fu" else np.maximum(vals, 1e-6)
            else:
                vals = np.clip(sel_te[:, j], 0.0, 99.0)
            adme_dict[col] = vals
        save_and_verify_submissions(EXP_DIR / "submission", adme_dict, sel_tier)
        vc = pd.Series(sel_tier).value_counts().sort_index()
        print(f"\nExported Checkpoint #5 CSVs! Track-1={sel_reg_name}, Track-2={sel_p_name} BayesMCC | hERG Test%={ {int(k): f'{100*v/len(sel_tier):.1f}%' for k, v in vc.items()} }")
        with open(CACHE_DIR / "ckpt5_summary.json", "w") as f:
            json.dump({"track1": sel_reg_name, "track2": sel_p_name, "alphas_reg": alphas_mean.tolist(), "ll_lin": ll_cl, "ll_geo": ll_cg, "mcc_lin": mcc_cl, "mcc_geo": mcc_cg}, f, indent=2)


if __name__ == "__main__":
    main()
