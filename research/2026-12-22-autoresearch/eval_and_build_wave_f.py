"""Unified 7-Fold Wave-F Checkpoint #6 Evaluator, LOO Gate & Verified Submission Exporter.

Clean minimal Wave-F champion (enforcing hard minimum-gain & simplicity rules):
- Single unified 7-fold Full-6,509 UPGMA d=0.68 split (`C2_UPGMA_d68_Full7F`, 0 IK14 leaks, 85.7% train/fold).
- Track 1 (`Clean_4P` plain unweighted L1 simplex, `l2=0.005`, NO `TL-1p`, NO `TabFM meta`):
  4 truly orthogonal pillars: `wave_f_cf85_ck_twin` + `wave_f_u2chain_ck_twin` + `wave_f_cofold3d_ck_twin` + `wave_f_atom_attn_cofold`.
- Track 2 (`Top6_999Q_Only BMCC`):
  Pure Non-QT raw-linear 999-quantile (`lo=30, hi=70`) linear probability pool across `cf85`, `u2chain`, and `cofold3d`
  (+ continuous ensemble bridge) decoded via zero-parameter `Bayes Expected-MCC`.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_and_build_upgma5f import (
    _fit_weighted_l1_simplex,
    _group_causilo_kumo_twins,
    fit_nested_upgma5f_track2,
)
from eval_leaderboard import _norm_probs, bayes_expected_mcc_decode
from eval_utils import ALL_REG_TARGETS, EXP_DIR
from src.config import LOG10_TARGETS
from src.submission import save_and_verify_submissions
from upgma5f_utils import paired_cluster_bootstrap_z
from wave_f_utils import PREDS_WAVE_F_DIR, evaluate_upgma7f_quad, format_quad_line, load_upgma7f_data

warnings.filterwarnings("ignore")

CLEAN_4P_PILLARS = (
    "wave_f_cf85_ck_twin",
    "wave_f_u2chain_ck_twin",
    "wave_f_cofold3d_ck_twin",
    "wave_f_atom_attn_cofold",
)
TOP6_999Q_MODELS = (
    "wave_f_cf85_causilo",
    "wave_f_cf85_kumo",
    "wave_f_u2chain_causilo",
    "wave_f_u2chain_kumo",
    "wave_f_cofold3d_causilo",
    "wave_f_cofold3d_kumo",
)


def fit_clean_7f_simplex(oof_p: np.ndarray, te_p: np.ndarray, data: dict, l2: float = 0.005):
    """Strictly nested 7-fold unweighted L1 simplex (ZERO TL-1p, ZERO TabFM meta!)."""
    y = data["y_eval"]
    fold_ids = data["fold_of_row"]
    n_folds = data["splits"]["meta"]["n_folds"]
    n_tr, n_m, _ = oof_p.shape
    n_te = len(te_p)
    ens_oof = np.zeros((n_tr, 5), dtype=np.float64)
    ens_te = np.zeros((n_te, 5), dtype=np.float64)
    w_acc = np.zeros((n_m, 5), dtype=np.float64)
    ones = np.ones(n_tr, dtype=np.float64)

    for j in range(5):
        for k in range(n_folds):
            tr_m = (fold_ids != k) & np.isfinite(y[:, j])
            va_m = fold_ids == k
            w_sub = _fit_weighted_l1_simplex(oof_p[tr_m, :, j], y[tr_m, j], ones[tr_m], l2=l2)
            pv = oof_p[va_m, :, j] @ w_sub
            pt = te_p[:, :, j] @ w_sub
            if j == 3:
                pv, pt = np.clip(pv, 0.0, 99.0), np.clip(pt, 0.0, 99.0)
            ens_oof[va_m, j] = pv
            ens_te[:, j] += pt / n_folds
            w_acc[:, j] += w_sub / n_folds
    return ens_oof, ens_te, w_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Export verified Wave-F Checkpoint #6 CSVs to submission/")
    args = ap.parse_args()

    data = load_upgma7f_data()
    files = sorted(PREDS_WAVE_F_DIR.glob("*.npz"))
    assert files, f"No prediction files found in {PREDS_WAVE_F_DIR}"

    names, oofs, tes = [], [], []
    q999_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    print(f"=== Unified 7-Fold Wave-F Model Pool ({len(files)} models) ===", flush=True)
    for f in files:
        d = np.load(f)
        nm = f.stem
        oo = d["oof_all"].astype(np.float64)
        te = d["test_pred"].astype(np.float64)
        po = d["herg_probs_all"].astype(np.float64) if "herg_probs_all" in d else None
        pt = d["herg_probs_test"].astype(np.float64) if "herg_probs_test" in d else None
        names.append(nm); oofs.append(oo); tes.append(te)
        q = evaluate_upgma7f_quad(oo, data, probs_all=po, tier_pred=bayes_expected_mcc_decode(po) if po is not None else None)
        print(format_quad_line(nm, q), flush=True)
        if po is not None and pt is not None:
            q999_map[nm] = (po, pt)

    g_names, g_oof, g_te = _group_causilo_kumo_twins(names, np.stack(oofs, axis=1), np.stack(tes, axis=1))
    idx4 = [g_names.index(p) for p in CLEAN_4P_PILLARS]
    p_oof, p_te = g_oof[:, idx4, :], g_te[:, idx4, :]

    print(f"\n=== Track 1 Champion: Clean_4P Plain Simplex ({list(CLEAN_4P_PILLARS)}) ===", flush=True)
    reg_oof, reg_te, w_reg = fit_clean_7f_simplex(p_oof, p_te, data, l2=0.005)
    q_reg = evaluate_upgma7f_quad(reg_oof, data)
    print(format_quad_line("WaveF_Clean4P_Simplex", q_reg), flush=True)
    for gi, gn in enumerate(CLEAN_4P_PILLARS):
        print(f"    w[{gn:26s}]: HLM={w_reg[gi,0]:.3f} MDCK={w_reg[gi,1]:.3f} PPB={w_reg[gi,2]:.3f} RPTEC={w_reg[gi,3]:.3f} hERG={w_reg[gi,4]:.3f}", flush=True)

    print("\n=== Paired Cluster-Bootstrap LOO Pillar Audit (TestIW) ===", flush=True)
    for gi, gn in enumerate(CLEAN_4P_PILLARS):
        keep = [i for i in range(len(CLEAN_4P_PILLARS)) if i != gi]
        oo_m, _, _ = fit_clean_7f_simplex(p_oof[:, keep, :], p_te[:, keep, :], data, l2=0.005)
        dm, se, z = paired_cluster_bootstrap_z(reg_oof, oo_m, data)
        print(f"  Keep {gn:26s} vs Drop: gain_TestIW={dm:+.4f} +/- {se:.4f} (Z={z:+.2f})", flush=True)

    print(f"\n=== Track 2 Champion: Top6_999Q_Only Linear Probability Pool + Bayes Expected-MCC ===", flush=True)
    p_oofs = [q999_map[m][0] for m in TOP6_999Q_MODELS]
    p_tes = [q999_map[m][1] for m in TOP6_999Q_MODELS]
    t2_p_oof, t2_p_te = fit_nested_upgma5f_track2(p_oofs, p_tes, reg_oof, reg_te, data, geometric=False, max_ll_gap=0.030)
    t2_oof = bayes_expected_mcc_decode(t2_p_oof)
    t2_te = bayes_expected_mcc_decode(t2_p_te)

    q_final = evaluate_upgma7f_quad(reg_oof, data, probs_all=t2_p_oof, tier_pred=t2_oof)
    print(format_quad_line("WaveF_Ckpt6_FINAL", q_final), flush=True)
    ht, mh, hi, nov, iw = data["herg_tier"], np.isfinite(data["herg_tier"]), data["hi_iw_mask"], data["novel_idx"], data["test_iw"]
    hi_m = mh & hi
    nov_m = np.zeros(len(ht), dtype=bool); nov_m[nov] = True; nov_m &= mh
    print(
        f"  Track-2 MCC: All6509={matthews_corrcoef(ht[mh].astype(int), t2_oof[mh]):.4f} "
        f"| TestIW={matthews_corrcoef(ht[mh].astype(int), t2_oof[mh], sample_weight=iw[mh]):.4f} "
        f"| HiIW={matthews_corrcoef(ht[hi_m].astype(int), t2_oof[hi_m]):.4f} "
        f"| Nov824={matthews_corrcoef(ht[nov_m].astype(int), t2_oof[nov_m]):.4f}",
        flush=True,
    )
    print(
        f"  Track-2 LL : All6509={log_loss(ht[mh].astype(int), _norm_probs(t2_p_oof[mh]), labels=[0,1,2]):.4f} "
        f"| TestIW={log_loss(ht[mh].astype(int), _norm_probs(t2_p_oof[mh]), labels=[0,1,2], sample_weight=iw[mh]):.4f} "
        f"| HiIW={log_loss(ht[hi_m].astype(int), _norm_probs(t2_p_oof[hi_m]), labels=[0,1,2]):.4f} "
        f"| Nov824={log_loss(ht[nov_m].astype(int), _norm_probs(t2_p_oof[nov_m]), labels=[0,1,2]):.4f}",
        flush=True,
    )
    te_dist = np.bincount(t2_te, minlength=3) / len(t2_te)
    print(f"  test_2789 Tier dist = [0:{te_dist[0]*100:.1f}%, 1:{te_dist[1]*100:.1f}%, 2:{te_dist[2]*100:.1f}%]", flush=True)

    sub_reg = EXP_DIR / "submission" / "adme_rptec.csv"
    sub_clf = EXP_DIR / "submission" / "herg.csv"
    if sub_reg.exists() and sub_clf.exists():
        old_r = pd.read_csv(sub_reg)
        old_c = pd.read_csv(sub_clf)
        print("\n=== Diversity vs Previous Submission (`submission/*.csv`) ===", flush=True)
        for j, col in enumerate(ALL_REG_TARGETS[:4]):
            ov = np.log10(np.clip(old_r[col].to_numpy(dtype=np.float64), 1e-6, None)) if col in LOG10_TARGETS else old_r[col].to_numpy(dtype=np.float64)
            nv = reg_te[:, j]
            print(f"  {col:18s}: r={np.corrcoef(ov, nv)[0,1]:.4f} | mean_abs_diff={np.mean(np.abs(ov - nv)):.4f}", flush=True)
        ot = old_c["hERG_Tier"].to_numpy(dtype=int)
        print(f"  hERG_Tier agree   : {(ot == t2_te).mean()*100:.2f}% | Tier2 old={(ot==2).mean()*100:.1f}% -> new={(t2_te==2).mean()*100:.1f}%", flush=True)

    if args.export:
        print("\n=== Exporting Verified Wave-F Checkpoint #6 CSVs ===", flush=True)
        reg_df = pd.DataFrame({
            "SMILES": data["test_df"]["SMILES"].astype(str).to_numpy(),
            "Molecule_Name": data["test_df"]["Molecule_Name"].astype(str).to_numpy(),
            "HLM_CLint": np.power(10.0, np.clip(reg_te[:, 0], -3.0, 5.0)),
            "MDCK-MDR1_Papp": np.power(10.0, np.clip(reg_te[:, 1], -3.0, 3.0)),
            "PPB_fu": np.clip(np.power(10.0, reg_te[:, 2]), 1e-5, 1.0),
            "RPTEC_Cytotoxicity": np.clip(reg_te[:, 3], 0.0, 99.0),
        })
        save_and_verify_submissions(EXP_DIR / "submission", reg_df, t2_te.astype(int))
        print("Verified Checkpoint #6 CSVs written cleanly!", flush=True)


if __name__ == "__main__":
    main()
