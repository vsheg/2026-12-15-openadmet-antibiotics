"""Checkpoint #7 Builder — Clean Zero-Meta-Fit Restart on Checkpoint #3 (`0.67 / 0.45` LB).

ZERO meta-fitting, ZERO Logistic Bridge, ZERO QT on hERG/RPTEC, ZERO nested inner-OOF towers.
Combines the 4 orthogonal Checkpoint #3 families upgraded cleanly with 15/15 Boltz-2 + 5/5 Chai-1 + cf85 490-task:
  - F1 (Full-View cf85 Non-QT):    `ckpt3_full_cf85_clean_{causilo,kumo}` (`98.2%` CV + `100%` Full-Data Refit)
  - F2 (Clean Pure-3D CoFold v2):  `ckpt3_pure3d_clean_{causilo,kumo}` (`98.2%` CV + `100%` Full-Data Refit)
  - F3 (E2E Graph/Atom/GPS):       `ckpt3_atom_attn_v2`, `ckpt3_graphgps_v2`, `gnn_cotrain_ext_cofold`
  - F4 (E2E SMILES Transformer):   `ext_adme_molformer_ft_tta8`

Fixed weights (no OOF optimization):
  - Track 1 (`adme_rptec.csv`): 50% F1 + 20% F2 + 20% F3 + 10% F4
  - Track 2 (`herg.csv`):       45% F1 + 40% F2 (Causilo 999Q) + 7.5% F3 + 7.5% F4 -> zero-param Bayes Expected-MCC
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, matthews_corrcoef

from eval_leaderboard import bayes_expected_mcc_decode
from eval_utils import EXP_DIR, PREDS_DIR, evaluate_novel_oof, load_canonical_data
from src.submission import save_and_verify_submissions

SUB_DIR = EXP_DIR / "submission"


def _load(name: str) -> dict[str, np.ndarray]:
    z = np.load(PREDS_DIR / f"{name}.npz")
    return {k: z[k] for k in z.files}


def _reg_test(m: dict[str, np.ndarray]) -> np.ndarray:
    """50/50 average of 7-fold CV ensemble and 100% full-data refit when available."""
    if "test_pred_full" in m:
        return 0.5 * m["test_pred"].astype(np.float64) + 0.5 * m["test_pred_full"].astype(np.float64)
    return m["test_pred"].astype(np.float64)


def _prob_norm(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return pc / pc.sum(axis=1, keepdims=True)


def _prob_test(m: dict[str, np.ndarray]) -> np.ndarray:
    if "herg_probs_test_full" in m:
        return _prob_norm(0.5 * _prob_norm(m["herg_probs_test"]) + 0.5 * _prob_norm(m["herg_probs_test_full"]))
    return _prob_norm(m["herg_probs_test"])


def main() -> None:
    data = load_canonical_data()
    y_tier = data["herg_tier"][data["novel_idx"]]
    m_t = y_tier >= 0

    names = [
        "ckpt3_full_cf85_clean_causilo", "ckpt3_full_cf85_clean_kumo",
        "ckpt3_pure3d_clean_causilo", "ckpt3_pure3d_clean_kumo",
        "ckpt3_atom_attn_v2", "ckpt3_graphgps_v2", "gnn_cotrain_ext_cofold",
        "ext_adme_molformer_ft_tta8",
    ]
    M = {n: _load(n) for n in names}

    # Track 1: Fixed 50/20/20/10
    f1_o = 0.5 * (M["ckpt3_full_cf85_clean_causilo"]["oof_novel"] + M["ckpt3_full_cf85_clean_kumo"]["oof_novel"])
    f2_o = 0.5 * (M["ckpt3_pure3d_clean_causilo"]["oof_novel"] + M["ckpt3_pure3d_clean_kumo"]["oof_novel"])
    f3_o = (M["ckpt3_atom_attn_v2"]["oof_novel"] + M["ckpt3_graphgps_v2"]["oof_novel"] + M["gnn_cotrain_ext_cofold"]["oof_novel"]) / 3.0
    f4_o = M["ext_adme_molformer_ft_tta8"]["oof_novel"]
    oof_t1 = 0.50 * f1_o + 0.20 * f2_o + 0.20 * f3_o + 0.10 * f4_o

    f1_t = 0.5 * (_reg_test(M["ckpt3_full_cf85_clean_causilo"]) + _reg_test(M["ckpt3_full_cf85_clean_kumo"]))
    f2_t = 0.5 * (_reg_test(M["ckpt3_pure3d_clean_causilo"]) + _reg_test(M["ckpt3_pure3d_clean_kumo"]))
    f3_t = (_reg_test(M["ckpt3_atom_attn_v2"]) + _reg_test(M["ckpt3_graphgps_v2"]) + _reg_test(M["gnn_cotrain_ext_cofold"])) / 3.0
    f4_t = _reg_test(M["ext_adme_molformer_ft_tta8"])
    te_t1 = 0.50 * f1_t + 0.20 * f2_t + 0.20 * f3_t + 0.10 * f4_t

    r = evaluate_novel_oof(oof_t1, data)
    print(
        f"Track 1 (Ckpt7 Zero-Meta 50/20/20/10) | Nov824 MA-RAE={r['MA_RAE']:.4f} ± {r['MA_RAE_boot_se']:.4f} "
        f"(HLM={r['HLM_CLint']:.4f} MDCK={r['MDCK-MDR1_Papp']:.4f} PPB={r['PPB_fu']:.4f} RPTEC={r['RPTEC_Cytotoxicity']:.4f} hERG={r['hERG_Inhibition']:.4f})",
        flush=True,
    )

    # Track 2: Fixed 45/40/7.5/7.5 -> zero-parameter Bayes Expected-MCC
    p1_o = 0.5 * (_prob_norm(M["ckpt3_full_cf85_clean_causilo"]["herg_probs_novel"]) + _prob_norm(M["ckpt3_full_cf85_clean_kumo"]["herg_probs_novel"]))
    p2_o = _prob_norm(M["ckpt3_pure3d_clean_causilo"]["herg_probs_novel"])
    p3_o = (_prob_norm(M["ckpt3_atom_attn_v2"]["herg_probs_novel"]) + _prob_norm(M["ckpt3_graphgps_v2"]["herg_probs_novel"]) + _prob_norm(M["gnn_cotrain_ext_cofold"]["herg_probs_novel"])) / 3.0
    p4_o = _prob_norm(M["ext_adme_molformer_ft_tta8"]["herg_probs_novel"])
    po_t2 = _prob_norm(0.45 * p1_o + 0.40 * p2_o + 0.075 * p3_o + 0.075 * p4_o)

    p1_t = 0.5 * (_prob_test(M["ckpt3_full_cf85_clean_causilo"]) + _prob_test(M["ckpt3_full_cf85_clean_kumo"]))
    p2_t = _prob_test(M["ckpt3_pure3d_clean_causilo"])
    p3_t = (_prob_test(M["ckpt3_atom_attn_v2"]) + _prob_test(M["ckpt3_graphgps_v2"]) + _prob_test(M["gnn_cotrain_ext_cofold"])) / 3.0
    p4_t = _prob_test(M["ext_adme_molformer_ft_tta8"])
    pt_t2 = _prob_norm(0.45 * p1_t + 0.40 * p2_t + 0.075 * p3_t + 0.075 * p4_t)

    ll = float(log_loss(y_tier[m_t].astype(int), po_t2[m_t], labels=[0, 1, 2]))
    bmcc = float(matthews_corrcoef(y_tier[m_t].astype(int), bayes_expected_mcc_decode(po_t2[m_t])))
    tier_te = bayes_expected_mcc_decode(pt_t2).astype(np.int64)
    tc = np.bincount(tier_te, minlength=3).tolist()
    pct = [round(100.0 * c / len(tier_te), 1) for c in tc]
    print(f"Track 2 (Ckpt7 Zero-Meta 45/40/15 BMCC) | Nov824 LL={ll:.4f} | BayesMCC={bmcc:.4f} | Test tiers={tc} ({pct}%)", flush=True)

    adme_te = {
        "HLM_CLint": np.power(10.0, te_t1[:, 0]),
        "MDCK-MDR1_Papp": np.power(10.0, te_t1[:, 1]),
        "PPB_fu": np.clip(np.power(10.0, te_t1[:, 2]), 1e-6, 1.0),
        "RPTEC_Cytotoxicity": np.clip(te_t1[:, 3], 0.0, 99.0),
    }
    save_and_verify_submissions(SUB_DIR, adme_te, tier_te)


if __name__ == "__main__":
    main()
