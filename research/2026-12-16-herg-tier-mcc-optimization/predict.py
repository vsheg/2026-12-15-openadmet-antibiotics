"""Generate and strictly verify Track 2 (hERG_Tier) + Track 1 (carried-forward) submissions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL, MODELS_DIR, RAW_DATA_DIR, SMILES_COL, SUBMISSION_REGRESSION_TARGETS
from src.features import load_or_build_features
from src.resources import wait_for_resources
from src.submission import save_and_verify_submissions

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from postproc import (
    apply_class_multipliers,
    apply_scalar_thresholds,
    apply_temperature,
    ordinal_to_3class_probs,
)
from sibling_heads import predict_sibling_herg_test
from train import (
    MODEL_DIR,
    _logit_features,
    build_tabular_matrix,
    predict_chemprop_test,
)

DEFAULT_ADME_SOURCE = (
    EXP_DIR.parent / "2026-12-16-chemprop-mae-rdkit2d-chemeleon" / "submission" / "adme_rptec.csv"
)


def _avg_temp_cal(probs: np.ndarray, temps: list[float]) -> np.ndarray:
    return np.mean([apply_temperature(probs, float(t)) for t in temps], axis=0)


def _avg_reg2p(vals: np.ndarray, fold_models: list) -> np.ndarray:
    x = vals[:, None]
    return np.mean([clf.predict_proba(sc.transform(x)) for sc, clf in fold_models], axis=0)


def predict_all_heads(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    X_te = {
        "cnt": build_tabular_matrix(feats, "cnt", "test"),
        "bin": build_tabular_matrix(feats, "bin", "test"),
    }

    # 1. Chemprop multiclass 5-fold ensemble
    cp_dir = MODEL_DIR / "chemprop_best"
    cp_meta = json.loads((cp_dir / "best_config.json").read_text())
    wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=85.0)
    cp_probs = predict_chemprop_test(cp_dir, cp_meta["best_cfg"]["feature_set"])

    # 2. GBDT multiclass 5-fold ensembles
    mc_art = joblib.load(MODEL_DIR / "gbdt_mc_models.joblib")
    lgb_mc_probs = np.mean(
        [m.predict_proba(X_te[mc_art["lgb_params"]["morgan_type"]]) for m in mc_art["lgb_models"]],
        axis=0,
    )
    cb_mc_probs = np.mean(
        [m.predict_proba(X_te[mc_art["cb_params"]["morgan_type"]]) for m in mc_art["cb_models"]],
        axis=0,
    )

    # 3. Ordinal binary 5-fold ensembles
    ord_art = joblib.load(MODEL_DIR / "ordinal_models.joblib")
    lgb_x = X_te[ord_art["lgb_params"]["morgan_type"]]
    cb_x = X_te[ord_art["cb_params"]["morgan_type"]]
    lgb_q1 = np.mean([m.predict_proba(lgb_x)[:, 1] for m in ord_art["lgb_models"]["ge30"]], axis=0)
    lgb_q2 = np.mean([m.predict_proba(lgb_x)[:, 1] for m in ord_art["lgb_models"]["ge70"]], axis=0)
    cb_q1 = np.mean([m.predict_proba(cb_x)[:, 1] for m in ord_art["cb_models"]["ge30"]], axis=0)
    cb_q2 = np.mean([m.predict_proba(cb_x)[:, 1] for m in ord_art["cb_models"]["ge70"]], axis=0)

    # 4. Regression 5-fold ensembles
    reg_art = joblib.load(MODEL_DIR / "regression_models.joblib")
    lgb_reg = np.mean(
        [m.predict(X_te[reg_art["lgb_params"]["morgan_type"]]) for m in reg_art["lgb_models"]],
        axis=0,
    )
    cb_reg = np.mean(
        [m.predict(X_te[reg_art["cb_params"]["morgan_type"]]) for m in reg_art["cb_models"]],
        axis=0,
    )

    # 5. Read-only orthogonal sibling families (CheMeleon MT, Pretrained Emb, Tanimoto SVR)
    sib = predict_sibling_herg_test()

    return {
        "cp_mc": cp_probs,
        "lgb_mc": lgb_mc_probs,
        "cb_mc": cb_mc_probs,
        "lgb_q1": lgb_q1,
        "lgb_q2": lgb_q2,
        "cb_q1": cb_q1,
        "cb_q2": cb_q2,
        "lgb_reg": lgb_reg,
        "cb_reg": cb_reg,
        "chemeleon_mt": sib["chemeleon_mt"],
        "emb_blend": sib["emb_blend"],
        "tanimoto_svr": sib["tanimoto_svr"],
    }


def decode_winner(heads: dict[str, np.ndarray], art: dict) -> np.ndarray:
    cals = art["fold_calibrators"]
    cp_cal = _avg_temp_cal(heads["cp_mc"], cals["cp_temp"])
    lgb_cal = _avg_temp_cal(heads["lgb_mc"], cals["lgb_temp"])
    cb_cal = _avg_temp_cal(heads["cb_mc"], cals["cb_temp"])
    lgb_ord_cal = _avg_temp_cal(
        ordinal_to_3class_probs(heads["lgb_q1"], heads["lgb_q2"]), art["ord_lgb_temps"]
    )
    cb_ord_cal = _avg_temp_cal(
        ordinal_to_3class_probs(heads["cb_q1"], heads["cb_q2"]), art["ord_cb_temps"]
    )
    lgb_reg_p = _avg_reg2p(heads["lgb_reg"], art["reg2p_lgb_folds"])
    cb_reg_p = _avg_reg2p(heads["cb_reg"], art["reg2p_cb_folds"])

    prob_heads = [cp_cal, lgb_cal, cb_cal, lgb_ord_cal, cb_ord_cal, lgb_reg_p, cb_reg_p]

    w_dict = art["prob_blend_weights"]
    weights = np.array([w_dict[name] for name in art["head_names"]], dtype=np.float64)
    weights /= weights.sum()
    blend_probs = np.tensordot(weights, np.stack(prob_heads, axis=0), axes=(0, 0))

    sib_probs = [_avg_reg2p(heads[sn], art["sib_reg2p_folds"][sn]) for sn in art["sib_names"]]
    xf_prob_heads = [*prob_heads, *sib_probs]
    xf_w_dict = art["xf_prob_blend_weights"]
    xf_weights = np.array([xf_w_dict[name] for name in art["xf_head_names"]], dtype=np.float64)
    xf_weights /= xf_weights.sum()
    xf_blend_probs = np.tensordot(xf_weights, np.stack(xf_prob_heads, axis=0), axes=(0, 0))

    stack_X = np.column_stack(
        [
            _logit_features(prob_heads[:5]),
            heads["lgb_q1"],
            heads["lgb_q2"],
            heads["cb_q1"],
            heads["cb_q2"],
            heads["lgb_reg"],
            heads["cb_reg"],
        ]
    )
    stack_probs = np.mean(
        [clf.predict_proba(sc.transform(stack_X)) for sc, clf in art["stacker_folds"]], axis=0
    )

    wp = art["winner_params"]
    mode = wp.get("mode", "")
    winner = art["winner_name"]

    if mode == "xf_prob_blend":
        return apply_class_multipliers(xf_blend_probs, wp["mult"]["m1"], wp["mult"]["m2"])
    if mode == "xf_prob_blend_raw":
        return np.argmax(xf_blend_probs, axis=1).astype(int)
    if mode == "xf_prob_blend_exp":
        exp_t = xf_blend_probs[:, 1] + 2.0 * xf_blend_probs[:, 2]
        return apply_scalar_thresholds(exp_t, wp["thresh"]["t1"], wp["thresh"]["t2"])
    if mode == "xf_reg_ens":
        reg_ens = (
            0.35 * heads["chemeleon_mt"]
            + 0.25 * heads["emb_blend"]
            + 0.20 * heads["tanimoto_svr"]
            + 0.10 * heads["lgb_reg"]
            + 0.10 * heads["cb_reg"]
        )
        return apply_scalar_thresholds(reg_ens, wp["thresh"]["t1"], wp["thresh"]["t2"])
    if mode == "prob_blend":
        return apply_class_multipliers(blend_probs, wp["mult"]["m1"], wp["mult"]["m2"])
    if mode == "prob_blend_raw":
        return np.argmax(blend_probs, axis=1).astype(int)
    if mode == "prob_blend_exp":
        exp_t = blend_probs[:, 1] + 2.0 * blend_probs[:, 2]
        return apply_scalar_thresholds(exp_t, wp["thresh"]["t1"], wp["thresh"]["t2"])
    if mode == "stacker":
        return apply_class_multipliers(stack_probs, wp["mult"]["m1"], wp["mult"]["m2"])
    if mode == "stacker_raw":
        return np.argmax(stack_probs, axis=1).astype(int)
    raise ValueError(f"Unsupported winner decoding mode: winner={winner}, mode={mode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate verified submissions for hERG MCC experiment."
    )
    parser.add_argument("--adme-source", type=Path, default=DEFAULT_ADME_SOURCE)
    args = parser.parse_args()

    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    assert args.adme_source.exists(), f"Track 1 ADME source CSV not found: {args.adme_source}"
    adme_df = pd.read_csv(args.adme_source)
    assert len(adme_df) == len(test_df), (
        f"Row mismatch in ADME source: {len(adme_df)} vs {len(test_df)}"
    )
    assert (adme_df[ID_COL].to_numpy() == test_df[ID_COL].to_numpy()).all(), (
        "ID mismatch in ADME source!"
    )
    assert (adme_df[SMILES_COL].to_numpy() == test_df[SMILES_COL].to_numpy()).all(), (
        "SMILES mismatch in ADME source!"
    )

    feats = load_or_build_features()
    heads = predict_all_heads(feats)
    art = joblib.load(MODEL_DIR / "fusion_artifacts.joblib")
    herg_tiers = decode_winner(heads, art)

    counts = {int(c): int((herg_tiers == c).sum()) for c in (0, 1, 2)}
    pcts = {c: round(100.0 * v / len(herg_tiers), 2) for c, v in counts.items()}
    print(f"Winner strategy: {art['winner_name']}")
    print(f"Predicted test hERG_Tier counts: {counts} ({pcts}%)")
    if "expected_test_tier_counts" in art:
        exp_c = art["expected_test_tier_counts"]
        print(f"Expected test counts from train.py: {exp_c}")
        assert counts == exp_c, f"Reproducibility mismatch! {counts} vs {exp_c}"

    adme_preds = {col: adme_df[col].to_numpy(dtype=float) for col in SUBMISSION_REGRESSION_TARGETS}
    save_and_verify_submissions(EXP_DIR / "submission", adme_preds, herg_tiers)
    _ = MODELS_DIR


if __name__ == "__main__":
    main()
