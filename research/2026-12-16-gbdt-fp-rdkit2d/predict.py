import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    REGRESSION_TARGETS,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import derive_herg_tier
from src.submission import save_and_verify_submissions

EXP_DIR = Path(__file__).resolve().parent
MODEL_OUT_DIR = MODELS_DIR / "gbdt_fp_rdkit2d"
SUB_DIR = EXP_DIR / "submission"


def build_test_features(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "cnt": np.hstack([feats["test_morgan_cnt"], feats["test_maccs"], feats["test_rdkit2d"]]),
        "bin": np.hstack([feats["test_morgan_bin"], feats["test_maccs"], feats["test_rdkit2d"]]),
    }


def predict_submissions() -> None:
    config = json.loads((MODEL_OUT_DIR / "config.json").read_text())
    n_folds = int(config["n_folds"])
    feats = load_or_build_features()
    X_test_map = build_test_features(feats)
    n_test = len(X_test_map["cnt"])

    X_lgb_reg = X_test_map[config["lgb_reg_params"]["morgan_type"]]
    X_lgb_cls = X_test_map[config["lgb_cls_params"]["morgan_type"]]
    X_cb_reg = X_test_map[config["cb_reg_params"]["morgan_type"]]
    X_cb_cls = X_test_map[config["cb_cls_params"]["morgan_type"]]

    lgb_preds: dict[str, np.ndarray] = {}
    cb_preds: dict[str, np.ndarray] = {}
    for target in REGRESSION_TARGETS:
        lgb_fold_preds = np.zeros((n_folds, n_test), dtype=float)
        cb_fold_preds = np.zeros((n_folds, n_test), dtype=float)
        for k in range(n_folds):
            lgb_m = joblib.load(MODEL_OUT_DIR / f"lgb_{target}_fold{k}.joblib")
            lgb_fold_preds[k] = lgb_m.predict(X_lgb_reg)

            cb_m = CatBoostRegressor()
            cb_m.load_model(str(MODEL_OUT_DIR / f"cb_{target}_fold{k}.cbm"))
            cb_fold_preds[k] = cb_m.predict(X_cb_reg)

        lgb_preds[target] = lgb_fold_preds.mean(axis=0)
        cb_preds[target] = cb_fold_preds.mean(axis=0)

    # Track 1: blend on evaluation scale (log10 for LOG10_TARGETS), then invert to linear units
    weights = config["track1_lgb_weights"]
    adme_linear: dict[str, np.ndarray] = {}
    for target in SUBMISSION_REGRESSION_TARGETS:
        w = float(weights[target])
        blended = w * lgb_preds[target] + (1.0 - w) * cb_preds[target]
        if target in LOG10_TARGETS:
            adme_linear[target] = np.power(10.0, blended)
        else:
            adme_linear[target] = blended

    # Track 2: predict hERG_Tier probabilities and apply selected winning strategy
    lgb_probs = np.zeros((n_folds, n_test, 3), dtype=float)
    cb_probs = np.zeros((n_folds, n_test, 3), dtype=float)
    for k in range(n_folds):
        lgb_c = joblib.load(MODEL_OUT_DIR / f"lgb_hERG_Tier_fold{k}.joblib")
        lgb_probs[k] = lgb_c.predict_proba(X_lgb_cls)

        cb_c = CatBoostClassifier()
        cb_c.load_model(str(MODEL_OUT_DIR / f"cb_hERG_Tier_fold{k}.cbm"))
        cb_probs[k] = cb_c.predict_proba(X_cb_cls)

    lgb_prob_mean = lgb_probs.mean(axis=0)
    cb_prob_mean = cb_probs.mean(axis=0)
    blend_prob_mean = 0.5 * lgb_prob_mean + 0.5 * cb_prob_mean

    meta = config["track2_meta"]
    source = meta["source"]
    if meta["method"] == "direct_cls":
        probs_lookup = {"lgb": lgb_prob_mean, "cb": cb_prob_mean, "blend_50_50": blend_prob_mean}
        probs = probs_lookup[source]
        if meta["postproc"] == "nested_cv_multipliers":
            mult = np.array([1.0, float(meta["m1"]), float(meta["m2"])])
            herg_tiers = (probs * mult).argmax(axis=1)
        else:
            herg_tiers = probs.argmax(axis=1)
    else:
        inh_lookup = {
            "lgb": lgb_preds["hERG_Inhibition"],
            "cb": cb_preds["hERG_Inhibition"],
            "blend_50_50": 0.5 * lgb_preds["hERG_Inhibition"] + 0.5 * cb_preds["hERG_Inhibition"],
        }
        inh = inh_lookup[source]
        herg_tiers = derive_herg_tier(inh, float(meta["t1"]), float(meta["t2"]))

    save_and_verify_submissions(SUB_DIR, adme_linear, herg_tiers)

    # Sanity check summary statistics
    adme_df = pd.read_csv(SUB_DIR / "adme_rptec.csv")
    herg_df = pd.read_csv(SUB_DIR / "herg.csv")
    print("\n=== Submission Summary Statistics ===")
    for col in SUBMISSION_REGRESSION_TARGETS:
        s = adme_df[col]
        print(f"  {col:20s}: min={s.min():.4g}, med={s.median():.4g}, max={s.max():.4g}")
    counts = herg_df["hERG_Tier"].value_counts().sort_index().to_dict()
    props = {k: f"{100.0 * v / len(herg_df):.1f}%" for k, v in counts.items()}
    print(f"  hERG_Tier ({config['track2_strategy']}): counts={counts}, shares={props}")


if __name__ == "__main__":
    predict_submissions()
