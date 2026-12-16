import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

EXP_DIR = Path(__file__).resolve().parent
PROJ_ROOT = EXP_DIR.parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from kernels import (
    LINEAR_FP_TYPES,
    assemble_linear_features,
    build_fp_kernels,
    combined_kernel,
    get_linear_fp_block,
)

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import derive_herg_tier
from src.resources import wait_for_resources
from src.submission import save_and_verify_submissions

MODEL_OUT_DIR = MODELS_DIR / "tanimoto_kernel_svr_gp"
SUB_DIR = EXP_DIR / "submission"
REG_FAMILIES = ["svr", "krr", "ridge", "huber"]


def main() -> None:
    wait_for_resources(max_ram_pct=80.0)
    payload = joblib.load(MODEL_OUT_DIR / "artifacts.joblib")
    feats = load_or_build_features()
    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    n_test = len(test_df)
    n_folds = len(payload["fold_scalers_2d"])
    n_2d = payload["n_2d"]

    # Precompute test-vs-train Tanimoto kernels and linear FP blocks
    k_tan_te = build_fp_kernels(feats, "test", "train")
    lin_fp_te = {
        fp_type: get_linear_fp_block(feats, "test", fp_type) for fp_type in LINEAR_FP_TYPES
    }

    # Precompute per-fold standardized test RDKit 2D descriptors & sqeuclidean distances to tv
    fold_te_ctx = []
    for k in range(n_folds):
        scaler = payload["fold_scalers_2d"][k]
        tv_idx = payload["fold_tv_idx"][k]
        z_tv = np.clip(scaler.transform(feats["train_rdkit2d"][tv_idx]), -10.0, 10.0).astype(
            np.float32
        )
        z_te = np.clip(scaler.transform(feats["test_rdkit2d"]), -10.0, 10.0).astype(np.float32)
        d_te_tv = pairwise_distances(z_te, z_tv, metric="sqeuclidean").astype(np.float32)
        fold_te_ctx.append({"z_te": z_te, "d_te_tv": d_te_tv})

    # 1. Predict all regression targets across all 4 families (5-fold mean in training scale)
    test_reg: dict[str, dict[str, np.ndarray]] = {f: {} for f in REG_FAMILIES}
    for family in REG_FAMILIES:
        for target in REGRESSION_TARGETS:
            params = payload["best_params"][family][target]
            fold_preds = []
            for k in range(n_folds):
                art = payload["reg_models"][family][target][k]
                model = art["model"]
                if family in ("svr", "krr"):
                    k_mat = k_tan_te[params["fp_kernel"]][:, art["tr_valid"]]
                    d_te = fold_te_ctx[k]["d_te_tv"][:, art["m_tr"]]
                    k_te = combined_kernel(k_mat, d_te, n_2d, params["w"], params["gamma_scale"])
                    p_s = k_te @ model.dual_coef_ if family == "krr" else model.predict(k_te)
                else:
                    x_te = assemble_linear_features(
                        lin_fp_te[params["fp_type"]], fold_te_ctx[k]["z_te"], params["w_fp"]
                    )
                    p_s = model.predict(x_te)
                fold_preds.append(p_s * art["y_std"] + art["y_mean"])
            test_reg[family][target] = np.mean(fold_preds, axis=0)

    # Compute blended regression predictions
    test_reg["blend_svr_krr"] = {}
    test_reg["blend_all_4"] = {}
    for target in REGRESSION_TARGETS:
        wk = payload["blend_weights_kern"][target]
        test_reg["blend_svr_krr"][target] = (
            wk["svr"] * test_reg["svr"][target] + wk["krr"] * test_reg["krr"][target]
        )
        wa = payload["blend_weights_all"][target]
        test_reg["blend_all_4"][target] = sum(wa[f] * test_reg[f][target] for f in REG_FAMILIES)

    # 2. Predict hERG classification (SVC & LogisticRegression) across 5 folds
    test_cls_proba: dict[str, np.ndarray] = {}
    test_cls_votes: dict[str, np.ndarray] = {}
    for cls_fam in ("svc", "logreg"):
        params = payload["best_params"][cls_fam]["hERG_Tier"]
        probas = []
        votes = np.zeros((n_test, 3), dtype=int)
        for k in range(n_folds):
            art = payload["cls_models"][cls_fam][k]
            if cls_fam == "svc":
                k_mat = k_tan_te[params["fp_kernel"]][:, art["tr_valid"]]
                d_te = fold_te_ctx[k]["d_te_tv"][:, art["m_tr"]]
                k_te = combined_kernel(k_mat, d_te, n_2d, params["w"], params["gamma_scale"])
                raw_p = art["raw_model"].predict(k_te).astype(int)
                prob = art["cal_model"].predict_proba(k_te)
            else:
                x_te = assemble_linear_features(
                    lin_fp_te[params["fp_type"]], fold_te_ctx[k]["z_te"], params["w_fp"]
                )
                raw_p = art["model"].predict(x_te).astype(int)
                prob = art["model"].predict_proba(x_te)
            probas.append(prob)
            for idx, c in enumerate(raw_p):
                votes[idx, c] += 1
        test_cls_proba[cls_fam] = np.mean(probas, axis=0)
        test_cls_votes[cls_fam] = np.argmax(votes, axis=1)

    # Save per-family test predictions (training scale) for downstream ensembling
    by_fam_df = test_df[[ID_COL, SMILES_COL]].copy()
    for fam in (*REG_FAMILIES, "blend_svr_krr", "blend_all_4"):
        for target in REGRESSION_TARGETS:
            by_fam_df[f"{fam}__{target}"] = test_reg[fam][target]
    for cls_fam in ("svc", "logreg"):
        by_fam_df[f"{cls_fam}__hERG_Tier_vote"] = test_cls_votes[cls_fam]
        for c in range(3):
            by_fam_df[f"{cls_fam}__hERG_prob_{c}"] = test_cls_proba[cls_fam][:, c]
    by_fam_df.to_csv(MODEL_OUT_DIR / "test_predictions_by_family.csv", index=False)

    # 3. Assemble final Track 1 (linear training units!) & Track 2 predictions
    t1_name = payload["best_track1_name"]
    adme_preds: dict[str, np.ndarray] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        vals = test_reg[t1_name][col]
        adme_preds[col] = np.power(10.0, vals) if col in LOG10_TARGETS else vals

    t2_cfg = payload["best_track2_cfg"]
    if t2_cfg["type"] == "reg_thresh":
        inh = test_reg[t2_cfg["source"]]["hERG_Inhibition"]
        herg_tiers = derive_herg_tier(inh, t2_cfg["t1"], t2_cfg["t2"])
    elif t2_cfg["type"] == "cls_raw":
        herg_tiers = test_cls_votes[t2_cfg["source"]]
    elif t2_cfg["type"] == "cls_proba":
        proba = test_cls_proba[t2_cfg["source"]]
        herg_tiers = np.argmax(proba * np.array([1.0, t2_cfg["m1"], t2_cfg["m2"]]), axis=1)
    elif t2_cfg["type"] == "hybrid":
        inh = test_reg[t2_cfg["reg_source"]]["hERG_Inhibition"]
        proba = test_cls_proba[t2_cfg["cls_source"]]
        svc_score = 50.0 * (proba[:, 1] + 2.0 * proba[:, 2])
        fused = t2_cfg["alpha"] * svc_score + (1.0 - t2_cfg["alpha"]) * inh
        herg_tiers = derive_herg_tier(fused, t2_cfg["t1"], t2_cfg["t2"])
    else:
        raise ValueError(f"Unknown Track 2 config type: {t2_cfg}")

    print(f"Generating submission using Track 1={t1_name}, Track 2={payload['best_track2_name']}")
    adme_path, herg_path = save_and_verify_submissions(SUB_DIR, adme_preds, herg_tiers)

    # Print quick distribution sanity summary
    adme_sub = pd.read_csv(adme_path)
    herg_sub = pd.read_csv(herg_path)
    print("\nSubmission sanity summary:")
    for col in SUBMISSION_REGRESSION_TARGETS:
        s = adme_sub[col]
        print(f"  {col:20s}: min={s.min():.4g}, med={s.median():.4g}, max={s.max():.4g}")
    print("  hERG_Tier counts:", herg_sub["hERG_Tier"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
