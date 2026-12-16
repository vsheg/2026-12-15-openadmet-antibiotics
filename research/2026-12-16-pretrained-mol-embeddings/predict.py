import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from train import (
    MODEL_OUT_DIR,
    MulticlassMLP,
    MultitaskMLP,
    build_feature_matrix,
    extract_or_load_embeddings,
    log_resources,
)

from src.config import (
    LOG10_TARGETS,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import derive_herg_tier
from src.submission import save_and_verify_submissions

torch.set_num_threads(4)


def predict_linear(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> dict[str, np.ndarray]:
    ckpt = joblib.load(MODEL_OUT_DIR / "linear_models.joblib")
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], params["use_rdkit2d"], split="test"
    )
    preds = {col: np.zeros(len(x_te), dtype=np.float64) for col in REGRESSION_TARGETS}
    n_folds = len(ckpt["folds"])
    for fold_d in ckpt["folds"]:
        x_s = np.clip(fold_d["scaler"].transform(x_te).astype(np.float32), -10.0, 10.0)
        for col in REGRESSION_TARGETS:
            preds[col] += fold_d["models"][col].predict(x_s) / n_folds
    return preds


def predict_mlp(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> dict[str, np.ndarray]:
    ckpt = torch.load(MODEL_OUT_DIR / "mlp_models.pt", map_location="cpu", weights_only=False)
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], params["use_rdkit2d"], split="test"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_folds = len(ckpt["folds"])
    pred_mat = np.zeros((len(x_te), len(REGRESSION_TARGETS)), dtype=np.float64)

    for fold_d in ckpt["folds"]:
        x_s = (x_te - fold_d["scaler_mean"]) / np.where(
            fold_d["scaler_scale"] == 0, 1.0, fold_d["scaler_scale"]
        )
        x_s = np.clip(x_s.astype(np.float32), -10.0, 10.0)
        x_t = torch.from_numpy(x_s).to(device)
        n_seeds = len(fold_d["models"])
        for m_d in fold_d["models"]:
            model = MultitaskMLP(
                in_dim=ckpt["in_dim"],
                hidden_dim=params["hidden_dim"],
                num_layers=params["num_layers"],
                dropout=params["dropout"],
                out_dim=len(REGRESSION_TARGETS),
            ).to(device)
            model.load_state_dict({k: v.to(device) for k, v in m_d["state_dict"].items()})
            model.eval()
            with torch.no_grad():
                out = model(x_t).cpu().numpy() * m_d["t_mad"] + m_d["t_mean"]
            pred_mat += out / (n_folds * n_seeds)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {col: pred_mat[:, j] for j, col in enumerate(REGRESSION_TARGETS)}


def predict_lgbm(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> dict[str, np.ndarray]:
    ckpt = joblib.load(MODEL_OUT_DIR / "lgbm_models.joblib")
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], use_rdkit2d=True, split="test"
    )
    preds = {col: np.zeros(len(x_te), dtype=np.float64) for col in REGRESSION_TARGETS}
    n_folds = len(ckpt["folds"])
    for fold_d in ckpt["folds"]:
        x_s = fold_d["scaler"].transform(x_te).astype(np.float32)
        for col in REGRESSION_TARGETS:
            preds[col] += fold_d["models"][col].predict(x_s) / n_folds
    return preds


def predict_herg_logreg(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> np.ndarray:
    ckpt = joblib.load(MODEL_OUT_DIR / "herg_logreg_models.joblib")
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], params["use_rdkit2d"], split="test"
    )
    probs = np.zeros((len(x_te), 3), dtype=np.float64)
    n_folds = len(ckpt["folds"])
    for fold_d in ckpt["folds"]:
        x_s = np.clip(fold_d["scaler"].transform(x_te).astype(np.float32), -10.0, 10.0)
        probs += fold_d["model"].predict_proba(x_s) / n_folds
    return probs


def predict_herg_mlp(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> np.ndarray:
    ckpt = torch.load(MODEL_OUT_DIR / "herg_mlp_models.pt", map_location="cpu", weights_only=False)
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], params["use_rdkit2d"], split="test"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs = np.zeros((len(x_te), 3), dtype=np.float64)
    n_folds = len(ckpt["folds"])

    for fold_d in ckpt["folds"]:
        x_s = (x_te - fold_d["scaler_mean"]) / np.where(
            fold_d["scaler_scale"] == 0, 1.0, fold_d["scaler_scale"]
        )
        x_s = np.clip(x_s.astype(np.float32), -10.0, 10.0)
        x_t = torch.from_numpy(x_s).to(device)
        n_seeds = len(fold_d["models"])
        for m_d in fold_d["models"]:
            model = MulticlassMLP(
                in_dim=ckpt["in_dim"],
                hidden_dim=params["hidden_dim"],
                num_layers=params["num_layers"],
                dropout=params["dropout"],
                num_classes=3,
            ).to(device)
            model.load_state_dict({k: v.to(device) for k, v in m_d["state_dict"].items()})
            model.eval()
            with torch.no_grad():
                p = torch.softmax(model(x_t), dim=1).cpu().numpy()
            probs += p / (n_folds * n_seeds)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


def predict_herg_lgbm(embs: dict[str, np.ndarray], te_rdkit2d: np.ndarray) -> np.ndarray:
    ckpt = joblib.load(MODEL_OUT_DIR / "herg_lgbm_models.joblib")
    params = ckpt["params"]
    x_te = build_feature_matrix(
        embs, te_rdkit2d, params["emb_source"], use_rdkit2d=True, split="test"
    )
    probs = np.zeros((len(x_te), 3), dtype=np.float64)
    n_folds = len(ckpt["folds"])
    for fold_d in ckpt["folds"]:
        x_s = fold_d["scaler"].transform(x_te).astype(np.float32)
        probs += fold_d["model"].predict_proba(x_s) / n_folds
    return probs


def main() -> None:
    log_resources("predict_start", need_gpu=True)
    train_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_raw = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    rdkit_feats = load_or_build_features()
    te_rdkit2d = rdkit_feats["test_rdkit2d"]
    embs = extract_or_load_embeddings(
        train_raw[SMILES_COL].tolist(),
        test_raw[SMILES_COL].tolist(),
        recompute=False,
    )
    blend_cfg = json.loads((MODEL_OUT_DIR / "blend_config.json").read_text())

    # Regression head predictions (log10 space for LOG10_TARGETS, linear for LINEAR_TARGETS)
    head_preds = {
        "linear": predict_linear(embs, te_rdkit2d),
        "mlp": predict_mlp(embs, te_rdkit2d),
        "lgbm": predict_lgbm(embs, te_rdkit2d),
    }

    reg_weights = blend_cfg["reg_weights"]
    blended_reg: dict[str, np.ndarray] = {}
    for col in REGRESSION_TARGETS:
        blended_reg[col] = sum(reg_weights[col][h] * head_preds[h][col] for h in head_preds)

    # Convert Track 1 targets back to linear training units
    adme_linear: dict[str, np.ndarray] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        if col in LOG10_TARGETS:
            adme_linear[col] = np.power(10.0, blended_reg[col])
        else:
            adme_linear[col] = blended_reg[col]

    # Track 2 hERG_Tier prediction following winning strategy
    t2_cfg = blend_cfg["track2_config"]
    mc_probs_dict = {
        "herg_logreg": predict_herg_logreg(embs, te_rdkit2d),
        "herg_mlp": predict_herg_mlp(embs, te_rdkit2d),
        "herg_lgbm": predict_herg_lgbm(embs, te_rdkit2d),
    }
    mc_w = blend_cfg["mc_prob_weights"]
    mc_blend_probs = sum(mc_w[k] * mc_probs_dict[k] for k in mc_probs_dict)

    reg_blend_w = blend_cfg["reg_blend_weights_nested"]["hERG_Inhibition"]
    reg_blend_herg = sum(reg_blend_w[h] * head_preds[h]["hERG_Inhibition"] for h in head_preds)
    reg_sources = {
        "reg_linear": head_preds["linear"]["hERG_Inhibition"],
        "reg_mlp": head_preds["mlp"]["hERG_Inhibition"],
        "reg_lgbm": head_preds["lgbm"]["hERG_Inhibition"],
        "reg_blend": reg_blend_herg,
    }
    mc_sources = {**mc_probs_dict, "mc_blend": mc_blend_probs}

    mode = t2_cfg["mode"]
    if mode == "regression_threshold":
        scores = reg_sources[t2_cfg["source"]]
        herg_tiers = derive_herg_tier(scores, t2_cfg["t1"], t2_cfg["t2"])
    elif mode == "multiclass_prob":
        probs = mc_sources[t2_cfg["source"]]
        mult = np.asarray(t2_cfg["multipliers"], dtype=np.float64)
        herg_tiers = (probs * mult).argmax(axis=1).astype(int)
    elif mode == "hybrid_reg_mc":
        exp_tier = mc_blend_probs[:, 1] + 2.0 * mc_blend_probs[:, 2]
        r_z = (reg_blend_herg - t2_cfg["reg_mean"]) / t2_cfg["reg_std"]
        e_z = (exp_tier - t2_cfg["exp_mean"]) / t2_cfg["exp_std"]
        score = t2_cfg["gamma"] * r_z + (1.0 - t2_cfg["gamma"]) * e_z
        herg_tiers = derive_herg_tier(score, t2_cfg["t1"], t2_cfg["t2"])
    else:
        raise ValueError(f"Unknown Track 2 mode: {mode}")

    # Save and strictly verify submissions
    adme_path, herg_path = save_and_verify_submissions(
        EXP_DIR / "submission", adme_linear, herg_tiers
    )
    adme_df = pd.read_csv(adme_path)
    herg_df = pd.read_csv(herg_path)
    print("\nTrack 1 prediction summary (linear units):")
    print(adme_df[SUBMISSION_REGRESSION_TARGETS].describe().round(4).to_string())
    print("\nTrack 2 hERG_Tier class distribution:")
    print(herg_df["hERG_Tier"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
