"""Read-only loader for orthogonal sibling experiment hERG_Inhibition OOF & test predictions."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import MODELS_DIR, RAW_DATA_DIR, REGRESSION_TARGETS, SMILES_COL
from src.features import load_or_build_features
from src.resources import wait_for_resources

EXP_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = EXP_DIR.parent
MODEL_DIR = MODELS_DIR / "herg_tier_mcc_optimization"
FOUNDATION_HOME = MODELS_DIR / "foundation"


def _predict_chemeleon_mt_test(test_csv: Path) -> np.ndarray:
    mt_dir = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon" / "best"
    desc_path = (
        MODELS_DIR
        / "chemprop_mae_rdkit2d_chemeleon"
        / "descriptors"
        / "test_v1_rdkit_2d_normalized.npz"
    )
    assert mt_dir.exists() and desc_path.exists(), (
        "Missing CheMeleon multitask checkpoints/descriptors"
    )

    wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=85.0)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_out = MODEL_DIR / "_tmp_sibling_chemeleon_mt.csv"
    tmp_indiv = tmp_out.with_stem(f"{tmp_out.stem}_individual")
    tmp_out.unlink(missing_ok=True)
    tmp_indiv.unlink(missing_ok=True)

    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "predict",
        "--test-path",
        str(test_csv),
        "--smiles-columns",
        SMILES_COL,
        "--model-paths",
        str(mt_dir),
        "--descriptors-path",
        str(desc_path),
        "--batch-size",
        "128",
        "--num-workers",
        "0",
        "--output",
        str(tmp_out),
    ]
    env = {
        **os.environ,
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "HOME": str(FOUNDATION_HOME),
        "OMP_NUM_THREADS": "6",
    }
    try:
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        df = pd.read_csv(tmp_out)
        vals = df["hERG_Inhibition"].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), "Non-finite CheMeleon MT test predictions!"
        return vals
    finally:
        tmp_out.unlink(missing_ok=True)
        tmp_indiv.unlink(missing_ok=True)


def _predict_pretrained_emb_test() -> np.ndarray:
    emb_dir = MODELS_DIR / "pretrained_mol_embeddings"
    emb_script = RESEARCH_DIR / "2026-12-16-pretrained-mol-embeddings" / "train.py"
    assert emb_dir.exists() and emb_script.exists(), "Missing pretrained_mol_embeddings artifacts"

    # Dynamically load read-only helper classes/functions without modifying sys.path permanently
    spec = importlib.util.spec_from_file_location("_sibling_emb_train", emb_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    embs_npz = np.load(emb_dir / "embeddings.npz")
    embs = {k: embs_npz[k] for k in embs_npz.files}
    te_rdkit2d = load_or_build_features()["test_rdkit2d"]
    blend_cfg = json.loads((emb_dir / "blend_config.json").read_text())
    herg_idx = REGRESSION_TARGETS.index("hERG_Inhibition")
    w_herg = blend_cfg["reg_weights"]["hERG_Inhibition"]

    # MLP prediction
    mlp_ckpt = torch.load(emb_dir / "mlp_models.pt", map_location="cpu", weights_only=False)
    mp = mlp_ckpt["params"]
    x_mlp = mod.build_feature_matrix(
        embs, te_rdkit2d, mp["emb_source"], mp["use_rdkit2d"], split="test"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp_pred = np.zeros(len(x_mlp), dtype=np.float64)
    n_folds = len(mlp_ckpt["folds"])
    for fold_d in mlp_ckpt["folds"]:
        scale = np.where(fold_d["scaler_scale"] == 0, 1.0, fold_d["scaler_scale"])
        x_s = np.clip(((x_mlp - fold_d["scaler_mean"]) / scale).astype(np.float32), -10.0, 10.0)
        x_t = torch.from_numpy(x_s).to(device)
        n_seeds = len(fold_d["models"])
        for m_d in fold_d["models"]:
            net = mod.MultitaskMLP(
                in_dim=mlp_ckpt["in_dim"],
                hidden_dim=mp["hidden_dim"],
                num_layers=mp["num_layers"],
                dropout=mp["dropout"],
                out_dim=len(REGRESSION_TARGETS),
            ).to(device)
            net.load_state_dict({k: v.to(device) for k, v in m_d["state_dict"].items()})
            net.eval()
            with torch.no_grad():
                out = net(x_t).cpu().numpy() * m_d["t_mad"] + m_d["t_mean"]
            mlp_pred += out[:, herg_idx] / (n_folds * n_seeds)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # LGBM prediction
    lgb_ckpt = joblib.load(emb_dir / "lgbm_models.joblib")
    lp = lgb_ckpt["params"]
    x_lgb = mod.build_feature_matrix(
        embs, te_rdkit2d, lp["emb_source"], use_rdkit2d=True, split="test"
    )
    lgb_pred = np.zeros(len(x_lgb), dtype=np.float64)
    for fold_d in lgb_ckpt["folds"]:
        x_s = fold_d["scaler"].transform(x_lgb).astype(np.float32)
        lgb_pred += fold_d["models"]["hERG_Inhibition"].predict(x_s) / len(lgb_ckpt["folds"])

    # Linear prediction (in case weight > 0)
    lin_w = float(w_herg.get("linear", 0.0))
    lin_pred = np.zeros(len(x_mlp), dtype=np.float64)
    if lin_w > 1e-9:
        lin_ckpt = joblib.load(emb_dir / "linear_models.joblib")
        lnp = lin_ckpt["params"]
        x_lin = mod.build_feature_matrix(
            embs, te_rdkit2d, lnp["emb_source"], lnp["use_rdkit2d"], split="test"
        )
        for fold_d in lin_ckpt["folds"]:
            x_s = np.clip(fold_d["scaler"].transform(x_lin).astype(np.float32), -10.0, 10.0)
            lin_pred += fold_d["models"]["hERG_Inhibition"].predict(x_s) / len(lin_ckpt["folds"])

    vals = float(w_herg["mlp"]) * mlp_pred + float(w_herg["lgbm"]) * lgb_pred + lin_w * lin_pred
    assert np.isfinite(vals).all(), "Non-finite pretrained_mol_embeddings test predictions!"
    return vals


def load_sibling_herg_oof(train_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load strictly aligned OOF hERG_Inhibition predictions from the 3 orthogonal sibling families."""
    sources = {
        "chemeleon_mt": RESEARCH_DIR
        / "2026-12-16-chemprop-mae-rdkit2d-chemeleon"
        / "oof_predictions.csv",
        "emb_blend": RESEARCH_DIR / "2026-12-16-pretrained-mol-embeddings" / "oof_predictions.csv",
        "tanimoto_svr": RESEARCH_DIR / "2026-12-16-tanimoto-kernel-svr-gp" / "oof_predictions.csv",
    }
    out: dict[str, np.ndarray] = {}
    for name, pth in sources.items():
        assert pth.exists(), f"Missing sibling OOF file: {pth}"
        df = pd.read_csv(pth)
        assert len(df) == len(train_df), f"Row mismatch in {name}"
        assert (df[SMILES_COL].to_numpy() == train_df[SMILES_COL].to_numpy()).all(), (
            f"SMILES mismatch in {name}"
        )
        vals = df["hERG_Inhibition"].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Non-finite OOF values in {name}"
        out[name] = vals
    return out


def predict_sibling_herg_test(
    test_csv: Path = RAW_DATA_DIR / "pharebio_test.csv",
) -> dict[str, np.ndarray]:
    """Compute/load exact test hERG_Inhibition predictions for the 3 orthogonal sibling families."""
    test_df = pd.read_csv(test_csv)
    tan_df = pd.read_csv(MODELS_DIR / "tanimoto_kernel_svr_gp" / "test_predictions_by_family.csv")
    assert len(tan_df) == len(test_df)
    assert (tan_df[SMILES_COL].to_numpy() == test_df[SMILES_COL].to_numpy()).all()
    tan_test = tan_df["blend_all_4__hERG_Inhibition"].to_numpy(dtype=np.float64)

    mt_test = _predict_chemeleon_mt_test(test_csv)
    emb_test = _predict_pretrained_emb_test()

    return {
        "chemeleon_mt": mt_test,
        "emb_blend": emb_test,
        "tanimoto_svr": tan_test,
    }
