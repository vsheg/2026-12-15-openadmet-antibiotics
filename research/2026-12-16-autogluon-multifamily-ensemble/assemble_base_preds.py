"""Assemble strictly aligned 5-fold OOF (6509) and test (2789) predictions from all tested models."""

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
from catboost import CatBoostClassifier, CatBoostRegressor

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.features import load_or_build_features
from src.metrics import evaluate_oof
from src.resources import wait_for_resources
from src.splits import load_splits

EXP_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = EXP_DIR.parent
OUT_DIR = MODELS_DIR / "autogluon_multifamily_ensemble"
CACHE_PATH = OUT_DIR / "base_preds.npz"
FOUNDATION_HOME = MODELS_DIR / "foundation"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_chemeleon(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    oof_df = pd.read_csv(
        RESEARCH_DIR / "2026-12-16-chemprop-mae-rdkit2d-chemeleon/oof_predictions.csv"
    )
    assert len(oof_df) == len(train_df)
    assert (oof_df[SMILES_COL].to_numpy() == train_df[SMILES_COL].to_numpy()).all()

    oof = {f"chemeleon__{t}": oof_df[t].to_numpy(dtype=np.float64) for t in REGRESSION_TARGETS}

    # Predict all 5 targets directly on test via saved CheMeleon best checkpoints (exact log10 scale)
    mt_dir = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon/best"
    desc_path = (
        MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon/descriptors/test_v1_rdkit_2d_normalized.npz"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_out = OUT_DIR / "_tmp_chemeleon_test.csv"
    tmp_indiv = tmp_out.with_stem(f"{tmp_out.stem}_individual")
    tmp_out.unlink(missing_ok=True)
    tmp_indiv.unlink(missing_ok=True)

    wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=85.0)
    chemprop_bin = Path(sys.executable).parent / "chemprop"
    cmd = [
        str(chemprop_bin),
        "predict",
        "--test-path",
        str(RAW_DATA_DIR / "pharebio_test.csv"),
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
    }
    try:
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        pred_df = pd.read_csv(tmp_out)
        assert len(pred_df) == len(test_df)
        test = {
            f"chemeleon__{t}": pred_df[t].to_numpy(dtype=np.float64) for t in REGRESSION_TARGETS
        }
    finally:
        tmp_out.unlink(missing_ok=True)
        tmp_indiv.unlink(missing_ok=True)
    return oof, test


def _load_embeddings(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    oof_df = pd.read_csv(RESEARCH_DIR / "2026-12-16-pretrained-mol-embeddings/oof_predictions.csv")
    assert len(oof_df) == len(train_df)
    assert (oof_df["Molecule_Name"].to_numpy() == train_df["Molecule_Name"].to_numpy()).all()

    oof: dict[str, np.ndarray] = {}
    for head in ["mlp", "lgbm", "linear"]:
        for t in REGRESSION_TARGETS:
            oof[f"emb_{head}__{t}"] = oof_df[f"{head}_{t}"].to_numpy(dtype=np.float64)
    for t in REGRESSION_TARGETS:
        oof[f"emb_blend__{t}"] = oof_df[t].to_numpy(dtype=np.float64)
    for c in range(3):
        oof[f"emb_mc__p{c}"] = oof_df[f"mc_blend_p{c}"].to_numpy(dtype=np.float64)

    # Compute exact per-head test predictions from saved models
    emb_dir = MODELS_DIR / "pretrained_mol_embeddings"
    mod = _load_module(
        "_emb_train_mod", RESEARCH_DIR / "2026-12-16-pretrained-mol-embeddings/train.py"
    )
    embs_npz = np.load(emb_dir / "embeddings.npz")
    embs = {k: embs_npz[k] for k in embs_npz.files}
    te_2d = load_or_build_features()["test_rdkit2d"]
    blend_cfg = json.loads((emb_dir / "blend_config.json").read_text())
    n_test = len(test_df)
    test: dict[str, np.ndarray] = {}

    # 1. MLP (3-seed × 5-fold)
    mlp_ckpt = torch.load(emb_dir / "mlp_models.pt", map_location="cpu", weights_only=False)
    mp = mlp_ckpt["params"]
    x_mlp = mod.build_feature_matrix(
        embs, te_2d, mp["emb_source"], mp["use_rdkit2d"], split="test"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp_out = np.zeros((n_test, len(REGRESSION_TARGETS)), dtype=np.float64)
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
                pred = net(x_t).cpu().numpy() * m_d["t_mad"] + m_d["t_mean"]
            mlp_out += pred / (n_folds * n_seeds)
    for j, t in enumerate(REGRESSION_TARGETS):
        test[f"emb_mlp__{t}"] = mlp_out[:, j]

    # 2. LGBM
    lgb_ckpt = joblib.load(emb_dir / "lgbm_models.joblib")
    lp = lgb_ckpt["params"]
    x_lgb = mod.build_feature_matrix(embs, te_2d, lp["emb_source"], use_rdkit2d=True, split="test")
    for t in REGRESSION_TARGETS:
        acc = np.zeros(n_test, dtype=np.float64)
        for fold_d in lgb_ckpt["folds"]:
            x_s = fold_d["scaler"].transform(x_lgb).astype(np.float32)
            acc += fold_d["models"][t].predict(x_s) / len(lgb_ckpt["folds"])
        test[f"emb_lgbm__{t}"] = acc

    # 3. Linear
    lin_ckpt = joblib.load(emb_dir / "linear_models.joblib")
    lnp = lin_ckpt["params"]
    x_lin = mod.build_feature_matrix(
        embs, te_2d, lnp["emb_source"], lnp["use_rdkit2d"], split="test"
    )
    for t in REGRESSION_TARGETS:
        acc = np.zeros(n_test, dtype=np.float64)
        for fold_d in lin_ckpt["folds"]:
            x_s = np.clip(fold_d["scaler"].transform(x_lin).astype(np.float32), -10.0, 10.0)
            acc += fold_d["models"][t].predict(x_s) / len(lin_ckpt["folds"])
        test[f"emb_linear__{t}"] = acc

    # 4. Blended regression
    for t in REGRESSION_TARGETS:
        w = blend_cfg["reg_weights"][t]
        test[f"emb_blend__{t}"] = (
            float(w["mlp"]) * test[f"emb_mlp__{t}"]
            + float(w["lgbm"]) * test[f"emb_lgbm__{t}"]
            + float(w.get("linear", 0.0)) * test[f"emb_linear__{t}"]
        )

    # 5. Multiclass hERG blend probs (herg_mlp + herg_lgbm + herg_logreg)
    herg_mlp_ckpt = torch.load(
        emb_dir / "herg_mlp_models.pt", map_location="cpu", weights_only=False
    )
    hmp = herg_mlp_ckpt["params"]
    xh_mlp = mod.build_feature_matrix(
        embs, te_2d, hmp["emb_source"], hmp["use_rdkit2d"], split="test"
    )
    p_mlp = np.zeros((n_test, 3), dtype=np.float64)
    n_hfolds = len(herg_mlp_ckpt["folds"])
    for fold_d in herg_mlp_ckpt["folds"]:
        scale = np.where(fold_d["scaler_scale"] == 0, 1.0, fold_d["scaler_scale"])
        x_s = np.clip(((xh_mlp - fold_d["scaler_mean"]) / scale).astype(np.float32), -10.0, 10.0)
        x_t = torch.from_numpy(x_s).to(device)
        n_hseeds = len(fold_d["models"])
        for m_d in fold_d["models"]:
            net = mod.MultitaskMLP(
                in_dim=herg_mlp_ckpt["in_dim"],
                hidden_dim=hmp["hidden_dim"],
                num_layers=hmp["num_layers"],
                dropout=hmp["dropout"],
                out_dim=3,
            ).to(device)
            net.load_state_dict({k: v.to(device) for k, v in m_d["state_dict"].items()})
            net.eval()
            with torch.no_grad():
                p_mlp += torch.softmax(net(x_t), dim=-1).cpu().numpy() / (n_hfolds * n_hseeds)

    herg_lgb_ckpt = joblib.load(emb_dir / "herg_lgbm_models.joblib")
    hlp = herg_lgb_ckpt["params"]
    xh_lgb = mod.build_feature_matrix(
        embs, te_2d, hlp["emb_source"], use_rdkit2d=True, split="test"
    )
    p_lgb = np.zeros((n_test, 3), dtype=np.float64)
    for fold_d in herg_lgb_ckpt["folds"]:
        x_s = fold_d["scaler"].transform(xh_lgb).astype(np.float32)
        p_lgb += fold_d["model"].predict_proba(x_s) / len(herg_lgb_ckpt["folds"])

    herg_lr_ckpt = joblib.load(emb_dir / "herg_logreg_models.joblib")
    hlrp = herg_lr_ckpt["params"]
    xh_lr = mod.build_feature_matrix(
        embs, te_2d, hlrp["emb_source"], hlrp["use_rdkit2d"], split="test"
    )
    p_lr = np.zeros((n_test, 3), dtype=np.float64)
    for fold_d in herg_lr_ckpt["folds"]:
        x_s = np.clip(fold_d["scaler"].transform(xh_lr).astype(np.float32), -10.0, 10.0)
        p_lr += fold_d["model"].predict_proba(x_s) / len(herg_lr_ckpt["folds"])

    mc_w = blend_cfg["mc_prob_weights"]
    p_mc = (
        float(mc_w["herg_mlp"]) * p_mlp
        + float(mc_w["herg_lgbm"]) * p_lgb
        + float(mc_w["herg_logreg"]) * p_lr
    )
    p_mc = p_mc / np.clip(p_mc.sum(axis=1, keepdims=True), 1e-12, None)
    for c in range(3):
        test[f"emb_mc__p{c}"] = p_mc[:, c]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return oof, test


def _load_gbdt(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    oof_df = pd.read_csv(RESEARCH_DIR / "2026-12-16-gbdt-fp-rdkit2d/oof_predictions.csv")
    assert (oof_df["Molecule_Name"].to_numpy() == train_df["Molecule_Name"].to_numpy()).all()

    oof: dict[str, np.ndarray] = {}
    for t in REGRESSION_TARGETS:
        oof[f"gbdt_lgb__{t}"] = oof_df[f"lgb_{t}"].to_numpy(dtype=np.float64)
        oof[f"gbdt_cb__{t}"] = oof_df[f"cb_{t}"].to_numpy(dtype=np.float64)
    for c in range(3):
        oof[f"gbdt_lgb__p{c}"] = oof_df[f"lgb_herg_p{c}"].to_numpy(dtype=np.float64)
        oof[f"gbdt_cb__p{c}"] = oof_df[f"cb_herg_p{c}"].to_numpy(dtype=np.float64)

    feats = load_or_build_features()
    gbdt_dir = MODELS_DIR / "gbdt_fp_rdkit2d"
    cfg = json.loads((gbdt_dir / "config.json").read_text())

    def _x_test(morgan_type: str) -> np.ndarray:
        fp = feats["test_morgan_cnt"] if morgan_type == "cnt" else feats["test_morgan_bin"]
        return np.hstack([fp, feats["test_maccs"], feats["test_rdkit2d"]]).astype(np.float32)

    x_lgb_reg = _x_test(cfg["lgb_reg_params"]["morgan_type"])
    x_cb_reg = _x_test(cfg["cb_reg_params"]["morgan_type"])
    x_lgb_cls = _x_test(cfg["lgb_cls_params"]["morgan_type"])
    x_cb_cls = _x_test(cfg["cb_cls_params"]["morgan_type"])

    n_test = len(test_df)
    test: dict[str, np.ndarray] = {}
    for t in REGRESSION_TARGETS:
        lgb_p = np.zeros(n_test, dtype=np.float64)
        cb_p = np.zeros(n_test, dtype=np.float64)
        for k in range(5):
            m_lgb = joblib.load(gbdt_dir / f"lgb_{t}_fold{k}.joblib")
            lgb_p += m_lgb.predict(x_lgb_reg) / 5.0
            m_cb = CatBoostRegressor()
            m_cb.load_model(str(gbdt_dir / f"cb_{t}_fold{k}.cbm"))
            cb_p += m_cb.predict(x_cb_reg) / 5.0
        test[f"gbdt_lgb__{t}"] = lgb_p
        test[f"gbdt_cb__{t}"] = cb_p

    lgb_probs = np.zeros((n_test, 3), dtype=np.float64)
    cb_probs = np.zeros((n_test, 3), dtype=np.float64)
    for k in range(5):
        m_lgb = joblib.load(gbdt_dir / f"lgb_hERG_Tier_fold{k}.joblib")
        lgb_probs += m_lgb.predict_proba(x_lgb_cls) / 5.0
        m_cb = CatBoostClassifier()
        m_cb.load_model(str(gbdt_dir / f"cb_hERG_Tier_fold{k}.cbm"))
        cb_probs += m_cb.predict_proba(x_cb_cls) / 5.0
    for c in range(3):
        test[f"gbdt_lgb__p{c}"] = lgb_probs[:, c]
        test[f"gbdt_cb__p{c}"] = cb_probs[:, c]
    return oof, test


def _load_tanimoto(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    oof_df = pd.read_csv(RESEARCH_DIR / "2026-12-16-tanimoto-kernel-svr-gp/oof_by_family.csv")
    te_df = pd.read_csv(MODELS_DIR / "tanimoto_kernel_svr_gp/test_predictions_by_family.csv")
    assert (oof_df["Molecule_Name"].to_numpy() == train_df["Molecule_Name"].to_numpy()).all()
    assert (te_df["Molecule_Name"].to_numpy() == test_df["Molecule_Name"].to_numpy()).all()

    oof: dict[str, np.ndarray] = {}
    test: dict[str, np.ndarray] = {}
    for fam in ["svr", "krr", "huber", "ridge"]:
        for t in REGRESSION_TARGETS:
            col = f"{fam}__{t}"
            oof[f"tan_{col}"] = oof_df[col].to_numpy(dtype=np.float64)
            test[f"tan_{col}"] = te_df[col].to_numpy(dtype=np.float64)
    for fam in ["svc", "logreg"]:
        for c in range(3):
            col = f"{fam}__hERG_prob_{c}"
            oof[f"tan_{fam}__p{c}"] = oof_df[col].to_numpy(dtype=np.float64)
            test[f"tan_{fam}__p{c}"] = te_df[col].to_numpy(dtype=np.float64)
    return oof, test


def _load_censored(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    oof_df = pd.read_csv(RESEARCH_DIR / "2026-12-16-censored-bounded-mae/oof_predictions.csv")
    assert (oof_df["Molecule_Name"].to_numpy() == train_df["Molecule_Name"].to_numpy()).all()

    oof: dict[str, np.ndarray] = {}
    for t in REGRESSION_TARGETS:
        oof[f"cens__{t}"] = oof_df[t].to_numpy(dtype=np.float64)
    for t in SUBMISSION_REGRESSION_TARGETS:
        oof[f"cens_raw__{t}"] = oof_df[f"{t}_raw"].to_numpy(dtype=np.float64)

    # Run saved censored_bounded_mae models on test to get exact raw latent predictions,
    # and read verified calibrated ADME test values directly from submission/adme_rptec.csv.
    import lightning as L
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat
    from chemprop import models as cp_models
    from rdkit import Chem

    cens_dir = MODELS_DIR / "censored_bounded_mae/best"
    cfg = json.loads((cens_dir / "config.json").read_text())
    target_cols = cfg.get("target_columns", REGRESSION_TARGETS)
    use_rdkit2d = bool(cfg["params"]["use_rdkit2d"])
    x_d = (
        np.load(MODELS_DIR / "censored_bounded_mae/rdkit2d_norm_test.npy") if use_rdkit2d else None
    )

    mols = [Chem.MolFromSmiles(s) for s in test_df[SMILES_COL].tolist()]
    pts = [
        cp_data.MoleculeDatapoint(mol=mols[i], x_d=x_d[i] if x_d is not None else None)
        for i in range(len(mols))
    ]
    dset = cp_data.MoleculeDataset(pts, cp_feat.SimpleMoleculeMolGraphFeaturizer())
    dset.cache = True
    loader = cp_data.build_dataloader(dset, batch_size=128, num_workers=0, shuffle=False)

    wait_for_resources(need_gpu=True, max_vram_pct=80.0, max_ram_pct=85.0)
    trainer = L.Trainer(
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )
    fold_preds = []
    for ckpt in sorted(cens_dir.glob("fold_*.pt")):
        mpnn = cp_models.MPNN.load_from_file(ckpt)
        fold_preds.append(torch.cat(trainer.predict(mpnn, loader), dim=0).cpu().numpy())
        del mpnn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    raw_df = pd.DataFrame(np.mean(fold_preds, axis=0), columns=target_cols)

    sub_adme = pd.read_csv(
        RESEARCH_DIR / "2026-12-16-censored-bounded-mae/submission/adme_rptec.csv"
    )
    test: dict[str, np.ndarray] = {}
    for t in REGRESSION_TARGETS:
        if t in SUBMISSION_REGRESSION_TARGETS:
            test[f"cens_raw__{t}"] = raw_df[t].to_numpy(dtype=np.float64)
            vals = sub_adme[t].to_numpy(dtype=np.float64)
            test[f"cens__{t}"] = np.log10(vals) if t in LOG10_TARGETS else vals
        else:
            test[f"cens__{t}"] = raw_df[t].to_numpy(dtype=np.float64)
    return oof, test


def _load_herg_opt(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    stage_dir = MODELS_DIR / "herg_tier_mcc_optimization/stage_cache"
    cp = np.load(stage_dir / "chemprop_mc.npz")
    gm = np.load(stage_dir / "gbdt_mc.npz")
    od = np.load(stage_dir / "ordinal.npz")
    rg = np.load(stage_dir / "regression.npz")

    oof: dict[str, np.ndarray] = {}
    test: dict[str, np.ndarray] = {}
    for c in range(3):
        oof[f"herg_cp_mc__p{c}"] = cp["oof_probs"][:, c].astype(np.float64)
        test[f"herg_cp_mc__p{c}"] = cp["test_probs"][:, c].astype(np.float64)
        oof[f"herg_lgb_mc__p{c}"] = gm["lgb_oof"][:, c].astype(np.float64)
        test[f"herg_lgb_mc__p{c}"] = gm["lgb_test"][:, c].astype(np.float64)
        oof[f"herg_cb_mc__p{c}"] = gm["cb_oof"][:, c].astype(np.float64)
        test[f"herg_cb_mc__p{c}"] = gm["cb_test"][:, c].astype(np.float64)

    for key_oof, key_te, name in [
        ("lgb_q1", "lgb_te_q1", "herg_lgb_ord__q1"),
        ("lgb_q2", "lgb_te_q2", "herg_lgb_ord__q2"),
        ("cb_q1", "cb_te_q1", "herg_cb_ord__q1"),
        ("cb_q2", "cb_te_q2", "herg_cb_ord__q2"),
    ]:
        oof[name] = od[key_oof].astype(np.float64)
        test[name] = od[key_te].astype(np.float64)

    oof["herg_lgb_reg__hERG_Inhibition"] = rg["lgb_oof"].astype(np.float64)
    test["herg_lgb_reg__hERG_Inhibition"] = rg["lgb_test"].astype(np.float64)
    oof["herg_cb_reg__hERG_Inhibition"] = rg["cb_oof"].astype(np.float64)
    test["herg_cb_reg__hERG_Inhibition"] = rg["cb_test"].astype(np.float64)

    assert len(oof["herg_cp_mc__p0"]) == len(train_df)
    assert len(test["herg_cp_mc__p0"]) == len(test_df)
    return oof, test


def assemble_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if CACHE_PATH.exists() and not force:
        z = np.load(CACHE_PATH, allow_pickle=True)
        cols = z["columns"].tolist()
        return (
            pd.DataFrame(z["oof"], columns=cols),
            pd.DataFrame(z["test"], columns=cols),
        )

    train_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")

    oof_all: dict[str, np.ndarray] = {}
    test_all: dict[str, np.ndarray] = {}
    for name, loader in [
        ("chemeleon", _load_chemeleon),
        ("embeddings", _load_embeddings),
        ("gbdt", _load_gbdt),
        ("tanimoto", _load_tanimoto),
        ("censored", _load_censored),
        ("herg_opt", _load_herg_opt),
    ]:
        o, t = loader(train_df, test_df)
        assert set(o.keys()) == set(t.keys()), f"Key mismatch in {name}"
        for k in o:
            assert len(o[k]) == len(train_df) and len(t[k]) == len(test_df), f"Shape mismatch {k}"
            assert np.isfinite(o[k]).all() and np.isfinite(t[k]).all(), f"Non-finite in {k}"
        oof_all.update(o)
        test_all.update(t)
        print(f"Loaded {name:12s}: {len(o):2d} aligned OOF+test columns")

    cols = sorted(oof_all.keys())
    oof_df = pd.DataFrame({c: oof_all[c] for c in cols})
    test_df_out = pd.DataFrame({c: test_all[c] for c in cols})

    # Sanity-check OOF MA-RAE for key families
    y_true = train_df.copy()
    for c in LOG10_TARGETS:
        y_true[c] = np.log10(y_true[c])
    splits = load_splits()
    for prefix in ["chemeleon", "emb_blend", "gbdt_lgb", "tan_svr", "cens"]:
        sub = pd.DataFrame({t: oof_df[f"{prefix}__{t}"] for t in REGRESSION_TARGETS})
        _, head = evaluate_oof(y_true, sub, splits)
        print(f"  Verify {prefix:12s} OOF MA-RAE = {head['oof_ma_rae']:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        columns=np.array(cols, dtype=object),
        oof=oof_df.to_numpy(dtype=np.float32),
        test=test_df_out.to_numpy(dtype=np.float32),
    )
    print(f"Cached {len(cols)} aligned base columns -> {CACHE_PATH}")
    return oof_df, test_df_out


if __name__ == "__main__":
    assemble_all(force=True)
