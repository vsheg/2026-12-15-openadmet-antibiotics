import argparse
import json
import logging
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import lightning as L
import numpy as np
import optuna
import pandas as pd
import torch
from chemprop import data, featurizers, models, nn
from chemprop.featurizers.molecule import MoleculeFeaturizerRegistry
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from rdkit import Chem, RDLogger
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from src.config import (
    ID_COL,
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier, evaluate_oof, print_metrics_summary
from src.resources import get_resources, wait_for_resources
from src.splits import load_splits

RDLogger.DisableLog("rdApp.*")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning.fabric").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)

EXP_DIR = Path(__file__).resolve().parent
MODEL_ROOT = MODELS_DIR / "censored_bounded_mae"
BEST_MODEL_DIR = MODEL_ROOT / "best"
RDKIT_CACHE_TRAIN = MODEL_ROOT / "rdkit2d_norm_train.npy"

TARGET_COLS = REGRESSION_TARGETS
ASSAY_BOUNDS: dict[str, tuple[float, float]] = {
    "HLM_CLint": (float(np.log10(23.1)), float(np.log10(1108.8))),
    "MDCK-MDR1_Papp": (float(np.log10(0.001)), float(np.log10(76.2))),
    "PPB_fu": (float(np.log10(0.001)), float(np.log10(0.999))),
    "RPTEC_Cytotoxicity": (0.0, 99.0),
}


def calibrate_bounded_oof_nested(
    raw_oof: np.ndarray,
    y_true_eval: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> tuple[np.ndarray, dict[str, list]]:
    """Map latent BoundedMAE predictions to uncensored conditional medians via nested-CV L1 splines."""
    cal_oof = raw_oof.copy()
    fold_calibrators: dict[str, list] = {}
    for col, (lo, hi) in ASSAY_BOUNDS.items():
        j = TARGET_COLS.index(col)
        valid = y_true_eval[col].notna().to_numpy()
        col_cal = np.full(len(y_true_eval), np.nan, dtype=np.float64)
        pipes = []
        for s in splits:
            te = np.asarray(s["test"])
            tr_m = np.ones(len(y_true_eval), dtype=bool)
            tr_m[te] = False
            tr_m &= valid
            pipe = make_pipeline(
                SplineTransformer(n_knots=5, degree=2, extrapolation="linear"),
                QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs"),
            )
            pipe.fit(raw_oof[tr_m, j : j + 1], y_true_eval.loc[tr_m, col].to_numpy())
            col_cal[te] = np.clip(pipe.predict(raw_oof[te, j : j + 1]), lo, hi)
            pipes.append(pipe)
        cal_oof[:, j] = col_cal
        fold_calibrators[col] = pipes
    return cal_oof, fold_calibrators


def _rdkit2d_worker(smiles_chunk: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    feat = MoleculeFeaturizerRegistry["v1_rdkit_2d_normalized"]()
    rows = []
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(smi)
        vec = feat(mol).astype(np.float32)
        rows.append(vec)
    arr = np.vstack(rows)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def load_or_compute_rdkit2d(smiles: list[str], cache_path: Path, n_workers: int = 2) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(smiles):
            return arr
    t0 = time.monotonic()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if n_workers <= 1:
        arr = _rdkit2d_worker(smiles)
    else:
        chunks = [smiles[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_rdkit2d_worker, chunks))
        arr = np.empty((len(smiles), parts[0].shape[1]), dtype=np.float32)
        for i, part in enumerate(parts):
            arr[i::n_workers] = part
    np.save(cache_path, arr)
    print(
        f"Computed & cached v1_rdkit_2d_normalized {arr.shape} -> {cache_path} "
        f"({time.monotonic() - t0:.1f}s)"
    )
    return arr


def load_aligned_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train_uncensored_linear, y_true_eval_df, raw_aligned_df)."""
    train_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    raw_df = (
        pd.read_csv(RAW_DATA_DIR / "pharebio_train_raw.csv")
        .set_index(ID_COL)
        .loc[train_df[ID_COL]]
        .reset_index()
    )
    assert (raw_df[ID_COL].to_numpy() == train_df[ID_COL].to_numpy()).all()

    y_true_eval = train_df.copy()
    for col in LOG10_TARGETS:
        y_true_eval[col] = np.log10(y_true_eval[col])

    return train_df, y_true_eval, raw_df


def build_targets_and_masks(
    y_true_eval: pd.DataFrame,
    raw_aligned: pd.DataFrame,
    use_censored: bool,
    mdck_floor: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (Y, lt_mask, gt_mask) aligned to TARGET_COLS in modeling scale."""
    n = len(y_true_eval)
    t = len(TARGET_COLS)
    Y = np.full((n, t), np.nan, dtype=np.float32)
    lt_mask = np.zeros((n, t), dtype=bool)
    gt_mask = np.zeros((n, t), dtype=bool)

    if not use_censored:
        for j, col in enumerate(TARGET_COLS):
            Y[:, j] = y_true_eval[col].to_numpy(dtype=np.float32)
        return Y, lt_mask, gt_mask

    for j, col in enumerate(TARGET_COLS):
        vals = raw_aligned[col].to_numpy(dtype=np.float64)
        mod_col = f"{col}_modifier"
        mods = (
            raw_aligned[mod_col].to_numpy()
            if mod_col in raw_aligned.columns
            else np.full(n, "=", dtype=object)
        )
        is_lt = mods == "<"
        is_gt = mods == ">"
        valid = np.isfinite(vals)

        if col in LOG10_TARGETS:
            transformed = np.full(n, np.nan, dtype=np.float64)
            if col == "MDCK-MDR1_Papp":
                floored = np.where(is_lt & (vals <= 0.0), mdck_floor, vals)
                pos = valid & (floored > 0.0)
                transformed[pos] = np.log10(floored[pos])
            else:
                pos = valid & (vals > 0.0)
                transformed[pos] = np.log10(vals[pos])
            Y[:, j] = transformed.astype(np.float32)
        else:
            Y[:, j] = vals.astype(np.float32)

        lt_mask[:, j] = is_lt & np.isfinite(Y[:, j])
        gt_mask[:, j] = is_gt & np.isfinite(Y[:, j])

    return Y, lt_mask, gt_mask


def optimize_herg_thresholds_nested(
    y_true_tier: np.ndarray,
    y_pred_inhib: np.ndarray,
    splits: list[dict[str, list[int]]],
) -> tuple[dict[str, float], np.ndarray]:
    """Strictly leak-free nested-CV threshold tuning for hERG_Tier MCC."""
    t1_grid = np.arange(20.0, 45.5, 0.5)
    t2_grid = np.arange(50.0, 80.5, 0.5)

    def _fit_thresholds(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
        best_mcc = -2.0
        best_pair = (30.0, 70.0)
        for t1 in t1_grid:
            c0 = yp < t1
            for t2 in t2_grid:
                if t2 <= t1 + 5.0:
                    continue
                pred = np.where(c0, 0, np.where(yp < t2, 1, 2))
                mcc = matthews_corrcoef(yt, pred)
                if mcc > best_mcc:
                    best_mcc = mcc
                    best_pair = (float(t1), float(t2))
        return best_pair

    valid_all = np.isfinite(y_true_tier) & np.isfinite(y_pred_inhib)
    fixed_mcc = float(
        matthews_corrcoef(
            y_true_tier[valid_all].astype(int),
            derive_herg_tier(y_pred_inhib[valid_all], 30.0, 70.0),
        )
    )

    nested_preds = np.full(len(y_true_tier), -1, dtype=int)
    fold_t1s: list[float] = []
    fold_t2s: list[float] = []
    for s in splits:
        te_idx = np.asarray(s["test"])
        tr_mask = np.ones(len(y_true_tier), dtype=bool)
        tr_mask[te_idx] = False
        tr_mask &= valid_all
        t1, t2 = _fit_thresholds(y_true_tier[tr_mask].astype(int), y_pred_inhib[tr_mask])
        fold_t1s.append(t1)
        fold_t2s.append(t2)
        nested_preds[te_idx] = derive_herg_tier(y_pred_inhib[te_idx], t1, t2)

    nested_mcc = float(
        matthews_corrcoef(y_true_tier[valid_all].astype(int), nested_preds[valid_all])
    )
    use_nested = nested_mcc > fixed_mcc
    deploy_t1 = float(np.median(fold_t1s)) if use_nested else 30.0
    deploy_t2 = float(np.median(fold_t2s)) if use_nested else 70.0
    info = {
        "fixed_mcc": fixed_mcc,
        "nested_mcc": nested_mcc,
        "use_nested": use_nested,
        "t1": deploy_t1,
        "t2": deploy_t2,
        "fold_t1s": fold_t1s,
        "fold_t2s": fold_t2s,
        "fold_t1_mean": float(np.mean(fold_t1s)),
        "fold_t2_mean": float(np.mean(fold_t2s)),
    }
    return info, nested_preds


def log_resources(prefix: str) -> dict[str, float]:
    r = get_resources()
    print(
        f"[{prefix}] CPU={r['cpu_pct']:.1f}% | RAM={r['ram_pct']:.1f}% ({r['ram_avail_gb']:.1f}GB free) | "
        f"GPU VRAM={r['gpu_vram_used_gb']:.2f}/{r['gpu_vram_total_gb']:.1f}GB ({r['gpu_vram_pct']:.1f}%) "
        f"Util={r['gpu_util_pct']:.0f}%"
    )
    return r


def run_cv_experiment(
    name: str,
    mols: list[Chem.Mol],
    y_true_eval: pd.DataFrame,
    raw_aligned: pd.DataFrame,
    splits: list[dict[str, list[int]]],
    rdkit2d: np.ndarray | None,
    params: dict,
    save_dir: Path | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, float], float]:
    """Train 5-fold scaffold CV Chemprop model and return OOF preds & uncensored metrics."""
    wait_for_resources(need_gpu=True, max_vram_pct=85.0, max_ram_pct=80.0)
    log_resources(f"start:{name}")
    t0 = time.monotonic()

    use_censored = bool(params["use_censored"])
    mdck_floor = float(params["mdck_floor"])
    use_rdkit2d = bool(params["use_rdkit2d"])
    depth = int(params["depth"])
    message_hidden_dim = int(params["message_hidden_dim"])
    ffn_hidden_dim = int(params["ffn_hidden_dim"])
    ffn_num_layers = int(params["ffn_num_layers"])
    dropout = float(params["dropout"])
    max_lr = float(params["max_lr"])
    batch_size = int(params["batch_size"])
    epochs = int(params["epochs"])
    patience = int(params.get("patience", 10))
    init_lr = max_lr / 10.0
    final_lr = max_lr / 10.0

    Y_train_all, lt_all, gt_all = build_targets_and_masks(
        y_true_eval, raw_aligned, use_censored=use_censored, mdck_floor=mdck_floor
    )
    Y_eval_all, lt_none, gt_none = build_targets_and_masks(
        y_true_eval, raw_aligned, use_censored=False
    )
    X_d_all = rdkit2d if use_rdkit2d else None

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    n_mols = len(mols)
    oof_preds = np.full((n_mols, len(TARGET_COLS)), np.nan, dtype=np.float64)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for fold_idx, split in enumerate(splits):
        fold_seed = seed + fold_idx
        L.seed_everything(fold_seed, workers=False)

        tr_idx = split["train"]
        va_idx = split["val"]
        te_idx = split["test"]

        tr_pts = [
            data.MoleculeDatapoint(
                mol=mols[i],
                y=Y_train_all[i],
                lt_mask=lt_all[i] if use_censored else None,
                gt_mask=gt_all[i] if use_censored else None,
                x_d=X_d_all[i] if X_d_all is not None else None,
            )
            for i in tr_idx
        ]
        # Validation early-stopping tracks uncensored validation MAE directly.
        va_pts = [
            data.MoleculeDatapoint(
                mol=mols[i],
                y=Y_eval_all[i],
                lt_mask=lt_none[i] if use_censored else None,
                gt_mask=gt_none[i] if use_censored else None,
                x_d=X_d_all[i] if X_d_all is not None else None,
            )
            for i in va_idx
        ]
        te_pts = [
            data.MoleculeDatapoint(
                mol=mols[i],
                x_d=X_d_all[i] if X_d_all is not None else None,
            )
            for i in te_idx
        ]

        tr_dset = data.MoleculeDataset(tr_pts, featurizer)
        va_dset = data.MoleculeDataset(va_pts, featurizer)
        te_dset = data.MoleculeDataset(te_pts, featurizer)

        output_scaler = tr_dset.normalize_targets()
        va_dset.normalize_targets(output_scaler)
        output_transform = nn.UnscaleTransform.from_standard_scaler(output_scaler)

        x_d_transform = None
        d_xd = tr_dset.d_xd
        if d_xd > 0:
            xd_scaler = tr_dset.normalize_inputs("X_d")
            va_dset.normalize_inputs("X_d", xd_scaler)
            x_d_transform = nn.ScaleTransform.from_standard_scaler(xd_scaler)

        tr_dset.cache = True
        va_dset.cache = True
        te_dset.cache = True

        tr_loader = data.build_dataloader(
            tr_dset, batch_size=batch_size, num_workers=0, shuffle=True, seed=fold_seed
        )
        va_loader = data.build_dataloader(
            va_dset, batch_size=batch_size, num_workers=0, shuffle=False
        )
        te_loader = data.build_dataloader(
            te_dset, batch_size=batch_size, num_workers=0, shuffle=False
        )

        mp = nn.BondMessagePassing(
            d_v=featurizer.atom_fdim,
            d_e=featurizer.bond_fdim,
            d_h=message_hidden_dim,
            depth=depth,
            dropout=dropout,
        )
        agg = nn.MeanAggregation()
        criterion = nn.BoundedMAE() if use_censored else nn.MAE()
        ffn = nn.RegressionFFN(
            n_tasks=len(TARGET_COLS),
            input_dim=mp.output_dim + d_xd,
            hidden_dim=ffn_hidden_dim,
            n_layers=ffn_num_layers,
            dropout=dropout,
            criterion=criterion,
            output_transform=output_transform,
        )
        mpnn = models.MPNN(
            message_passing=mp,
            agg=agg,
            predictor=ffn,
            batch_norm=False,
            metrics=[nn.BoundedMAE() if use_censored else nn.MAE()],
            warmup_epochs=2,
            init_lr=init_lr,
            max_lr=max_lr,
            final_lr=final_lr,
            X_d_transform=x_d_transform,
        )

        with tempfile.TemporaryDirectory(prefix=f"chemprop_{name}_f{fold_idx}_") as tmp_dir:
            ckpt_cb = ModelCheckpoint(
                dirpath=tmp_dir,
                filename="best",
                monitor="val_loss",
                mode="min",
                save_top_k=1,
            )
            es_cb = EarlyStopping(monitor="val_loss", mode="min", patience=patience)
            trainer = L.Trainer(
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=1,
                max_epochs=epochs,
                callbacks=[ckpt_cb, es_cb],
                deterministic=False,
            )
            trainer.fit(mpnn, tr_loader, va_loader)

            best_path = ckpt_cb.best_model_path
            best_mpnn = models.MPNN.load_from_checkpoint(best_path)
            preds_batches = trainer.predict(best_mpnn, te_loader)
            fold_preds = torch.cat(preds_batches, dim=0).cpu().numpy()
            oof_preds[te_idx] = fold_preds

            if save_dir is not None:
                models.save_model(save_dir / f"fold_{fold_idx}.pt", best_mpnn, TARGET_COLS)

            del best_mpnn, mpnn, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = time.monotonic() - t0
    eval_preds = oof_preds
    raw_ma_rae = np.nan
    if use_censored:
        raw_df = y_true_eval[[ID_COL, SMILES_COL]].copy()
        for j, col in enumerate(TARGET_COLS):
            raw_df[col] = oof_preds[:, j]
        _, raw_head = evaluate_oof(y_true_eval, raw_df, splits=None)
        raw_ma_rae = raw_head["oof_ma_rae"]
        eval_preds, _ = calibrate_bounded_oof_nested(oof_preds, y_true_eval, splits)

    oof_df = y_true_eval[[ID_COL, SMILES_COL]].copy()
    for j, col in enumerate(TARGET_COLS):
        oof_df[col] = eval_preds[:, j]
    oof_df["hERG_Tier"] = derive_herg_tier(oof_df["hERG_Inhibition"].to_numpy())

    metrics_df, headline = evaluate_oof(y_true_eval, oof_df, splits=splits)
    if use_censored:
        headline["oof_ma_rae_raw"] = float(raw_ma_rae)
    oof_rows = metrics_df[metrics_df["fold"] == "oof"].set_index("target")
    for col in SUBMISSION_REGRESSION_TARGETS:
        headline[f"rae_{col}"] = float(oof_rows.loc[col, "rae"])
    headline["rae_hERG_Inhibition"] = float(oof_rows.loc["hERG_Inhibition", "rae"])

    log_resources(f"done:{name}")
    raw_s = f" (raw {raw_ma_rae:.4f})" if use_censored else ""
    print(
        f"[{name}] ({elapsed:.1f}s) OOF MA-RAE={headline['oof_ma_rae']:.4f}{raw_s} | "
        f"HLM={headline['rae_HLM_CLint']:.4f} MDCK={headline['rae_MDCK-MDR1_Papp']:.4f} "
        f"PPB={headline['rae_PPB_fu']:.4f} RPTEC={headline['rae_RPTEC_Cytotoxicity']:.4f} | "
        f"hERG MCC={headline['oof_herg_mcc']:.4f}"
    )
    return oof_preds, metrics_df, headline, elapsed


def save_best_artifacts(
    best_name: str,
    best_params: dict,
    best_oof: np.ndarray,
    best_tmp_dir: Path,
    y_true_eval: pd.DataFrame,
    splits: list[dict[str, list[int]]],
) -> dict:
    if BEST_MODEL_DIR.exists():
        shutil.rmtree(BEST_MODEL_DIR)
    shutil.copytree(best_tmp_dir, BEST_MODEL_DIR)

    cal_oof, fold_calibrators = calibrate_bounded_oof_nested(best_oof, y_true_eval, splits)
    joblib.dump(
        {"calibrators": fold_calibrators, "bounds": ASSAY_BOUNDS},
        BEST_MODEL_DIR / "calibrators.joblib",
    )

    thresh_info, nested_preds = optimize_herg_thresholds_nested(
        y_true_eval["hERG_Tier"].to_numpy(dtype=float),
        best_oof[:, TARGET_COLS.index("hERG_Inhibition")],
        splits=splits,
    )
    t1, t2 = thresh_info["t1"], thresh_info["t2"]

    fold_map = np.full(len(y_true_eval), -1, dtype=int)
    for k, s in enumerate(splits):
        fold_map[np.asarray(s["test"])] = k

    oof_df = y_true_eval[[ID_COL, SMILES_COL]].copy()
    oof_df["fold"] = fold_map
    for j, col in enumerate(TARGET_COLS):
        oof_df[col] = cal_oof[:, j]
        if col in ASSAY_BOUNDS:
            oof_df[f"{col}_raw"] = best_oof[:, j]
    oof_df["hERG_Tier_fixed"] = derive_herg_tier(oof_df["hERG_Inhibition"].to_numpy(), 30.0, 70.0)
    oof_df["hERG_Tier_nested"] = nested_preds
    oof_df["hERG_Tier"] = (
        oof_df["hERG_Tier_nested"] if thresh_info["use_nested"] else oof_df["hERG_Tier_fixed"]
    )

    metrics_df, headline = evaluate_oof(y_true_eval, oof_df, splits=splits)

    oof_df.to_csv(EXP_DIR / "oof_predictions.csv", index=False)
    metrics_df.to_csv(EXP_DIR / "metrics.csv", index=False)

    meta = {
        "best_trial": best_name,
        "params": best_params,
        "target_columns": TARGET_COLS,
        "calibration": "nested_cv_l1_spline",
        "assay_bounds": ASSAY_BOUNDS,
        "herg_thresholds": thresh_info,
        "headline": headline,
    }
    (BEST_MODEL_DIR / "config.json").write_text(json.dumps(meta, indent=2))
    print("\nSaved best model checkpoints ->", BEST_MODEL_DIR)
    print(
        f"hERG_Tier MCC: fixed(30,70)={thresh_info['fixed_mcc']:.4f} vs "
        f"nested-CV={thresh_info['nested_mcc']:.4f} -> deploy ({t1:.1f}, {t2:.1f})"
    )
    print_metrics_summary(metrics_df)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Control + Optuna HPO for Chemprop bounded-mae on censored ADMET data."
    )
    parser.add_argument(
        "--n-trials", type=int, default=10, help="Number of bounded-mae HPO trials"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch smoke test")
    args = parser.parse_args()

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    _, y_true_eval, raw_aligned = load_aligned_data()
    splits = load_splits()
    mols = [Chem.MolFromSmiles(s) for s in y_true_eval[SMILES_COL]]
    rdkit2d = load_or_compute_rdkit2d(
        y_true_eval[SMILES_COL].tolist(), RDKIT_CACHE_TRAIN, n_workers=2
    )

    epochs_default = 2 if args.smoke_test else 30
    patience_default = 2 if args.smoke_test else 10
    n_trials = 2 if args.smoke_test else args.n_trials

    records: list[dict] = []
    best_ma_rae = float("inf")
    best_bundle: tuple[str, dict, np.ndarray, Path] | None = None

    with tempfile.TemporaryDirectory(prefix="chemprop_best_staging_") as staging_root_str:
        staging_root = Path(staging_root_str)

        # 1. Apples-to-apples control: uncensored MAE with exact Chemprop defaults
        control_mae_params = {
            "use_censored": False,
            "mdck_floor": 0.001,
            "use_rdkit2d": False,
            "depth": 3,
            "message_hidden_dim": 300,
            "ffn_hidden_dim": 300,
            "ffn_num_layers": 1,
            "dropout": 0.0,
            "max_lr": 1e-3,
            "batch_size": 64,
            "epochs": epochs_default,
            "patience": patience_default,
        }
        _, _, ctrl_headline, ctrl_time = run_cv_experiment(
            "control_uncensored_mae",
            mols,
            y_true_eval,
            raw_aligned,
            splits,
            rdkit2d,
            control_mae_params,
            save_dir=None,
            seed=args.seed,
        )
        records.append(
            {
                "trial": "control_uncensored_mae",
                **control_mae_params,
                **ctrl_headline,
                "elapsed_s": round(ctrl_time, 1),
            }
        )
        pd.DataFrame(records).to_csv(EXP_DIR / "hpo_results.csv", index=False)

        # 2. Structured + Optuna TPE HPO for censored bounded-mae
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4),
        )
        # Trial 0: exact apples-to-apples bounded-mae control (same defaults as control_uncensored_mae)
        study.enqueue_trial(
            {
                "mdck_floor": 0.001,
                "use_rdkit2d": False,
                "depth": 3,
                "message_hidden_dim": 300,
                "ffn_hidden_dim": 300,
                "ffn_num_layers": 1,
                "dropout": 0.0,
                "max_lr": 1e-3,
                "batch_size": 64,
                "epochs": epochs_default,
            }
        )
        if not args.smoke_test:
            # Trial 1: pure ablation adding v1_rdkit_2d_normalized on top of bounded-mae defaults
            study.enqueue_trial(
                {
                    "mdck_floor": 0.001,
                    "use_rdkit2d": True,
                    "depth": 3,
                    "message_hidden_dim": 300,
                    "ffn_hidden_dim": 300,
                    "ffn_num_layers": 1,
                    "dropout": 0.0,
                    "max_lr": 1e-3,
                    "batch_size": 64,
                    "epochs": 30,
                }
            )
            # Trial 2: wider/deeper regularized MPNN + rdkit2d + mdck_floor=0.005
            study.enqueue_trial(
                {
                    "mdck_floor": 0.005,
                    "use_rdkit2d": True,
                    "depth": 4,
                    "message_hidden_dim": 512,
                    "ffn_hidden_dim": 512,
                    "ffn_num_layers": 2,
                    "dropout": 0.1,
                    "max_lr": 1e-3,
                    "batch_size": 64,
                    "epochs": 40,
                }
            )
            # Trial 3: smaller batch, higher dropout, 2-layer FFN + rdkit2d
            study.enqueue_trial(
                {
                    "mdck_floor": 0.001,
                    "use_rdkit2d": True,
                    "depth": 3,
                    "message_hidden_dim": 512,
                    "ffn_hidden_dim": 300,
                    "ffn_num_layers": 2,
                    "dropout": 0.2,
                    "max_lr": 1e-3,
                    "batch_size": 32,
                    "epochs": 40,
                }
            )

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_ma_rae, best_bundle
            trial_name = (
                "control_bounded_mae" if trial.number == 0 else f"hpo_trial_{trial.number:02d}"
            )
            epochs_choices = [2] if args.smoke_test else [30, 40, 50]
            params = {
                "use_censored": True,
                "mdck_floor": trial.suggest_categorical("mdck_floor", [0.001, 0.005]),
                "use_rdkit2d": trial.suggest_categorical("use_rdkit2d", [False, True]),
                "depth": trial.suggest_categorical("depth", [3, 4]),
                "message_hidden_dim": trial.suggest_categorical("message_hidden_dim", [300, 512]),
                "ffn_hidden_dim": trial.suggest_categorical("ffn_hidden_dim", [300, 512]),
                "ffn_num_layers": trial.suggest_categorical("ffn_num_layers", [1, 2]),
                "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
                "max_lr": trial.suggest_categorical("max_lr", [5e-4, 1e-3, 2e-3]),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
                "epochs": trial.suggest_categorical("epochs", epochs_choices),
                "patience": patience_default,
            }

            trial_dir = staging_root / trial_name
            oof_preds, _, headline, elapsed = run_cv_experiment(
                trial_name,
                mols,
                y_true_eval,
                raw_aligned,
                splits,
                rdkit2d,
                params,
                save_dir=trial_dir,
                seed=args.seed,
            )
            ma_rae = headline["oof_ma_rae"]
            records.append(
                {
                    "trial": trial_name,
                    **params,
                    **headline,
                    "elapsed_s": round(elapsed, 1),
                }
            )
            pd.DataFrame(records).to_csv(EXP_DIR / "hpo_results.csv", index=False)

            if ma_rae < best_ma_rae:
                if best_bundle is not None and best_bundle[3].exists():
                    shutil.rmtree(best_bundle[3])
                best_ma_rae = ma_rae
                best_bundle = (trial_name, params, oof_preds, trial_dir)
                print(f"  -> New best bounded-mae model: {trial_name} (OOF MA-RAE={ma_rae:.4f})")
            else:
                shutil.rmtree(trial_dir, ignore_errors=True)

            return ma_rae

        study.optimize(objective, n_trials=n_trials)

        assert best_bundle is not None
        save_best_artifacts(
            best_bundle[0],
            best_bundle[1],
            best_bundle[2],
            best_bundle[3],
            y_true_eval,
            splits,
        )


if __name__ == "__main__":
    main()
