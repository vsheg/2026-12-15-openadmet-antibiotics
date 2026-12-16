import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import lightning as L
import numpy as np
import pandas as pd
import torch
from chemprop import data, featurizers, models
from chemprop.featurizers.molecule import MoleculeFeaturizerRegistry
from rdkit import Chem, RDLogger

from src.config import (
    LOG10_TARGETS,
    MODELS_DIR,
    RAW_DATA_DIR,
    REGRESSION_TARGETS,
    SMILES_COL,
    SUBMISSION_REGRESSION_TARGETS,
)
from src.metrics import derive_herg_tier
from src.resources import wait_for_resources
from src.submission import save_and_verify_submissions

RDLogger.DisableLog("rdApp.*")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning.fabric").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")

EXP_DIR = Path(__file__).resolve().parent
MODEL_ROOT = MODELS_DIR / "censored_bounded_mae"
BEST_MODEL_DIR = MODEL_ROOT / "best"
RDKIT_CACHE_TEST = MODEL_ROOT / "rdkit2d_norm_test.npy"


def _rdkit2d_worker(smiles_chunk: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    feat = MoleculeFeaturizerRegistry["v1_rdkit_2d_normalized"]()
    rows = [feat(Chem.MolFromSmiles(smi)).astype(np.float32) for smi in smiles_chunk]
    return np.nan_to_num(np.vstack(rows), nan=0.0, posinf=0.0, neginf=0.0)


def load_or_compute_rdkit2d(smiles: list[str], cache_path: Path, n_workers: int = 2) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(smiles):
            return arr
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [smiles[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_rdkit2d_worker, chunks))
    arr = np.empty((len(smiles), parts[0].shape[1]), dtype=np.float32)
    for i, part in enumerate(parts):
        arr[i::n_workers] = part
    np.save(cache_path, arr)
    return arr


def predict() -> tuple[Path, Path]:
    wait_for_resources(need_gpu=True, max_vram_pct=85.0, max_ram_pct=80.0)
    config = json.loads((BEST_MODEL_DIR / "config.json").read_text())
    params = config["params"]
    target_cols = config.get("target_columns", REGRESSION_TARGETS)
    use_rdkit2d = bool(params["use_rdkit2d"])
    batch_size = int(params.get("batch_size", 64))
    t1 = float(config["herg_thresholds"]["t1"])
    t2 = float(config["herg_thresholds"]["t2"])

    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")
    smiles = test_df[SMILES_COL].tolist()
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    x_d = load_or_compute_rdkit2d(smiles, RDKIT_CACHE_TEST, n_workers=2) if use_rdkit2d else None

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    pts = [
        data.MoleculeDatapoint(mol=mols[i], x_d=x_d[i] if x_d is not None else None)
        for i in range(len(mols))
    ]
    test_dset = data.MoleculeDataset(pts, featurizer)
    test_dset.cache = True
    test_loader = data.build_dataloader(
        test_dset, batch_size=batch_size, num_workers=0, shuffle=False
    )

    ckpt_paths = sorted(BEST_MODEL_DIR.glob("fold_*.pt"))
    assert len(ckpt_paths) == 5, f"Expected 5 fold checkpoints, found {len(ckpt_paths)}"

    trainer = L.Trainer(
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )

    fold_preds = []
    for path in ckpt_paths:
        mpnn = models.MPNN.load_from_file(path)
        batches = trainer.predict(mpnn, test_loader)
        fold_preds.append(torch.cat(batches, dim=0).cpu().numpy())
        del mpnn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_preds = np.mean(fold_preds, axis=0)
    pred_df = pd.DataFrame(mean_preds, columns=target_cols)

    cal_path = BEST_MODEL_DIR / "calibrators.joblib"
    if cal_path.exists():
        cal_bundle = joblib.load(cal_path)
        calibrators = cal_bundle["calibrators"]
        bounds = cal_bundle["bounds"]
        for col, pipes in calibrators.items():
            lo, hi = bounds[col]
            x = pred_df[[col]].to_numpy(dtype=np.float64)
            cal_vals = np.mean([np.clip(p.predict(x), lo, hi) for p in pipes], axis=0)
            pred_df[col] = cal_vals

    adme_preds: dict[str, np.ndarray] = {}
    for col in SUBMISSION_REGRESSION_TARGETS:
        vals = pred_df[col].to_numpy(dtype=np.float64)
        adme_preds[col] = np.power(10.0, vals) if col in LOG10_TARGETS else vals

    herg_tiers = derive_herg_tier(pred_df["hERG_Inhibition"].to_numpy(dtype=np.float64), t1, t2)
    return save_and_verify_submissions(EXP_DIR / "submission", adme_preds, herg_tiers)


if __name__ == "__main__":
    predict()
