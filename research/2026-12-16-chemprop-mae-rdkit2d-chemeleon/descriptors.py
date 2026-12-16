"""Precompute and cache NaN-free molecular descriptor matrices for Chemprop."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from chemprop.featurizers.molecule import MoleculeFeaturizerRegistry
from rdkit import Chem

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

DESC_DIR = MODELS_DIR / "chemprop_mae_rdkit2d_chemeleon" / "descriptors"

_WORKER_FEAT = None


def _init_worker(featurizer_name: str) -> None:
    global _WORKER_FEAT
    _WORKER_FEAT = MoleculeFeaturizerRegistry[featurizer_name]()


def _featurize_chunk(smiles_chunk: list[str]) -> np.ndarray:
    rows = [_WORKER_FEAT(Chem.MolFromSmiles(s)) for s in smiles_chunk]
    return np.asarray(rows, dtype=np.float32)


def compute_base_descriptor(
    smiles: list[str],
    featurizer_name: str,
    n_workers: int = 4,
) -> np.ndarray:
    """Compute a Chemprop molecule featurizer array with clean NaN/Inf handling."""
    chunk_size = max(1, (len(smiles) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [smiles[i : i + chunk_size] for i in range(0, len(smiles), chunk_size)]
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_worker, initargs=(featurizer_name,)
    ) as ex:
        parts = list(ex.map(_featurize_chunk, chunks))
    arr = np.vstack(parts).astype(np.float32)

    if featurizer_name == "v1_rdkit_2d_normalized":
        # CDF-normalized descriptors lie in [0, 1]; replace Gasteiger NaNs with prior median 0.5
        arr = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
        arr = np.clip(arr, 0.0, 1.0)
    elif featurizer_name == "rdkit_2d":
        # Signed log1p compresses heavy-tailed descriptors (e.g., Ipc) without data leakage
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
        arr = np.clip(arr, -1e6, 1e6)
        arr = np.sign(arr) * np.log1p(np.abs(arr))
    else:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    assert np.isfinite(arr).all(), f"Non-finite values remain in {featurizer_name}!"
    return arr


def ensure_descriptors(feature_set: str, n_workers: int = 4) -> tuple[Path, Path]:
    """Return cached (train_npz, test_npz) paths for the requested feature_set."""
    if feature_set == "none":
        raise ValueError("feature_set='none' does not use external descriptors.")

    DESC_DIR.mkdir(parents=True, exist_ok=True)
    tr_path = DESC_DIR / f"train_{feature_set}.npz"
    te_path = DESC_DIR / f"test_{feature_set}.npz"
    if tr_path.exists() and te_path.exists():
        return tr_path, te_path

    if feature_set == "v1_rdkit_2d_norm_morgan_count":
        tr_rd, te_rd = ensure_descriptors("v1_rdkit_2d_normalized", n_workers=n_workers)
        tr_mc, te_mc = ensure_descriptors("morgan_count", n_workers=n_workers)
        tr_arr = np.hstack([np.load(tr_rd)["arr_0"], np.load(tr_mc)["arr_0"]]).astype(np.float32)
        te_arr = np.hstack([np.load(te_rd)["arr_0"], np.load(te_mc)["arr_0"]]).astype(np.float32)
        np.savez(tr_path, tr_arr)
        np.savez(te_path, te_arr)
        print(
            f"Saved combined descriptors {feature_set}: train={tr_arr.shape}, test={te_arr.shape}"
        )
        return tr_path, te_path

    train_smiles = pd.read_csv(PROCESSED_DATA_DIR / "train_multitask.csv")[SMILES_COL].tolist()
    test_smiles = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()

    print(
        f"Computing {feature_set} for {len(train_smiles)} train + {len(test_smiles)} test mols..."
    )
    tr_arr = compute_base_descriptor(train_smiles, feature_set, n_workers=n_workers)
    te_arr = compute_base_descriptor(test_smiles, feature_set, n_workers=n_workers)
    np.savez(tr_path, tr_arr)
    np.savez(te_path, te_arr)
    print(f"Saved {feature_set}: train={tr_arr.shape}, test={te_arr.shape}")
    return tr_path, te_path


if __name__ == "__main__":
    for name in [
        "v1_rdkit_2d_normalized",
        "morgan_count",
        "rdkit_2d",
        "v1_rdkit_2d_norm_morgan_count",
    ]:
        ensure_descriptors(name, n_workers=4)
