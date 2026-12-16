from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")

FEATURES_CACHE = PROCESSED_DATA_DIR / "features_fp_rdkit2d.npz"
DESC_NAMES = [name for name, _ in Descriptors._descList]
DESC_FUNCS = [fn for _, fn in Descriptors._descList]


def featurize_smiles(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Morgan binary (2048), Morgan count (2048), MACCS (167), and RDKit 2D descriptors."""
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles)
    morgan_bin = np.zeros((n, 2048), dtype=np.float32)
    morgan_cnt = np.zeros((n, 2048), dtype=np.float32)
    maccs = np.zeros((n, 167), dtype=np.float32)
    rdkit2d = np.zeros((n, len(DESC_FUNCS)), dtype=np.float32)

    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        morgan_bin[i] = morgan_gen.GetFingerprintAsNumPy(mol)
        morgan_cnt[i] = morgan_gen.GetCountFingerprintAsNumPy(mol)
        maccs[i] = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        vals = []
        for fn in DESC_FUNCS:
            try:
                v = float(fn(mol))
            except (ValueError, TypeError, RuntimeError, ArithmeticError):
                v = np.nan
            vals.append(v)
        rdkit2d[i] = vals

    # Replace inf/extreme overflows with NaN; downstream models or imputers handle cleanly
    rdkit2d[~np.isfinite(rdkit2d)] = np.nan
    rdkit2d = np.clip(rdkit2d, -1e6, 1e6)
    return morgan_bin, morgan_cnt, maccs, rdkit2d


def load_or_build_features(cache_path: Path = FEATURES_CACHE) -> dict[str, np.ndarray]:
    if cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    train_df = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")
    test_df = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")

    tr_mb, tr_mc, tr_maccs, tr_2d = featurize_smiles(train_df[SMILES_COL].tolist())
    te_mb, te_mc, te_maccs, te_2d = featurize_smiles(test_df[SMILES_COL].tolist())

    # Drop descriptors that are all-NaN or constant on train, median-impute remaining NaNs using train
    valid_mask = (~np.isnan(tr_2d).all(axis=0)) & (np.nanstd(tr_2d, axis=0) > 1e-12)
    tr_2d = tr_2d[:, valid_mask]
    te_2d = te_2d[:, valid_mask]
    medians = np.nanmedian(tr_2d, axis=0)
    tr_2d = np.where(np.isnan(tr_2d), medians, tr_2d).astype(np.float32)
    te_2d = np.where(np.isnan(te_2d), medians, te_2d).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train_morgan_bin": tr_mb,
        "train_morgan_cnt": tr_mc,
        "train_maccs": tr_maccs,
        "train_rdkit2d": tr_2d,
        "test_morgan_bin": te_mb,
        "test_morgan_cnt": te_mc,
        "test_maccs": te_maccs,
        "test_rdkit2d": te_2d,
    }
    np.savez_compressed(cache_path, **payload)
    print(
        f"Cached molecular features -> {cache_path} (rdkit2d={tr_2d.shape[1]} valid descriptors)"
    )
    return payload


if __name__ == "__main__":
    load_or_build_features()
