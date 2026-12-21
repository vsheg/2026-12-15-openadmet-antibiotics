"""RDKit 2D count fingerprints and 217 2D descriptors -> features/rdkit/*.parquet.

Usage:
    redun run src/pipelines/rdkit_feat.py build_rdkit_features
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator as rfg
from redun import File, task

from src.config import FEATURES_DIR
from src.pipelines.conformers import load_all_ligands

redun_namespace = "openadmet"

_FP_DIM, _MACCS_DIM = 2048, 167
_FP_NAMES = ("ecfp4", "ecfp6", "fcfp4", "fcfp6", "atompair", "torsion", "rdk")
_GENS: dict[str, object] = {}
_DESCS: list[object] = []


def _init_fp() -> None:
    RDLogger.DisableLog("rdApp.*")
    finv = rfg.GetMorganFeatureAtomInvGen()
    _GENS.update(
        ecfp4=rfg.GetMorganGenerator(radius=2, fpSize=_FP_DIM, includeChirality=True),
        ecfp6=rfg.GetMorganGenerator(radius=3, fpSize=_FP_DIM, includeChirality=True),
        fcfp4=rfg.GetMorganGenerator(radius=2, fpSize=_FP_DIM, includeChirality=True, atomInvariantsGenerator=finv),
        fcfp6=rfg.GetMorganGenerator(radius=3, fpSize=_FP_DIM, includeChirality=True, atomInvariantsGenerator=finv),
        atompair=rfg.GetAtomPairGenerator(fpSize=_FP_DIM, includeChirality=True),
        torsion=rfg.GetTopologicalTorsionGenerator(fpSize=_FP_DIM, includeChirality=True),
        rdk=rfg.GetRDKitFPGenerator(fpSize=_FP_DIM),
    )


def _fp_chunk(smiles: list[str]) -> dict[str, np.ndarray]:
    out = {k: np.empty((len(smiles), _FP_DIM), dtype=np.uint8) for k in _FP_NAMES}
    out["maccs"] = np.empty((len(smiles), _MACCS_DIM), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi!r}")
        for k in _FP_NAMES:
            out[k][i] = np.minimum(_GENS[k].GetCountFingerprintAsNumPy(mol), 255)
        out["maccs"][i] = np.fromiter(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8, count=_MACCS_DIM)
    return out


def _init_desc() -> None:
    RDLogger.DisableLog("rdApp.*")
    _DESCS[:] = [fn for _, fn in Descriptors._descList]


def _desc_chunk(smiles: list[str]) -> np.ndarray:
    f32_max = float(np.finfo(np.float32).max)
    out = np.full((len(smiles), len(_DESCS)), np.nan, dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi!r}")
        for j, fn in enumerate(_DESCS):
            try:
                v = float(fn(mol))
            except (ValueError, TypeError, RuntimeError, ArithmeticError):
                continue
            if np.isfinite(v) and abs(v) <= f32_max:
                out[i, j] = np.float32(v)
    return out


def _map_ligands(fn, init, n_workers: int, chunk_size: int = 256) -> tuple[list[str], list]:
    ligs = sorted(load_all_ligands(), key=lambda t: t[1])
    lig_ids = [lid for _, lid, _ in ligs]
    smiles = [smi for _, _, smi in ligs]
    chunks = [smiles[i : i + chunk_size] for i in range(0, len(smiles), chunk_size)]
    workers = min(n_workers, os.cpu_count() or 1, len(chunks))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=init) as ex:
        return lig_ids, list(ex.map(fn, chunks))


def _write_parquet(dst: Path, columns: dict[str, pa.Array]) -> File:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(pa.table(columns), tmp, compression="zstd", use_dictionary=["ligand_id"])
    os.replace(tmp, dst)
    return File(str(dst))


@task(executor="cpu")
def save_rdkit_fingerprints(n_workers: int = 16) -> File:
    lig_ids, blocks = _map_ligands(_fp_chunk, _init_fp, n_workers)
    cols: dict[str, pa.Array] = {"ligand_id": pa.array(lig_ids, type=pa.string())}
    for k in (*_FP_NAMES, "maccs"):
        mat = np.ascontiguousarray(np.concatenate([b[k] for b in blocks], axis=0), dtype=np.uint8)
        cols[k] = pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1), type=pa.uint8()), mat.shape[1])
    return _write_parquet(FEATURES_DIR / "rdkit" / "fingerprints.parquet", cols)


@task(executor="cpu")
def save_rdkit_descriptors(n_workers: int = 16) -> File:
    lig_ids, blocks = _map_ligands(_desc_chunk, _init_desc, n_workers)
    mat = np.concatenate(blocks, axis=0)
    cols: dict[str, pa.Array] = {"ligand_id": pa.array(lig_ids, type=pa.string())}
    for j, (name, _) in enumerate(Descriptors._descList):
        cols[name] = pa.array(mat[:, j], type=pa.float32(), from_pandas=True)
    return _write_parquet(FEATURES_DIR / "rdkit" / "2d-descriptors.parquet", cols)


@task()
def build_rdkit_features(n_workers: int = 16) -> dict[str, File]:
    return {
        "rdkit/fingerprints": save_rdkit_fingerprints(n_workers=n_workers),
        "rdkit/2d-descriptors": save_rdkit_descriptors(n_workers=n_workers),
    }
