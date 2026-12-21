"""Frozen CheMeleon 2D D-MPNN embeddings -> features/chemeleon/ligands.parquet."""

import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation
from rdkit import Chem, RDLogger

from src.config import FEATURES_DIR, MODELS_DIR
from src.pipelines.conformers import load_all_ligands

DEFAULT_CKPT_PATH = MODELS_DIR / "foundation" / ".chemprop" / "chemeleon_mp.pt"


@torch.inference_mode()
def extract_chemeleon_ligands(
    out_path: Path | None = None,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    batch_size: int = 256,
) -> Path:
    """Encode all 9,298 challenge ligands with frozen CheMeleon -> chemeleon/ligands.parquet."""
    RDLogger.DisableLog("rdApp.*")
    dst = out_path or (FEATURES_DIR / "chemeleon" / "ligands.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mp = BondMessagePassing(**sd["hyper_parameters"])
    mp.load_state_dict(sd["state_dict"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp = mp.to(dev).eval()
    agg = MeanAggregation().to(dev).eval()
    featurizer = SimpleMoleculeMolGraphFeaturizer()

    ligands = load_all_ligands()
    lig_ids = [lid for _, lid, _ in ligands]
    mol_graphs = []
    for _, lid, smi in ligands:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"CheMeleon failed to parse SMILES for {lid}: {smi!r}")
        mol_graphs.append(featurizer(mol))

    out = np.empty((len(mol_graphs), mp.output_dim), dtype=np.float16)
    for start in range(0, len(mol_graphs), batch_size):
        bmg = BatchMolGraph(mol_graphs[start : start + batch_size])
        bmg.to(dev)
        emb = agg(mp(bmg), bmg.batch)
        out[start : start + batch_size] = emb.float().cpu().numpy().astype(np.float16)

    del mp, agg
    torch.cuda.empty_cache()
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite CheMeleon embeddings detected")

    flat = pa.array(np.ascontiguousarray(out).reshape(-1), type=pa.float16())
    table = pa.table(
        {
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "emb": pa.FixedSizeListArray.from_arrays(flat, out.shape[1]),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id"])
    os.replace(tmp, dst)
    print(
        f"[DONE chemeleon/ligands] {table.num_rows:,d} rows x {out.shape[1]}d "
        f"({dst.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
