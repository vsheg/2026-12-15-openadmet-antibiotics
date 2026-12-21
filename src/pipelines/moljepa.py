"""Mol-JEPA multimodal embeddings (cls + 12 modalities) -> features/moljepa/ligands.parquet."""

import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import RDLogger
from safetensors.torch import load_file
from torch_geometric.data import Batch
from torch_geometric.utils import dense_to_sparse
from transformers import AutoConfig, AutoModel

from src.config import FEATURES_DIR, MODELS_DIR
from src.pipelines.conformers import load_all_ligands

DEFAULT_MODEL_DIR = MODELS_DIR / "foundation" / "mol-jepa"

_WORKER_FEAT = None


def _init_molfeat_worker() -> None:
    global _WORKER_FEAT
    from molfeat.calc.atom import AtomCalculator
    from molfeat.calc.bond import EdgeMatCalculator
    from molfeat.trans.graph import AdjGraphTransformer

    RDLogger.DisableLog("rdApp.*")
    _WORKER_FEAT = AdjGraphTransformer(
        atom_featurizer=AtomCalculator(),
        bond_featurizer=EdgeMatCalculator(),
        explicit_hydrogens=True,
        self_loop=False,
        canonical_atom_order=True,
        dtype=torch.float,
    )


def _featurize_one_smiles(smi: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact match to Mol-JEPA GraphFeaturizer.encode returning numpy arrays for IPC."""
    assert _WORKER_FEAT is not None
    features = _WORKER_FEAT(_WORKER_FEAT.preprocess([smi])[0][0])
    adj, atoms, bonds = features[0]
    edge_index = dense_to_sparse(torch.as_tensor(adj))[0]
    x_np = np.asarray(atoms, dtype=np.float32)
    ei_np = edge_index.numpy().astype(np.int64)
    ea_np = np.asarray(bonds[ei_np[0], ei_np[1], :], dtype=np.float32)
    return x_np, ei_np, ea_np


@torch.inference_mode()
def extract_moljepa_ligands(
    out_path: Path | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
    batch_size: int = 128,
    n_workers: int = 16,
) -> Path:
    """Encode all 9,298 ligands with Mol-JEPA (cls + 12 modalities) -> moljepa/ligands.parquet."""
    RDLogger.DisableLog("rdApp.*")
    dst = out_path or (FEATURES_DIR / "moljepa" / "ligands.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    ligands = sorted(load_all_ligands(), key=lambda t: t[1])
    lig_ids = [lid for _, lid, _ in ligands]
    smiles = [smi for _, _, smi in ligands]

    # Parallel CPU graph featurization (exact molfeat AdjGraphTransformer)
    workers = min(n_workers, os.cpu_count() or 1)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_molfeat_worker,
    ) as ex:
        graphs = list(ex.map(_featurize_one_smiles, smiles, chunksize=64))
    t_feat = time.monotonic() - t0
    print(f"[Mol-JEPA] Featurized {len(graphs)} graphs in {t_feat:.1f}s (workers={workers})", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    hf_model = AutoModel.from_config(cfg, trust_remote_code=True)
    hf_model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    hf_model = hf_model.to(dev).eval()

    # Reuse the exact MultimodalData & from_data_list loaded with the HF model
    mod_ns = sys.modules[hf_model.__class__.__module__]
    multimodal_data_cls = mod_ns.MultimodalData
    from_data_list = mod_ns.from_data_list

    mod_names = [m["name"] for m in hf_model.model.modalities_spec]
    all_modalities = ["cls", *mod_names]
    n_mods = len(all_modalities)
    dim = hf_model.model.hidden_dim

    n_ligs = len(lig_ids)
    out_emb = np.empty((n_ligs, n_mods, dim), dtype=np.float16)

    for start in range(0, n_ligs, batch_size):
        end = min(start + batch_size, n_ligs)
        data_list = []
        for x_np, ei_np, ea_np in graphs[start:end]:
            d = multimodal_data_cls()
            d.add_graph(
                "graph",
                x=torch.from_numpy(x_np),
                edge_index=torch.from_numpy(ei_np),
                edge_attr=torch.from_numpy(ea_np),
            )
            data_list.append(d)

        batch = from_data_list(Batch, data_list, follow_batch=["graph_x"]).to(dev)
        bsz = end - start
        modalities = [
            f"{m['name']}_x_ptr" if f"{m['name']}_x_ptr" in batch else None
            for m in hf_model.model.modalities_spec
        ]
        active_per_mod = [
            batch[k][1:] - batch[k][:-1]
            if k is not None
            else torch.zeros(bsz, device=dev)
            for k in modalities
        ]
        active_mask = (torch.stack(active_per_mod) > 0).t()
        pred_mask = active_mask.clone()

        targets = hf_model.model.encode(batch, modalities, active_mask)
        preds, cls_tok, _ = hf_model.model.predict(targets, pred_mask, active_mask)
        # Stack [cls, 12 predicted modalities] -> [B, 13, 512]
        stacked = torch.cat([cls_tok.unsqueeze(1), preds], dim=1)
        out_emb[start:end] = stacked.float().cpu().numpy().astype(np.float16)

    del hf_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not np.isfinite(out_emb).all():
        raise RuntimeError("Non-finite Mol-JEPA embeddings detected")

    flat_lids = [lid for lid in lig_ids for _ in range(n_mods)]
    flat_mods = all_modalities * n_ligs
    flat_emb = np.ascontiguousarray(out_emb.reshape(n_ligs * n_mods, dim), dtype=np.float16)

    table = pa.table(
        {
            "ligand_id": pa.array(flat_lids, type=pa.string()),
            "modality": pa.array(flat_mods, type=pa.string()),
            "emb": pa.FixedSizeListArray.from_arrays(
                pa.array(flat_emb.reshape(-1), type=pa.float16()), dim
            ),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id", "modality"])
    os.replace(tmp, dst)
    print(
        f"[DONE moljepa/ligands] {table.num_rows:,d} rows ({n_ligs} x {n_mods} modalities x {dim}d, "
        f"{dst.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
