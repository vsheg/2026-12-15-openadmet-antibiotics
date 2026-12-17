"""Compute and cache SAND (2D -> 3D shape-aware) embeddings and protein-ligand similarity fingerprints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sand_encoder import encode_smiles_sand

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

MANIFEST_PATH = RAW_DATA_DIR / "pdb/proteins_manifest.json"
CACHE_PATH = PROCESSED_DATA_DIR / "sand_similarity_fp.npz"


def main() -> Path:
    t0 = time.monotonic()
    manifest = json.loads(MANIFEST_PATH.read_text())

    primary_names: list[str] = []
    primary_smiles: list[str] = []
    all_names: list[str] = []
    all_smiles: list[str] = []
    for item in manifest:
        key = item["key"]
        sel = item["selected_entry"]
        lig = sel["primary_ligand"]
        assert lig is not None and lig.get("smiles"), f"Missing ligand SMILES for {key}"
        primary_names.append(f"{key}__{sel['pdb_id']}_{lig['comp_id']}")
        primary_smiles.append(lig["smiles"])
        for e in item["all_downloaded"]:
            el = e["primary_ligand"]
            if el and el.get("smiles"):
                all_names.append(f"{key}__{e['pdb_id']}_{el['comp_id']}")
                all_smiles.append(el["smiles"])

    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()

    print(
        f"Encoding {len(tr)} train + {len(te)} test + {len(primary_smiles)} primary + "
        f"{len(all_smiles)} all PDB reference ligands with SAND...",
        flush=True,
    )
    tr_emb = encode_smiles_sand(tr, batch_size=256)
    te_emb = encode_smiles_sand(te, batch_size=256)
    prim_emb = encode_smiles_sand(primary_smiles, batch_size=64)
    all_emb = encode_smiles_sand(all_smiles, batch_size=64)

    # Cosine similarity (embeddings are already L2-normalized)
    tr_sim_prim = (tr_emb @ prim_emb.T).astype(np.float32)
    te_sim_prim = (te_emb @ prim_emb.T).astype(np.float32)
    tr_sim_all = (tr_emb @ all_emb.T).astype(np.float32)
    te_sim_all = (te_emb @ all_emb.T).astype(np.float32)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        train_emb=tr_emb.astype(np.float32),
        test_emb=te_emb.astype(np.float32),
        primary_lig_emb=prim_emb.astype(np.float32),
        primary_names=np.asarray(primary_names, dtype=object),
        train_sim_primary=tr_sim_prim,
        test_sim_primary=te_sim_prim,
        all_lig_emb=all_emb.astype(np.float32),
        all_names=np.asarray(all_names, dtype=object),
        train_sim_all=tr_sim_all,
        test_sim_all=te_sim_all,
    )
    print(
        f"Cached SAND fingerprints -> {CACHE_PATH} in {time.monotonic() - t0:.1f}s | "
        f"emb={tr_emb.shape}, sim_primary={tr_sim_prim.shape} "
        f"(range [{tr_sim_prim.min():.3f}, {tr_sim_prim.max():.3f}]), "
        f"sim_all={tr_sim_all.shape}",
        flush=True,
    )
    return CACHE_PATH


if __name__ == "__main__":
    main()
