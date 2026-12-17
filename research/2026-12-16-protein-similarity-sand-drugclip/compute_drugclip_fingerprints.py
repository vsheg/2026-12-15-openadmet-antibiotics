"""Compute and cache DrugCLIP (3D pocket <-> 3D ligand) embeddings and protein-pocket similarity fingerprints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from download_pdbs import parse_atoms_pdb_or_cif
from drugclip_encoder import (
    crop_pocket_around_ligand,
    encode_pocket_coords,
    encode_smiles_drugclip,
    load_drugclip_model,
)

from src.config import PROCESSED_DATA_DIR, PROJ_ROOT, RAW_DATA_DIR, SMILES_COL

MANIFEST_PATH = RAW_DATA_DIR / "pdb/proteins_manifest.json"
CACHE_PATH = PROCESSED_DATA_DIR / "drugclip_similarity_fp.npz"


def extract_pocket_embedding(model, entry: dict) -> np.ndarray | None:
    lig = entry.get("primary_ligand")
    if not lig:
        return None
    path = PROJ_ROOT / entry["file"]
    if not path.exists():
        path = PROJ_ROOT / "data" / entry["file"]
    prot, het = parse_atoms_pdb_or_cif(path)
    lig_atoms = [a for a in het if a["res"] == lig["comp_id"]]
    if not lig_atoms or not prot:
        return None
    # Group ligand atoms by (chain, resseq), take the largest instance (complete ligand)
    groups: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for a in lig_atoms:
        groups.setdefault((a["chain"], a["resseq"]), []).append(a["xyz"])
    lig_xyz = np.asarray(max(groups.values(), key=len), dtype=np.float32)

    prot_syms = [a["elem"] for a in prot]
    prot_xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float32)
    prot_res_ids = [f"{a['chain']}:{a['resseq']}" for a in prot]
    pkt_syms, pkt_xyz = crop_pocket_around_ligand(
        prot_syms, prot_xyz, lig_xyz, cutoff=6.0, residue_ids=prot_res_ids
    )
    if len(pkt_syms) < 5:
        return None
    return encode_pocket_coords(model, pkt_syms, pkt_xyz, max_pocket_atoms=256, seed=1)


def main() -> Path:
    t0 = time.monotonic()
    manifest = json.loads(MANIFEST_PATH.read_text())
    model = load_drugclip_model(device="cuda")

    primary_names: list[str] = []
    primary_embs: list[np.ndarray] = []
    all_names: list[str] = []
    all_embs: list[np.ndarray] = []

    print("Encoding 3D protein pockets from downloaded PDBs with DrugCLIP...", flush=True)
    for item in manifest:
        key = item["key"]
        sel = item["selected_entry"]
        sel_emb = extract_pocket_embedding(model, sel)
        assert sel_emb is not None, f"Failed to extract primary pocket for {key} ({sel['pdb_id']})"
        primary_names.append(f"{key}__{sel['pdb_id']}_{sel['primary_ligand']['comp_id']}")
        primary_embs.append(sel_emb)

        for e in item["all_downloaded"]:
            if not e.get("primary_ligand"):
                continue
            emb = sel_emb if e["pdb_id"] == sel["pdb_id"] else extract_pocket_embedding(model, e)
            if emb is not None:
                all_names.append(f"{key}__{e['pdb_id']}_{e['primary_ligand']['comp_id']}")
                all_embs.append(emb)

    prim_pkt = np.vstack(primary_embs).astype(np.float32)
    all_pkt = np.vstack(all_embs).astype(np.float32)
    print(
        f"Encoded {len(primary_names)} primary pockets + {len(all_names)} total pockets "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[SMILES_COL].tolist()
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[SMILES_COL].tolist()

    t1 = time.monotonic()
    print(
        f"Encoding {len(tr)} train + {len(te)} test 3D conformers (n_confs=3) with DrugCLIP...",
        flush=True,
    )
    tr_emb = encode_smiles_drugclip(model, tr, n_confs=3, batch_size=128, n_workers=12)
    te_emb = encode_smiles_drugclip(model, te, n_confs=3, batch_size=128, n_workers=12)
    print(f"Encoded all {len(tr) + len(te)} molecules in {time.monotonic() - t1:.1f}s", flush=True)

    # Cosine similarity (embeddings are L2-normalized)
    tr_sim_prim = (tr_emb @ prim_pkt.T).astype(np.float32)
    te_sim_prim = (te_emb @ prim_pkt.T).astype(np.float32)
    tr_sim_all = (tr_emb @ all_pkt.T).astype(np.float32)
    te_sim_all = (te_emb @ all_pkt.T).astype(np.float32)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        train_emb=tr_emb.astype(np.float32),
        test_emb=te_emb.astype(np.float32),
        primary_pkt_emb=prim_pkt,
        primary_names=np.asarray(primary_names, dtype=object),
        train_sim_primary=tr_sim_prim,
        test_sim_primary=te_sim_prim,
        all_pkt_emb=all_pkt,
        all_names=np.asarray(all_names, dtype=object),
        train_sim_all=tr_sim_all,
        test_sim_all=te_sim_all,
    )
    print(
        f"Cached DrugCLIP fingerprints -> {CACHE_PATH} in {time.monotonic() - t0:.1f}s total | "
        f"emb={tr_emb.shape}, sim_primary={tr_sim_prim.shape} "
        f"(range [{tr_sim_prim.min():.3f}, {tr_sim_prim.max():.3f}]), "
        f"sim_all={tr_sim_all.shape}",
        flush=True,
    )
    return CACHE_PATH


if __name__ == "__main__":
    main()
