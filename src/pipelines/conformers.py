"""Generate high-quality ETKDGv3 + MMFF94s 3D conformer ensembles per ligand."""

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

from src.config import CONFORMERS_DIR, FEATURES_DIR, ID_COL, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")


def load_all_ligands() -> list[tuple[int, str, str]]:
    """Return canonical (mol_idx, Molecule_Name, SMILES) list across train + test."""
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[[ID_COL, SMILES_COL]]
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[[ID_COL, SMILES_COL]]
    both = pd.concat([tr, te], ignore_index=True)
    return [(i, str(r[0]), str(r[1])) for i, r in enumerate(both.itertuples(index=False))]


def _embed_and_prune_one(args: tuple) -> tuple[str, int, str]:
    """Generate up to max_confs diverse low-energy conformers for one ligand -> LIGANDID.sdf."""
    idx, lig_id, smi, out_dir_str, max_confs, n_init, rmsd_thresh, energy_window, seed, force = (
        args
    )
    RDLogger.DisableLog("rdApp.*")
    out_path = Path(out_dir_str) / f"{lig_id}.sdf"

    if not force and out_path.exists() and out_path.stat().st_size > 100:
        n_existing = out_path.read_text(errors="ignore").count("$$$$")
        if n_existing >= 1:
            return (lig_id, n_existing, "cached")

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Invalid SMILES for {lig_id}: {smi}")
    mol = Chem.AddHs(mol)

    n_embed = min(n_init, max(max_confs, 25)) if mol.GetNumHeavyAtoms() >= 55 else n_init

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.onlyHeavyAtomsForRMS = True
    params.pruneRmsThresh = -1.0
    params.enforceChirality = True
    params.ignoreSmoothingFailures = True
    params.maxIterations = 50
    params.numThreads = 1

    # Probe 1 conformer first so impossible bridgehead stereoisomers fall back immediately
    if AllChem.EmbedMolecule(mol, params) == 0:
        mol.RemoveAllConformers()
        AllChem.EmbedMultipleConfs(mol, numConfs=n_embed, params=params)
    else:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) == 0:
            mol.RemoveAllConformers()
            AllChem.EmbedMultipleConfs(mol, numConfs=max(max_confs, 25), params=params)
        else:
            params.enforceChirality = False
            AllChem.EmbedMultipleConfs(mol, numConfs=max(max_confs, 25), params=params)
    cids = [c.GetId() for c in mol.GetConformers()]

    ff_type = "MMFF94s"
    scored: list[tuple[float, int]] = []

    if cids:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            res = AllChem.MMFFOptimizeMoleculeConfs(
                mol, numThreads=1, maxIters=500, mmffVariant="MMFF94s"
            )
            scored = [
                (float(e), cid)
                for cid, (status, e) in zip(cids, res, strict=True)
                if status != -1 and math.isfinite(e)
            ]
        if not scored:
            ff_type = "UFF"
            with suppress(RuntimeError, ValueError):
                res = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
                scored = [
                    (float(e), cid)
                    for cid, (status, e) in zip(cids, res, strict=True)
                    if status != -1 and math.isfinite(e)
                ]
        if not scored:
            ff_type = "ETKDGv3_raw"
            scored = [(0.0, cid) for cid in cids]
    else:
        ff_type = "2D_fallback"
        AllChem.Compute2DCoords(mol)
        scored = [(0.0, 0)]

    scored.sort(key=lambda t: t[0])
    e_min = scored[0][0]
    in_window = [(e, cid) for e, cid in scored if (e - e_min) <= energy_window] or [scored[0]]

    # Heavy-atom symmetry-aware RMSD pruning while keeping global minimum + diverse conformers
    selected: list[tuple[float, int]] = [in_window[0]]
    if len(in_window) > 1 and max_confs > 1:
        mol_noh = Chem.RemoveHs(mol)
        for e, cid in in_window[1:]:
            if len(selected) >= max_confs:
                break
            is_distinct = True
            for _, kept_cid in selected:
                try:
                    rms = rdMolAlign.GetBestRMS(
                        mol_noh, mol_noh, prbId=cid, refId=kept_cid, maxMatches=64
                    )
                except RuntimeError:
                    rms = rdMolAlign.AlignMol(mol_noh, mol_noh, prbCid=cid, refCid=kept_cid)
                if rms < rmsd_thresh:
                    is_distinct = False
                    break
            if is_distinct:
                selected.append((e, cid))

    # Write all selected conformers into one clean multi-record SDF atomically
    tmp_path = out_path.with_name(f".{lig_id}.sdf.tmp")
    writer = Chem.SDWriter(str(tmp_path))
    for rank, (energy, cid) in enumerate(selected):
        mol.SetProp("_Name", lig_id)
        mol.SetProp("mol_idx", str(idx))
        mol.SetProp("SMILES", smi)
        mol.SetProp("conf_rank", str(rank))
        mol.SetProp("ff_type", ff_type)
        mol.SetProp("ff_energy", f"{energy:.4f}")
        mol.SetProp("rel_energy_kcal", f"{energy - e_min:.4f}")
        writer.write(mol, confId=cid)
    writer.close()
    os.replace(tmp_path, out_path)
    return (lig_id, len(selected), ff_type)


def generate_all_conformers(
    max_confs: int = 20,
    n_init: int = 50,
    rmsd_thresh: float = 0.5,
    energy_window: float = 10.0,
    seed: int = 42,
    n_workers: int = 20,
    force: bool = False,
) -> Path:
    """Generate data/processed/etkdgv3/{LIGANDID}.sdf for all 9,298 ligands."""
    if max_confs > 255:
        raise ValueError(f"max_confs={max_confs} exceeds uint8 conf_idx limit (255)")
    CONFORMERS_DIR.mkdir(parents=True, exist_ok=True)
    ligands = load_all_ligands()
    manifest_path = CONFORMERS_DIR / "_manifest.json"

    if not force and manifest_path.exists():
        prev = json.loads(manifest_path.read_text())
        if (
            prev.get("n_ligands") == len(ligands)
            and prev.get("max_confs") == max_confs
            and prev.get("n_init") == n_init
            and prev.get("rmsd_thresh") == rmsd_thresh
            and prev.get("energy_window") == energy_window
            and prev.get("seed") == seed
        ):
            print(
                f"Reusing {len(ligands)} ETKDGv3 conformer ensembles -> {CONFORMERS_DIR}",
                flush=True,
            )
            return manifest_path

    tasks = [
        (
            idx,
            lig_id,
            smi,
            str(CONFORMERS_DIR),
            max_confs,
            n_init,
            rmsd_thresh,
            energy_window,
            seed,
            force,
        )
        for idx, lig_id, smi in ligands
    ]
    t0 = time.monotonic()
    counts: list[int] = []
    ff_hist: dict[str, int] = {}
    workers = min(n_workers, os.cpu_count() or 1)
    print(
        f"Generating ETKDGv3+MMFF94s conformers: {len(tasks)} ligands "
        f"(n_init={n_init}, max_confs={max_confs}, rmsd>={rmsd_thresh}A, "
        f"dE<={energy_window} kcal/mol, workers={workers})",
        flush=True,
    )

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        futs = [ex.submit(_embed_and_prune_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            _lig_id, n_c, ff_tag = fut.result()
            counts.append(n_c)
            ff_hist[ff_tag] = ff_hist.get(ff_tag, 0) + 1
            if i % 1000 == 0 or i == len(tasks):
                el = time.monotonic() - t0
                rate = i / max(el, 1e-6)
                eta_m = (len(tasks) - i) / max(rate, 1e-6) / 60.0
                print(
                    f"  [etkdgv3] {i:4d}/{len(tasks)} ({el / 60:.1f}m elapsed, "
                    f"ETA {eta_m:.1f}m, mean_confs={np.mean(counts):.2f})",
                    flush=True,
                )

    el = time.monotonic() - t0
    arr = np.asarray(counts, dtype=int)
    manifest = {
        "n_ligands": len(tasks),
        "total_conformers": int(arr.sum()),
        "mean_confs": round(float(arr.mean()), 2),
        "median_confs": float(np.median(arr)),
        "min_confs": int(arr.min()),
        "max_confs_observed": int(arr.max()),
        "max_confs": max_confs,
        "n_init": n_init,
        "rmsd_thresh": rmsd_thresh,
        "energy_window": energy_window,
        "seed": seed,
        "ff_counts": ff_hist,
        "elapsed_s": round(el, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[DONE etkdgv3] {len(tasks)} ligands ({manifest['total_conformers']:,} conformers, "
        f"mean={manifest['mean_confs']:.2f}) in {el / 60:.1f}m -> {CONFORMERS_DIR}",
        flush=True,
    )
    return manifest_path


def extract_etkdgv3_energies(out_path: Path | None = None) -> Path:
    """Extract per-conformer energies from data/processed/etkdgv3/ -> etkdgv3/energies.parquet."""
    dst = out_path or (FEATURES_DIR / "etkdgv3" / "energies.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    lig_ids: list[str] = []
    conf_idxs: list[int] = []
    ff_types: list[str] = []
    ff_energies: list[float] = []
    rel_energies: list[float] = []

    nan = math.nan
    expected = sorted(lid for _, lid, _ in load_all_ligands())
    for lig_id in expected:
        fp = CONFORMERS_DIR / f"{lig_id}.sdf"
        if not fp.exists():
            raise FileNotFoundError(f"Missing ETKDGv3 SDF for {lig_id}: {fp}")
        txt = fp.read_text(errors="ignore")
        c_idx = 0
        for raw_block in txt.split("$$$$"):
            if not raw_block.strip():
                continue
            ff_t = ""
            ff_e = nan
            rel_e = nan
            rank = c_idx
            lines = raw_block.splitlines()
            i = 0
            n_lines = len(lines)
            while i < n_lines:
                ln = lines[i]
                if ln.startswith(">"):
                    lt = ln.find("<")
                    gt = ln.find(">", lt + 1)
                    if lt != -1 and gt != -1 and i + 1 < n_lines:
                        tag = ln[lt + 1 : gt]
                        if tag == "conf_rank":
                            rank = int(lines[i + 1])
                            i += 2
                            continue
                        if tag == "ff_type":
                            ff_t = lines[i + 1].strip()
                            i += 2
                            continue
                        if tag == "ff_energy":
                            ff_e = float(lines[i + 1])
                            i += 2
                            continue
                        if tag == "rel_energy_kcal":
                            rel_e = float(lines[i + 1])
                            i += 2
                            continue
                i += 1
            lig_ids.append(lig_id)
            conf_idxs.append(rank)
            ff_types.append(ff_t)
            ff_energies.append(ff_e)
            rel_energies.append(rel_e)
            c_idx += 1

    table = pa.table(
        {
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "conf_idx": pa.array(np.asarray(conf_idxs, dtype=np.uint8), type=pa.uint8()),
            "ff_type": pa.array(ff_types, type=pa.string()),
            "ff_energy": pa.array(np.asarray(ff_energies, dtype=np.float32), type=pa.float32()),
            "rel_energy_kcal": pa.array(
                np.asarray(rel_energies, dtype=np.float32), type=pa.float32()
            ),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ligand_id", "ff_type"])
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE etkdgv3/energies] {table.num_rows:,d} rows ({dst.stat().st_size / 1e6:.2f} MB) "
        f"in {el:.1f}s -> {dst}",
        flush=True,
    )
    return dst
