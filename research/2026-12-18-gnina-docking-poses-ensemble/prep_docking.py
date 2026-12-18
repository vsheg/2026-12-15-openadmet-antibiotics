"""Prepare clean GNINA receptor PDBs, reference ligand boxes (15 primary sites), and 3D ligand SDFs."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SMILES_COL

RDLogger.DisableLog("rdApp.*")

PDB_ROOT = RAW_DATA_DIR / "pdb"
MANIFEST_PATH = PDB_ROOT / "proteins_manifest.json"
DOCK_ROOT = PROCESSED_DATA_DIR / "gnina"
RECEPTOR_DIR = DOCK_ROOT / "receptors"
LIGAND_SDF_PATH = DOCK_ROOT / "ligands_all.sdf"

COFACTOR_RESNAMES = {"HEM", "HEC", "HEA"}


def _parse_cif_atoms(path: Path) -> list[dict]:
    """Minimal mmCIF _atom_site parser returning ATOM/HETATM records."""
    lines = path.read_text(errors="ignore").splitlines()
    cols: list[str] = []
    rows: list[dict] = []
    in_loop = False
    reading = False
    for line in lines:
        s = line.strip()
        if s == "loop_":
            in_loop = True
            cols = []
            reading = False
            continue
        if in_loop and s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            continue
        if in_loop and cols and not s.startswith("_"):
            reading = True
        if reading:
            if not s or s.startswith(("#", "_")) or s == "loop_":
                if rows:
                    break
                in_loop = False
                reading = False
                continue
            parts = s.split()
            if len(parts) < len(cols):
                continue
            rec = dict(zip(cols, parts, strict=False))
            alt = rec.get("label_alt_id", ".")
            if alt not in (".", "?", "A"):
                continue
            rows.append(
                {
                    "record": rec.get("group_PDB", "ATOM"),
                    "atom_name": rec.get("label_atom_id", "C").strip('"'),
                    "resname": rec.get("label_comp_id", "UNK"),
                    "chain": rec.get("auth_asym_id", rec.get("label_asym_id", "A"))[:1],
                    "resseq": int(
                        float(rec.get("auth_seq_id", rec.get("label_seq_id", "1")).replace("?", "1").replace(".", "1"))
                    ),
                    "x": float(rec["Cartn_x"]),
                    "y": float(rec["Cartn_y"]),
                    "z": float(rec["Cartn_z"]),
                    "elem": rec.get("type_symbol", "C").upper()[:2],
                }
            )
    return rows


def _fmt_pdb_line(serial: int, r: dict) -> str:
    aname = r["atom_name"]
    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:<4s}"
    return (
        f"{r['record']:<6s}{serial:5d} {aname_fmt} {r['resname']:>3s} "
        f"{r['chain']:1s}{r['resseq']:4d}    "
        f"{r['x']:8.3f}{r['y']:8.3f}{r['z']:8.3f}  1.00  0.00          {r['elem']:>2s}\n"
    )


def prepare_receptors() -> list[dict]:
    """Extract clean receptor PDB (protein + HEME cofactor) and reference ligand PDB per site."""
    RECEPTOR_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    prepared: list[dict] = []

    for entry in manifest:
        key = entry["key"]
        sel = entry["selected_entry"]
        src_path = Path("data") / sel["file"]
        lig_comp = sel["primary_ligand"]["comp_id"]
        rec_out = RECEPTOR_DIR / f"{key}_receptor.pdb"
        lig_out = RECEPTOR_DIR / f"{key}_reflig.pdb"

        if src_path.suffix == ".cif":
            atoms = _parse_cif_atoms(src_path)
            lig_atoms = [a for a in atoms if a["record"] == "HETATM" and a["resname"] == lig_comp]
            # Pick first chain/resseq instance of primary ligand
            if lig_atoms:
                c0, r0 = lig_atoms[0]["chain"], lig_atoms[0]["resseq"]
                lig_atoms = [a for a in lig_atoms if a["chain"] == c0 and a["resseq"] == r0]
            rec_atoms = [
                a
                for a in atoms
                if a["record"] == "ATOM"
                or (a["record"] == "HETATM" and a["resname"] in COFACTOR_RESNAMES)
            ]
            with rec_out.open("w") as f:
                for i, a in enumerate(rec_atoms, 1):
                    f.write(_fmt_pdb_line(min(i, 99999), a))
                f.write("END\n")
            with lig_out.open("w") as f:
                for i, a in enumerate(lig_atoms, 1):
                    f.write(_fmt_pdb_line(min(i, 99999), a))
                f.write("END\n")
            lig_coords = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=float)
        else:
            rec_lines: list[str] = []
            lig_groups: dict[tuple[str, str], list[str]] = {}
            for line in src_path.read_text(errors="ignore").splitlines():
                if line.startswith("MODEL ") and rec_lines:
                    break
                if line.startswith(("ATOM  ", "HETATM")):
                    alt = line[16:17]
                    if alt not in (" ", "A"):
                        continue
                    resname = line[17:20].strip()
                    if line.startswith("ATOM  ") or resname in COFACTOR_RESNAMES:
                        rec_lines.append(line[:16] + " " + line[17:] + "\n")
                    elif resname == lig_comp:
                        gid = (line[21:22], line[22:26].strip())
                        lig_groups.setdefault(gid, []).append(line[:16] + " " + line[17:] + "\n")
            best_lig = max(lig_groups.values(), key=len) if lig_groups else []
            rec_out.write_text("".join(rec_lines) + "END\n")
            lig_out.write_text("".join(best_lig) + "END\n")
            lig_coords = np.array(
                [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in best_lig],
                dtype=float,
            )

        assert len(lig_coords) >= 5, f"Missing reference ligand {lig_comp} in {src_path}!"
        center = lig_coords.mean(axis=0)
        span = lig_coords.max(axis=0) - lig_coords.min(axis=0)
        box = np.clip(span + 8.0, 18.0, 30.0)
        prepared.append(
            {
                "key": key,
                "assay": entry["assay"],
                "pdb_id": sel["pdb_id"],
                "lig_comp": lig_comp,
                "receptor_pdb": str(rec_out),
                "reflig_pdb": str(lig_out),
                "n_lig_atoms": len(lig_coords),
                "center": [round(float(x), 3) for x in center],
                "box_size": [round(float(x), 3) for x in box],
            }
        )
        print(
            f"  {key:16s} ({sel['pdb_id']} {lig_comp:5s}): n_lig={len(lig_coords):2d} | "
            f"center={np.round(center, 1)} | box={np.round(box, 1)}"
        )

    (RECEPTOR_DIR / "receptors_manifest.json").write_text(json.dumps(prepared, indent=2))
    return prepared


def _build_3d_sdf_block(args: tuple[int, str, str]) -> str:
    idx, mol_name, smi = args
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    res = AllChem.EmbedMolecule(mol, params)
    if res != 0:
        res = AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
    if res == 0:
        with suppress(RuntimeError, ValueError):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    else:
        AllChem.Compute2DCoords(mol)
    mol.SetProp("_Name", mol_name)
    mol.SetProp("mol_idx", str(idx))
    mol.SetProp("SMILES", smi)
    return Chem.MolToMolBlock(mol) + f">  <mol_idx>\n{idx}\n\n>  <SMILES>\n{smi}\n\n$$$$\n"


def prepare_ligands(n_workers: int = 16) -> Path:
    """Build deterministic 3D SDF for all 9,298 train+test molecules (with explicit Hs)."""
    if LIGAND_SDF_PATH.exists() and LIGAND_SDF_PATH.stat().st_size > 1_000_000:
        print(f"Reusing existing 3D ligand SDF -> {LIGAND_SDF_PATH}")
        return LIGAND_SDF_PATH
    DOCK_ROOT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(RAW_DATA_DIR / "pharebio_train.csv")[[SMILES_COL, "Molecule_Name"]]
    te = pd.read_csv(RAW_DATA_DIR / "pharebio_test.csv")[[SMILES_COL, "Molecule_Name"]]
    both = pd.concat([tr, te], ignore_index=True)
    tasks = [(i, str(r.Molecule_Name), str(r.SMILES)) for i, r in enumerate(both.itertuples())]
    with ProcessPoolExecutor(max_workers=min(n_workers, os.cpu_count() or 1)) as ex:
        blocks = list(ex.map(_build_3d_sdf_block, tasks, chunksize=64))
    n_ok = sum(bool(b) for b in blocks)
    LIGAND_SDF_PATH.write_text("".join(blocks))
    print(
        f"Built 3D SDF for {n_ok}/{len(tasks)} ligands -> {LIGAND_SDF_PATH} "
        f"({LIGAND_SDF_PATH.stat().st_size / 1e6:.1f} MB)"
    )
    return LIGAND_SDF_PATH


if __name__ == "__main__":
    print("=== Preparing 15 GNINA receptors ===")
    prepare_receptors()
    print("\n=== Preparing 9,298 3D ligand SDFs ===")
    prepare_ligands()
