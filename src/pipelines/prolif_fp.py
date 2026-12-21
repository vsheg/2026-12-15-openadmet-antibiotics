"""ProLIF 3D protein-ligand interaction counts -> features/prolif/gnina.parquet."""

import json
import multiprocessing
import os
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np
import prolif as plf
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from src.config import FEATURES_DIR, GNINA_POSES_DIR, RECEPTORS_DIR
from src.pipelines.conformers import load_all_ligands
from src.pipelines.receptors import PRIORITY_PROTEINS

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")

PROLIF_INTERACTIONS = [
    "Hydrophobic",
    "HBDonor",
    "HBAcceptor",
    "PiStacking",
    "Anionic",
    "Cationic",
    "CationPi",
    "PiCation",
    "MetalAcceptor",
    "MetalDonor",
    "XBAcceptor",
    "XBDonor",
    "VdWContact",
]

# Canonical CCD protoporphyrin IX double-bond pairs for HEM/HEC/HEA (lost when CONECT is absent)
_HEM_DOUBLE_PAIRS = (
    ("C1A", "C2A"),
    ("C3A", "C4A"),
    ("C4A", "CHB"),
    ("C1B", "NB"),
    ("C2B", "C3B"),
    ("C4B", "CHC"),
    ("C1C", "C2C"),
    ("C3C", "C4C"),
    ("C4C", "CHD"),
    ("C1D", "ND"),
    ("C2D", "C3D"),
    ("C4D", "CHA"),
    ("CAB", "CBB"),
    ("CAC", "CBC"),
    ("CGA", "O1A"),
    ("CGD", "O1D"),
)

_WORKER_PROT: plf.Molecule | None = None
_WORKER_FP: plf.Fingerprint | None = None


def _is_pdb_hydrogen(ln: str) -> bool:
    elem = ln[76:78].strip().upper()
    if elem in ("H", "D"):
        return True
    if not elem:
        aname = ln[12:16].strip().upper()
        if aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"):
            return True
    return False


def _build_full_prolif_receptor(pocket_id: str) -> plf.Molecule:
    """Prepare full cleaned receptor with pH 7.4 charges and canonical HEME bond orders."""
    RDLogger.DisableLog("rdApp.*")
    plf.exceptions.FragmentedResidueError.on_error = "ignore"
    rec_pdb = RECEPTORS_DIR / pocket_id / "receptor.pdb"

    # Strip pre-existing PDB H/D records (e.g. Cryo-EM 8ET9) before RDKit PDB parsing
    lines = [
        ln
        for ln in rec_pdb.read_text(errors="ignore").splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and not _is_pdb_hydrogen(ln)
    ]
    mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", removeHs=True, sanitize=False)
    if mol is None:
        raise RuntimeError(f"Failed to parse full receptor PDB for {pocket_id}")

    rw = Chem.RWMol(mol)
    hem_atoms_by_res: dict[tuple[str, int], dict[str, int]] = {}
    for atom in rw.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None:
            continue
        rname = info.GetResidueName().strip()
        aname = info.GetName().strip()
        # Physiological pH 7.4 formal charges for ionizable sidechains
        if (rname, aname) in (("ARG", "NH2"), ("LYS", "NZ")):
            atom.SetFormalCharge(1)
        elif (rname, aname) in (("ASP", "OD2"), ("GLU", "OE2")):
            atom.SetFormalCharge(-1)
        elif rname in ("HEM", "HEC", "HEA"):
            key = (info.GetChainId(), info.GetResidueNumber())
            hem_atoms_by_res.setdefault(key, {})[aname] = atom.GetIdx()
            if aname == "FE":
                atom.SetFormalCharge(2)
            elif aname in ("O2A", "O2D", "NA", "NC"):
                atom.SetFormalCharge(-1)

    for amap in hem_atoms_by_res.values():
        fe_idx = amap.get("FE")
        if fe_idx is not None:
            for bond in list(rw.GetAtomWithIdx(fe_idx).GetBonds()):
                other = bond.GetOtherAtomIdx(fe_idx)
                oinfo = rw.GetAtomWithIdx(other).GetPDBResidueInfo()
                if oinfo and oinfo.GetName().strip() not in ("NA", "NB", "NC", "ND"):
                    rw.RemoveBond(fe_idx, other)
        for a1, a2 in _HEM_DOUBLE_PAIRS:
            if a1 in amap and a2 in amap:
                b = rw.GetBondBetweenAtoms(amap[a1], amap[a2])
                if b is not None:
                    b.SetBondType(Chem.BondType.DOUBLE)

    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(
        mol,
        sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
        ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
    )
    mol = Chem.AddHs(mol, addCoords=True, addResidueInfo=True)
    return plf.Molecule.from_rdkit(mol)


def _init_prolif_worker(pocket_id: str) -> None:
    global _WORKER_PROT, _WORKER_FP
    RDLogger.DisableLog("rdApp.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")
    _WORKER_PROT = _build_full_prolif_receptor(pocket_id)
    _WORKER_FP = plf.Fingerprint(
        PROLIF_INTERACTIONS,
        parameters={"VdWContact": {"preset": "rdkit"}},
        count=True,
    )


def _prolif_one_ligand(
    sdf_path_str: str,
) -> tuple[str, list[int], list[str], list[str], list[int], int]:
    assert _WORKER_PROT is not None and _WORKER_FP is not None
    fp_path = Path(sdf_path_str)
    lig_id = fp_path.stem
    suppl = Chem.SDMolSupplier(str(fp_path), removeHs=False, sanitize=False)
    ligs: list[plf.Molecule] = []
    pose_map: list[int] = []
    n_failed = 0
    for pose_idx, m in enumerate(suppl):
        if m is None:
            n_failed += 1
            continue
        ok = False
        with suppress(RuntimeError, ValueError):
            m.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                m,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            )
            m = Chem.AddHs(m, addCoords=True)
            ligs.append(plf.Molecule.from_rdkit(m))
            pose_map.append(pose_idx)
            ok = True
        if not ok:
            n_failed += 1

    if not ligs:
        return (lig_id, [], [], [], [], n_failed)

    _WORKER_FP.run_from_iterable(ligs, _WORKER_PROT, n_jobs=1, progress=False)
    p_idxs: list[int] = []
    residues: list[str] = []
    interactions: list[str] = []
    counts: list[int] = []
    for local_i, res_map in _WORKER_FP.ifp.items():
        real_pose_idx = pose_map[local_i]
        for (_lres, pres), inter_map in res_map.items():
            res_str = str(pres)
            for iname, meta in inter_map.items():
                cnt = len(meta)
                if cnt > 0:
                    p_idxs.append(real_pose_idx)
                    residues.append(res_str)
                    interactions.append(iname)
                    counts.append(cnt)
    return (lig_id, p_idxs, residues, interactions, counts, n_failed)


def extract_prolif_gnina_pocket(
    pocket_id: str,
    n_workers: int = 16,
    force: bool = False,
) -> Path:
    """Compute sparse ProLIF counts for all poses of one pocket -> prolif/_pockets/{pocket_id}.parquet."""
    out_dir = FEATURES_DIR / "prolif" / "_pockets"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{pocket_id}.parquet"
    if not force and dst.exists() and dst.stat().st_size > 1000:
        print(f"Reusing cached ProLIF pocket -> {dst}", flush=True)
        return dst

    t0 = time.monotonic()
    box = json.loads((RECEPTORS_DIR / pocket_id / "box.json").read_text())
    pdb_id = box["pdb_id"]
    expected = sorted(lid for _, lid, _ in load_all_ligands())
    sdf_paths = []
    for lid in expected:
        fp = GNINA_POSES_DIR / pocket_id / f"{lid}.sdf"
        if not fp.exists():
            raise FileNotFoundError(f"Missing GNINA SDF for {pocket_id}/{lid}: {fp}")
        sdf_paths.append(str(fp))

    lig_ids: list[str] = []
    pose_idxs: list[int] = []
    residues: list[str] = []
    interactions: list[str] = []
    counts: list[int] = []
    total_failed = 0

    workers = min(n_workers, os.cpu_count() or 1)
    print(
        f"[ProLIF {pocket_id}] Computing full-receptor interactions for {len(sdf_paths)} ligands "
        f"(workers={workers})",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_prolif_worker,
        initargs=(pocket_id,),
    ) as ex:
        for i, (lid, p_i, res_l, int_l, cnt_l, n_fail) in enumerate(
            ex.map(_prolif_one_ligand, sdf_paths, chunksize=16), 1
        ):
            total_failed += n_fail
            if p_i:
                lig_ids.extend([lid] * len(p_i))
                pose_idxs.extend(p_i)
                residues.extend(res_l)
                interactions.extend(int_l)
                counts.extend(cnt_l)
            if i % 2000 == 0 or i == len(sdf_paths):
                el = time.monotonic() - t0
                eta = (el / i) * (len(sdf_paths) - i) / 60.0
                print(
                    f"  [ProLIF {pocket_id:15s}] {i:4d}/{len(sdf_paths)} "
                    f"({len(counts):,d} interactions, failed_poses={total_failed}, "
                    f"{el / 60:.1f}m elapsed, ETA {eta:.1f}m)",
                    flush=True,
                )

    n = len(counts)
    table = pa.table(
        {
            "pdb_id": pa.array([pdb_id] * n, type=pa.string()),
            "pocket_id": pa.array([pocket_id] * n, type=pa.string()),
            "ligand_id": pa.array(lig_ids, type=pa.string()),
            "pose_idx": pa.array(np.asarray(pose_idxs, dtype=np.uint8), type=pa.uint8()),
            "residue": pa.array(residues, type=pa.string()),
            "interaction": pa.array(interactions, type=pa.string()),
            "count": pa.array(np.asarray(counts, dtype=np.uint16), type=pa.uint16()),
        }
    )
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id", "residue", "interaction"],
    )
    os.replace(tmp, dst)
    print(
        f"[DONE ProLIF {pocket_id}] {n:,d} rows (failed_poses={total_failed}, "
        f"{dst.stat().st_size / 1e6:.1f} MB) in {(time.monotonic() - t0) / 60:.1f}m -> {dst}",
        flush=True,
    )
    return dst


def extract_prolif_gnina_all(
    pocket_ids: list[str] | None = None,
    out_path: Path | None = None,
    n_workers: int = 16,
    force: bool = False,
) -> Path:
    """Compute ProLIF for all 15 pockets (resumable per pocket) -> features/prolif/gnina.parquet."""
    targets = pocket_ids or PRIORITY_PROTEINS
    pocket_paths = [
        extract_prolif_gnina_pocket(pid, n_workers=n_workers, force=force) for pid in targets
    ]
    dst = out_path or (FEATURES_DIR / "prolif" / "gnina.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tmp = dst.with_name(f".{dst.name}.tmp")

    total_rows = 0
    schema = pq.read_schema(pocket_paths[0])
    with pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id", "residue", "interaction"],
    ) as writer:
        for p in pocket_paths:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                writer.write_table(tbl)
                total_rows += tbl.num_rows

    os.replace(tmp, dst)
    shutil.rmtree(FEATURES_DIR / "prolif" / "_pockets", ignore_errors=True)
    print(
        f"[DONE prolif/gnina] {total_rows:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
