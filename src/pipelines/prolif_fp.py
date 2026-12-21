"""ProLIF 3D protein-ligand interaction counts -> features/prolif/gnina.parquet."""

import json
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
from src.pipelines.receptors import PRIORITY_PROTEINS

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")

# Per-worker state initialized once per pocket pool
_WORKER_PROT: plf.Molecule | None = None
_WORKER_FP: plf.Fingerprint | None = None


def _build_pocket_prolif_mol(pocket_id: str) -> plf.Molecule:
    """Load receptor heavy atoms within box/2 + 7A, add clean Hs, and convert to ProLIF Molecule."""
    RDLogger.DisableLog("rdApp.*")
    plf.exceptions.FragmentedResidueError.on_error = "ignore"
    rec_pdb = RECEPTORS_DIR / pocket_id / "receptor.pdb"
    box = json.loads((RECEPTORS_DIR / pocket_id / "box.json").read_text())
    center = np.asarray(box["center"], dtype=float)
    half = np.asarray(box["box_size"], dtype=float) / 2.0 + 7.0

    # Strip pre-existing PDB H records (e.g. Cryo-EM 8ET9) before MolFromPDBBlock to avoid hang
    lines = [
        ln
        for ln in rec_pdb.read_text(errors="ignore").splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and ln[76:78].strip() != "H"
    ]
    keep_res = {
        (ln[21:22], ln[22:27])
        for ln in lines
        if abs(float(ln[30:38]) - center[0]) <= half[0]
        and abs(float(ln[38:46]) - center[1]) <= half[1]
        and abs(float(ln[46:54]) - center[2]) <= half[2]
    }
    sub_pdb = (
        "\n".join(ln for ln in lines if (ln[21:22], ln[22:27]) in keep_res) + "\nEND\n"
    )
    rmol = Chem.MolFromPDBBlock(sub_pdb, removeHs=True, sanitize=False)
    if rmol is None:
        raise RuntimeError(f"Failed to parse cropped receptor PDB for {pocket_id}")
    rmol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(
        rmol,
        sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
        ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
        ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
    )
    rmol = Chem.AddHs(rmol, addCoords=True, addResidueInfo=True)
    return plf.Molecule.from_rdkit(rmol)


def _init_prolif_worker(pocket_id: str) -> None:
    global _WORKER_PROT, _WORKER_FP
    RDLogger.DisableLog("rdApp.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="MDAnalysis")
    _WORKER_PROT = _build_pocket_prolif_mol(pocket_id)
    _WORKER_FP = plf.Fingerprint(parameters={"VdWContact": {"preset": "rdkit"}}, count=True)


def _prolif_one_ligand(
    sdf_path_str: str,
) -> tuple[str, list[int], list[str], list[str], list[int]]:
    assert _WORKER_PROT is not None and _WORKER_FP is not None
    fp_path = Path(sdf_path_str)
    lig_id = fp_path.stem
    suppl = Chem.SDMolSupplier(str(fp_path), removeHs=False, sanitize=False)
    ligs: list[plf.Molecule] = []
    pose_map: list[int] = []
    for pose_idx, m in enumerate(suppl):
        if m is None:
            continue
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

    if not ligs:
        return (lig_id, [], [], [], [])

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
    return (lig_id, p_idxs, residues, interactions, counts)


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
    sdf_paths = [str(p) for p in sorted((GNINA_POSES_DIR / pocket_id).glob("PHADMET-*.sdf"))]

    lig_ids: list[str] = []
    pose_idxs: list[int] = []
    residues: list[str] = []
    interactions: list[str] = []
    counts: list[int] = []

    workers = min(n_workers, os.cpu_count() or 1)
    print(
        f"[ProLIF {pocket_id}] Computing interactions for {len(sdf_paths)} ligands "
        f"(workers={workers})",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_prolif_worker,
        initargs=(pocket_id,),
    ) as ex:
        for i, (lid, p_i, res_l, int_l, cnt_l) in enumerate(
            ex.map(_prolif_one_ligand, sdf_paths, chunksize=16), 1
        ):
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
                    f"({len(counts):,d} interactions, {el / 60:.1f}m elapsed, ETA {eta:.1f}m)",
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
        f"[DONE ProLIF {pocket_id}] {n:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {(time.monotonic() - t0) / 60:.1f}m -> {dst}",
        flush=True,
    )
    return dst


def merge_prolif_gnina(
    pocket_paths: list[Path],
    out_path: Path | None = None,
    cleanup_pockets: bool = True,
) -> Path:
    """Stream per-pocket ProLIF Parquets into features/prolif/gnina.parquet."""
    dst = out_path or (FEATURES_DIR / "prolif" / "gnina.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tmp = dst.with_name(f".{dst.name}.tmp")

    ordered = sorted(
        pocket_paths,
        key=lambda p: PRIORITY_PROTEINS.index(p.stem)
        if p.stem in PRIORITY_PROTEINS
        else len(PRIORITY_PROTEINS),
    )
    total_rows = 0
    schema = pq.read_schema(ordered[0])
    with pq.ParquetWriter(
        tmp,
        schema,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id", "residue", "interaction"],
    ) as writer:
        for p in ordered:
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                writer.write_table(tbl)
                total_rows += tbl.num_rows

    os.replace(tmp, dst)
    if cleanup_pockets:
        shutil.rmtree(FEATURES_DIR / "prolif" / "_pockets", ignore_errors=True)
    print(
        f"[DONE prolif/gnina] {total_rows:,d} rows ({dst.stat().st_size / 1e6:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s -> {dst}",
        flush=True,
    )
    return dst
