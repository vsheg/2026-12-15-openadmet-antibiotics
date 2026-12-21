"""GNINA GPU+CPU docking pipeline writing clean per-ligand SDFs under poses/{PROTID}/{LIGID}.sdf."""

import gzip
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import (
    CONFORMERS_DIR,
    FEATURES_DIR,
    GNINA_POSES_DIR,
    MODELS_DIR,
    PROJ_ROOT,
    RECEPTORS_DIR,
)
from src.pipelines.conformers import load_all_ligands
from src.pipelines.receptors import PRIORITY_PROTEINS

GNINA_BIN = MODELS_DIR / "external" / "gnina" / "gnina"
TMP_WORK_ROOT = Path("/tmp/gnina_work")


def _cudnn_env() -> dict[str, str]:
    env = os.environ.copy()
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        PROJ_ROOT / f".venv/lib/{py_ver}/site-packages/nvidia/cudnn/lib",
        Path(sys.prefix) / f"lib/{py_ver}/site-packages/nvidia/cudnn/lib",
    ]
    for c in candidates:
        if c.is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{c}:{prev}" if prev else str(c)
            break
    return env


def _first_sdf_block(path: Path) -> str:
    """Extract only the lowest-energy conformer (first SDF record) from LIGANDID.sdf."""
    txt = path.read_text(errors="ignore")
    idx = txt.find("$$$$")
    if idx == -1:
        raise ValueError(f"Malformed SDF (missing $$$$): {path}")
    return txt[: idx + 4].rstrip("\r\n") + "\n"


def _stage_tmp_shards(lig_ids: list[str], work_dir: Path, n_shards: int) -> list[Path]:
    """Stage size-balanced ephemeral ligand shards in /tmp so zero shard files touch data/."""
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    blocks = [_first_sdf_block(CONFORMERS_DIR / f"{lid}.sdf") for lid in lig_ids]
    blocks.sort(key=len, reverse=True)
    paths: list[Path] = []
    for i in range(n_shards):
        chunk = blocks[i::n_shards]
        if not chunk:
            continue
        sp = shards_dir / f"shard_{i:03d}.sdf"
        sp.write_text("".join(chunk))
        paths.append(sp)
    return paths


def _dock_shard_to_ligands(
    pocket_id: str,
    rec_pdb: Path,
    box: dict,
    shard_path: Path,
    out_gz: Path,
    poses_dir: Path,
    num_modes: int,
    exhaustiveness: int,
    cnn_scoring: str,
    cnn_model: str,
    cpus_per_worker: int,
    seed: int,
    env: dict[str, str],
) -> tuple[int, int]:
    """Run GNINA on one /tmp shard and write clean poses/{PROTID}/{LIGID}.sdf files immediately."""
    cx, cy, cz = box["center"]
    sx, sy, sz = box["box_size"]
    cmd = [
        str(GNINA_BIN),
        "-r",
        str(rec_pdb),
        "-l",
        str(shard_path),
        "--center_x",
        str(cx),
        "--center_y",
        str(cy),
        "--center_z",
        str(cz),
        "--size_x",
        str(sx),
        "--size_y",
        str(sy),
        "--size_z",
        str(sz),
        "--num_modes",
        str(num_modes),
        "--exhaustiveness",
        str(exhaustiveness),
        "--cnn_scoring",
        cnn_scoring,
        "--cpu",
        str(cpus_per_worker),
        "--seed",
        str(seed),
        "-o",
        str(out_gz),
        "--quiet",
    ]
    if cnn_model and cnn_model != "default":
        cmd.extend(["--cnn", cnn_model])

    res = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if res.returncode != 0 or not out_gz.exists() or out_gz.stat().st_size < 50:
        raise RuntimeError(
            f"GNINA failed on {pocket_id}/{shard_path.name} (rc={res.returncode}): "
            f"{res.stderr[-500:]}"
        )

    # Stream shard poses directly into poses/{PROTID}/{LIGID}.sdf
    by_lig: dict[str, list[str]] = {}
    with gzip.open(out_gz, "rt", errors="ignore") as gz:
        buf: list[str] = []
        for line in gz:
            buf.append(line)
            if line.strip() == "$$$$":
                block = "".join(buf)
                buf = []
                lig_id = block.splitlines()[0].strip()
                if lig_id:
                    by_lig.setdefault(lig_id, []).append(block)

    n_poses = 0
    for lig_id, pose_blocks in by_lig.items():
        dst = poses_dir / f"{lig_id}.sdf"
        tmp = poses_dir / f".{lig_id}.sdf.tmp"
        tmp.write_text("".join(pose_blocks))
        os.replace(tmp, dst)
        n_poses += len(pose_blocks)

    out_gz.unlink(missing_ok=True)
    return (len(by_lig), n_poses)


def dock_protein(
    pocket_id: str,
    num_modes: int = 40,
    exhaustiveness: int = 2,
    cnn_scoring: str = "rescore",
    cnn_model: str = "fast",
    workers: int = 20,
    cpus_per_worker: int = 1,
    n_shards: int = 120,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Dock all ligands against pocket_id -> data/processed/gnina/poses/{pocket_id}/{LIGID}.sdf."""
    if num_modes > 255:
        raise ValueError(f"num_modes={num_modes} exceeds uint8 pose_idx limit (255)")
    ligands = load_all_ligands()
    all_lig_ids = [lig_id for _, lig_id, _ in ligands]
    poses_dir = GNINA_POSES_DIR / pocket_id
    manifest_path = poses_dir / "_manifest.json"

    if not force and manifest_path.exists():
        prev = json.loads(manifest_path.read_text())
        if prev.get("n_ligands") == len(all_lig_ids) and (
            prev.get("migrated_from_shards")
            or (
                prev.get("num_modes") == num_modes
                and prev.get("exhaustiveness") == exhaustiveness
                and prev.get("cnn_scoring") == cnn_scoring
                and prev.get("cnn_model") == cnn_model
            )
        ):
            print(
                f"Reusing completed docking for {pocket_id} ({prev['n_ligands']} ligands, "
                f"{prev.get('n_poses', 0):,} poses) -> {poses_dir}",
                flush=True,
            )
            return manifest_path

    if not GNINA_BIN.exists():
        raise FileNotFoundError(f"Missing GNINA binary: {GNINA_BIN}")

    rec_dir = RECEPTORS_DIR / pocket_id
    rec_pdb = rec_dir / "receptor.pdb"
    box_path = rec_dir / "box.json"
    if not rec_pdb.exists() or not box_path.exists():
        raise FileNotFoundError(f"Missing prepared receptor for {pocket_id} in {rec_dir}")
    box = json.loads(box_path.read_text())

    poses_dir.mkdir(parents=True, exist_ok=True)
    # Resume cleanly at per-ligand granularity if partially completed (unless force=True)
    if force:
        todo_lig_ids = all_lig_ids
    else:
        todo_lig_ids = [
            lid
            for lid in all_lig_ids
            if not (poses_dir / f"{lid}.sdf").exists()
            or (poses_dir / f"{lid}.sdf").stat().st_size < 100
        ]

    t0 = time.monotonic()
    if todo_lig_ids:
        work_dir = TMP_WORK_ROOT / f"{os.getpid()}_{pocket_id}"
        shutil.rmtree(work_dir, ignore_errors=True)
        out_tmp_dir = work_dir / "out"
        out_tmp_dir.mkdir(parents=True, exist_ok=True)
        env = _cudnn_env()

        try:
            eff_shards = min(n_shards, len(todo_lig_ids))
            shard_paths = _stage_tmp_shards(todo_lig_ids, work_dir, eff_shards)
            print(
                f"[GNINA {pocket_id}] Docking {len(todo_lig_ids)}/{len(all_lig_ids)} ligands "
                f"(exh={exhaustiveness}, modes={num_modes}, cnn={cnn_model}, "
                f"workers={workers}x{cpus_per_worker}CPU, tmp_shards={len(shard_paths)})",
                flush=True,
            )
            done_shards = 0
            done_ligs = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(
                        _dock_shard_to_ligands,
                        pocket_id,
                        rec_pdb,
                        box,
                        sp,
                        out_tmp_dir / f"{sp.stem}.sdf.gz",
                        poses_dir,
                        num_modes,
                        exhaustiveness,
                        cnn_scoring,
                        cnn_model,
                        cpus_per_worker,
                        seed,
                        env,
                    ): sp.name
                    for sp in shard_paths
                }
                for fut in as_completed(futs):
                    n_l, _n_p = fut.result()
                    done_shards += 1
                    done_ligs += n_l
                    if done_shards % max(1, len(shard_paths) // 8) == 0 or done_shards == len(
                        shard_paths
                    ):
                        el = time.monotonic() - t0
                        rem = len(shard_paths) - done_shards
                        eta_m = (el / done_shards) * rem / 60.0 if rem else 0.0
                        print(
                            f"  [{pocket_id:15s}] {done_shards:3d}/{len(shard_paths)} shards | "
                            f"{done_ligs:4d}/{len(todo_lig_ids)} ligs "
                            f"({el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)",
                            flush=True,
                        )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    # Tally final directory state cleanly
    n_present = 0
    total_poses = 0
    missing_ligs: list[str] = []
    for lid in all_lig_ids:
        fp = poses_dir / f"{lid}.sdf"
        if fp.exists() and fp.stat().st_size > 100:
            n_present += 1
            total_poses += fp.read_text(errors="ignore").count("$$$$")
        else:
            missing_ligs.append(lid)

    el = time.monotonic() - t0
    manifest = {
        "pocket_id": pocket_id,
        "pdb_id": box.get("pdb_id"),
        "n_ligands": n_present,
        "n_expected": len(all_lig_ids),
        "n_missing": len(missing_ligs),
        "n_poses": total_poses,
        "mean_poses_per_ligand": round(total_poses / max(n_present, 1), 2),
        "num_modes": num_modes,
        "exhaustiveness": exhaustiveness,
        "cnn_scoring": cnn_scoring,
        "cnn_model": cnn_model,
        "elapsed_s": round(el, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[DONE {pocket_id}] {n_present}/{len(all_lig_ids)} ligands ({total_poses:,} poses, "
        f"mean={manifest['mean_poses_per_ligand']:.2f}) in {el / 60:.1f}m -> {poses_dir}",
        flush=True,
    )
    return manifest_path


def _parse_protein_scores(
    args: tuple[str, str],
) -> tuple[str, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse GNINA pose scores for all ligands of one pocket directly from SDF tags."""
    pocket_id, poses_dir_str = args
    poses_dir = Path(poses_dir_str)
    sdf_files = sorted(poses_dir.glob("PHADMET-*.sdf"))

    lig_ids: list[str] = []
    pose_idxs: list[int] = []
    min_affs: list[float] = []
    cnn_scores: list[float] = []
    cnn_affs: list[float] = []
    cnn_vss: list[float] = []

    nan = math.nan
    for fp in sdf_files:
        lig_id = fp.stem
        txt = fp.read_text(errors="ignore")
        pose_idx = 0
        for raw_block in txt.split("$$$$"):
            if not raw_block.strip():
                continue
            m_aff = nan
            c_score = nan
            c_aff = nan
            c_vs = nan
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
                        if tag == "minimizedAffinity":
                            m_aff = float(lines[i + 1])
                            i += 2
                            continue
                        if tag == "CNNscore":
                            c_score = float(lines[i + 1])
                            i += 2
                            continue
                        if tag == "CNNaffinity":
                            c_aff = float(lines[i + 1])
                            i += 2
                            continue
                        if tag == "CNN_VS":
                            c_vs = float(lines[i + 1])
                            i += 2
                            continue
                i += 1
            if math.isnan(c_vs) and not (math.isnan(c_score) or math.isnan(c_aff)):
                c_vs = c_score * c_aff
            lig_ids.append(lig_id)
            pose_idxs.append(pose_idx)
            min_affs.append(m_aff)
            cnn_scores.append(c_score)
            cnn_affs.append(c_aff)
            cnn_vss.append(c_vs)
            pose_idx += 1

    return (
        pocket_id,
        lig_ids,
        np.asarray(pose_idxs, dtype=np.uint8),
        np.asarray(min_affs, dtype=np.float32),
        np.asarray(cnn_scores, dtype=np.float32),
        np.asarray(cnn_affs, dtype=np.float32),
        np.asarray(cnn_vss, dtype=np.float32),
    )


def extract_gnina_scores(
    pocket_ids: list[str] | None = None,
    out_path: Path | None = None,
    n_workers: int = 15,
) -> Path:
    """Extract 1-row-per-pose GNINA scores across all pockets -> gnina/scores.parquet."""
    targets = pocket_ids or PRIORITY_PROTEINS
    dst = out_path or (FEATURES_DIR / "gnina" / "scores.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    pdb_by_pocket = {
        pid: json.loads((RECEPTORS_DIR / pid / "box.json").read_text())["pdb_id"]
        for pid in targets
    }
    tasks = [(pid, str(GNINA_POSES_DIR / pid)) for pid in targets]
    workers = min(n_workers, len(tasks), os.cpu_count() or 1)
    tables: list[pa.Table] = []

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        for pid, lig_ids, p_idx, m_aff, c_score, c_aff, c_vs in ex.map(
            _parse_protein_scores, tasks
        ):
            n = len(lig_ids)
            pdb_id = pdb_by_pocket[pid]
            tables.append(
                pa.table(
                    {
                        "pdb_id": pa.array([pdb_id] * n, type=pa.string()),
                        "pocket_id": pa.array([pid] * n, type=pa.string()),
                        "ligand_id": pa.array(lig_ids, type=pa.string()),
                        "pose_idx": pa.array(p_idx, type=pa.uint8()),
                        "minimized_affinity": pa.array(m_aff, type=pa.float32()),
                        "cnn_score": pa.array(c_score, type=pa.float32()),
                        "cnn_affinity": pa.array(c_aff, type=pa.float32()),
                        "cnn_vs": pa.array(c_vs, type=pa.float32()),
                    }
                )
            )
            print(f"  [gnina-scores] {pdb_id} / {pid:15s}: {n:7,d} poses", flush=True)

    full = pa.concat_tables(tables)
    tmp = dst.with_name(f".{dst.name}.tmp")
    pq.write_table(
        full,
        tmp,
        compression="zstd",
        use_dictionary=["pdb_id", "pocket_id", "ligand_id"],
    )
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    print(
        f"[DONE gnina-scores] {full.num_rows:,d} rows x {full.num_columns} cols "
        f"({dst.stat().st_size / 1e6:.1f} MB) in {el:.1f}s -> {dst}",
        flush=True,
    )
    return dst
