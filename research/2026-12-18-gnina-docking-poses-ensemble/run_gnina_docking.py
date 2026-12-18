"""Parallel GPU+CPU GNINA docking runner saving 40 poses/complex (.sdf.gz) with shard-level resume."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.config import MODELS_DIR, PROCESSED_DATA_DIR

GNINA_BIN = MODELS_DIR / "external" / "gnina" / "gnina"
DOCK_ROOT = PROCESSED_DATA_DIR / "gnina"
RECEPTOR_MANIFEST = DOCK_ROOT / "receptors" / "receptors_manifest.json"
LIGAND_SDF_PATH = DOCK_ROOT / "ligands_all.sdf"
SHARDS_DIR = DOCK_ROOT / "ligand_shards"
POSES_DIR = DOCK_ROOT / "poses"

# Ordered by biological relevance across all 5 challenge assays (1 per assay first, then key isoforms/sites)
PRIORITY_PROTEINS = [
    "hERG_KCNH2",     # Track 2 + aux: cardiac hERG pore (8ZYP)
    "CYP3A4",         # HLM_CLint: primary hepatic P450 (3NXU)
    "HSA_ALB_Site1",  # PPB_fu: serum albumin Sudlow Site I (2BXD)
    "Pgp_ABCB1",      # MDCK-MDR1_Papp: P-gp efflux transporter (8Y6H)
    "OAT1_SLC22A6",   # RPTEC_Cytotoxicity: renal anion uptake (9M8Y)
    "CYP2D6",         # HLM_CLint: basic/cationic P450 (4WNU)
    "HSA_ALB_Site2",  # PPB_fu: serum albumin Sudlow Site II (2BXG)
    "AGP_ORM",        # PPB_fu: basic/neutral plasma binding (3APW)
    "BCRP_ABCG2",     # MDCK-MDR1_Papp: BCRP efflux (8QCM)
    "OCT2_SLC22A2",   # RPTEC_Cytotoxicity: renal cation uptake (8ET9)
    "CYP2C9",         # HLM_CLint: acidic/neutral P450 (1R9O)
    "MATE1_SLC47A1",  # RPTEC_Cytotoxicity: renal apical efflux (9R1F)
    "CYP1A2",         # HLM_CLint: planar aromatic P450 (2HI4)
    "CYP2C8",         # HLM_CLint: large/acidic P450 (2NNJ)
    "CYP2C19",        # HLM_CLint: hepatic P450 (4GQS)
]


def split_ligand_sdf(n_shards: int, max_ligands: int | None = None) -> list[Path]:
    """Split ligands_all.sdf cleanly into n_shards deterministic files."""
    tag = f"shards_{n_shards}" if max_ligands is None else f"bench_{max_ligands}_{n_shards}"
    out_dir = SHARDS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"shard_{i:03d}.sdf" for i in range(n_shards)]
    if all(p.exists() and p.stat().st_size > 0 for p in paths):
        return paths

    raw = LIGAND_SDF_PATH.read_text()
    blocks = [b + "$$$$\n" for b in raw.split("$$$$\n") if b.strip()]
    if max_ligands is not None:
        blocks = blocks[:max_ligands]
    # Sort by SDF length (proxy for heavy atoms / flexibility) before round-robin to eliminate shard stragglers
    blocks.sort(key=len, reverse=True)
    chunks = [blocks[i::n_shards] for i in range(n_shards)]
    for p, ch in zip(paths, chunks, strict=True):
        p.write_text("".join(ch))
    return paths


def dock_one_shard(
    rec: dict,
    shard_path: Path,
    out_sdf_gz: Path,
    num_modes: int,
    exhaustiveness: int,
    cnn_scoring: str,
    cnn_model: str,
    cpus_per_worker: int,
    seed: int = 42,
) -> tuple[str, float, int]:
    """Run GNINA on a single ligand shard and verify valid gzipped SDF output."""
    done_flag = out_sdf_gz.with_suffix(out_sdf_gz.suffix + ".done")
    if done_flag.exists() and out_sdf_gz.exists() and out_sdf_gz.stat().st_size > 100:
        return (shard_path.name, 0.0, 1)

    out_sdf_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_sdf_gz.with_name(out_sdf_gz.name + ".tmp.sdf.gz")
    cx, cy, cz = rec["center"]
    sx, sy, sz = rec["box_size"]

    cmd = [
        str(GNINA_BIN),
        "-r",
        rec["receptor_pdb"],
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
        str(tmp_out),
        "--quiet",
    ]
    if cnn_model and cnn_model != "default":
        cmd.extend(["--cnn", cnn_model])
    env = os.environ.copy()
    cudnn_lib = str(Path(".venv/lib/python3.12/site-packages/nvidia/cudnn/lib").resolve())
    env["LD_LIBRARY_PATH"] = f"{cudnn_lib}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else cudnn_lib
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    dt = time.monotonic() - t0
    if res.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size < 50:
        raise RuntimeError(
            f"GNINA failed on {rec['key']}/{shard_path.name} (rc={res.returncode}): "
            f"{res.stderr[-500:]}"
        )
    # Verify readable gzip stream before atomic rename
    with gzip.open(tmp_out, "rt", errors="ignore") as gz:
        head = gz.read(256)
        if not head:
            raise RuntimeError(f"Empty gzip output on {rec['key']}/{shard_path.name}")
    os.replace(tmp_out, out_sdf_gz)
    done_flag.write_text(f"{dt:.2f}s\n")
    return (shard_path.name, dt, 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--proteins",
        type=str,
        default=",".join(PRIORITY_PROTEINS[:5]),
        help="Comma-separated protein keys from receptors_manifest.json.",
    )
    parser.add_argument("--num-modes", type=int, default=40)
    parser.add_argument("--exhaustiveness", type=int, default=4)
    parser.add_argument("--cnn-scoring", type=str, default="rescore")
    parser.add_argument("--cnn-model", type=str, default="fast")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cpus-per-worker", type=int, default=4)
    parser.add_argument("--n-shards", type=int, default=64)
    parser.add_argument("--max-ligands", type=int, default=None, help="Limit ligands for benchmarking.")
    args = parser.parse_args()

    manifest = {r["key"]: r for r in json.loads(RECEPTOR_MANIFEST.read_text())}
    targets = [k.strip() for k in args.proteins.split(",") if k.strip()]
    for k in targets:
        if k not in manifest:
            raise ValueError(f"Unknown protein key: {k}. Available: {list(manifest)}")

    shard_paths = split_ligand_sdf(args.n_shards, max_ligands=args.max_ligands)
    n_ligs = args.max_ligands or 9298
    print(
        f"GNINA docking: {len(targets)} proteins x {n_ligs} ligands x {args.num_modes} poses | "
        f"exh={args.exhaustiveness}, cnn_scoring={args.cnn_scoring}, cnn={args.cnn_model}, "
        f"workers={args.workers} x {args.cpus_per_worker} CPU, shards={args.n_shards}",
        flush=True,
    )

    grand_t0 = time.monotonic()
    for p_idx, key in enumerate(targets, 1):
        rec = manifest[key]
        out_dir = POSES_DIR / (f"bench_{key}" if args.max_ligands else key)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        done_cnt = 0
        skipped_cnt = 0

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    dock_one_shard,
                    rec,
                    sp,
                    out_dir / f"{sp.stem}.sdf.gz",
                    args.num_modes,
                    args.exhaustiveness,
                    args.cnn_scoring,
                    args.cnn_model,
                    args.cpus_per_worker,
                ): sp.name
                for sp in shard_paths
            }
            for fut in as_completed(futs):
                _sname, _dt, skipped = fut.result()
                done_cnt += 1
                skipped_cnt += skipped
                if done_cnt % max(1, len(shard_paths) // 8) == 0 or done_cnt == len(shard_paths):
                    el = time.monotonic() - t0
                    rem_shards = len(shard_paths) - done_cnt
                    new_done = max(1, done_cnt - skipped_cnt)
                    eta_m = (el / new_done) * rem_shards / 60.0 if rem_shards else 0.0
                    print(
                        f"  [{p_idx}/{len(targets)} {key:15s}] {done_cnt:3d}/{len(shard_paths)} shards "
                        f"({el / 60:.1f}m elapsed, ETA {eta_m:.1f}m)",
                        flush=True,
                    )

        el = time.monotonic() - t0
        rate = n_ligs / max(el, 1e-6)
        print(
            f"[DONE {p_idx}/{len(targets)} {key}] {n_ligs} complexes in {el:.1f}s "
            f"({rate:.2f} complex/s, {el / n_ligs:.3f} s/complex)",
            flush=True,
        )

    tot_el = time.monotonic() - grand_t0
    print(f"All {len(targets)} proteins finished in {tot_el / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
