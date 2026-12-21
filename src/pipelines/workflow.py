"""Redun DAG orchestrating PDB prep, ETKDGv3 conformers, 15-pocket GNINA docking, and all 11 feature tables.

Usage:
    redun run src/pipelines/workflow.py prep_all
    redun run src/pipelines/workflow.py run_docking_all
    redun run src/pipelines/workflow.py save_gnina_features
    redun run src/pipelines/workflow.py build_wave1_features
    redun run src/pipelines/workflow.py build_wave2_features
    redun run src/pipelines/workflow.py build_wave3_features
    redun run src/pipelines/workflow.py build_all_features
"""

from pathlib import Path

from redun import File, task

from src.pipelines.chemeleon import extract_chemeleon_ligands
from src.pipelines.conformers import extract_etkdgv3_energies, generate_all_conformers
from src.pipelines.drugclip import (
    extract_drugclip_etkdgv3,
    extract_drugclip_gnina_pocket,
    extract_drugclip_pockets,
    merge_drugclip_gnina,
    release_drugclip_model,
)
from src.pipelines.gnina import dock_protein, extract_gnina_scores
from src.pipelines.prolif_fp import extract_prolif_gnina_pocket, merge_prolif_gnina
from src.pipelines.receptors import PRIORITY_PROTEINS, download_pdbs, prepare_all_receptors
from src.pipelines.sand import extract_sand_ligands, extract_sand_ref_ligands
from src.pipelines.unimol2 import (
    extract_unimol2_etkdgv3,
    extract_unimol2_gnina_pocket,
    merge_unimol2_gnina,
)

redun_namespace = "openadmet"


# ── Core Data Prep & Docking ─────────────────────────────────────────────────


@task()
def fetch_pdbs() -> File:
    """Ensure all RCSB PDB/mmCIF structures are present under data/external/pdb/."""
    return File(str(download_pdbs()))


@task()
def prep_receptors(pdb_manifest: File, force: bool = False) -> File:
    """Clean all 15 receptors and compute docking boxes under data/processed/receptors/."""
    return File(str(prepare_all_receptors(force=force)))


@task()
def generate_conformers(
    max_confs: int = 20,
    n_init: int = 50,
    rmsd_thresh: float = 0.5,
    energy_window: float = 10.0,
    n_workers: int = 16,
    force: bool = False,
) -> File:
    """Build 20 high-quality ETKDGv3+MMFF94s conformers per ligand in data/processed/etkdgv3/."""
    manifest = generate_all_conformers(
        max_confs=max_confs,
        n_init=n_init,
        rmsd_thresh=rmsd_thresh,
        energy_window=energy_window,
        n_workers=n_workers,
        force=force,
    )
    return File(str(manifest))


@task(executor="gpu")
def dock_one_protein(
    pocket_id: str,
    receptors_manifest: File,
    conformers_manifest: File,
    num_modes: int = 40,
    exhaustiveness: int = 2,
    workers: int = 20,
    force: bool = False,
) -> File:
    """Dock all 9,298 ligands against one pocket (GPU-serialized) -> poses/{pocket_id}/{LIGID}.sdf."""
    _ = (receptors_manifest, conformers_manifest)
    manifest = dock_protein(
        pocket_id=pocket_id,
        num_modes=num_modes,
        exhaustiveness=exhaustiveness,
        workers=workers,
        force=force,
    )
    return File(str(manifest))


@task()
def prep_all(
    max_confs: int = 20,
    n_init: int = 50,
    n_workers: int = 16,
    force: bool = False,
) -> dict[str, File]:
    """Run PDB download, receptor prep, and 20-conformer ETKDGv3 generation."""
    pdb_mf = fetch_pdbs()
    rec_mf = prep_receptors(pdb_mf, force=force)
    conf_mf = generate_conformers(
        max_confs=max_confs,
        n_init=n_init,
        n_workers=n_workers,
        force=force,
    )
    return {"receptors": rec_mf, "conformers": conf_mf}


@task()
def run_docking_all(
    proteins: str = "",
    num_modes: int = 40,
    exhaustiveness: int = 2,
    workers: int = 20,
    max_confs: int = 20,
    n_init: int = 50,
    n_workers: int = 16,
    force: bool = False,
) -> list[File]:
    """End-to-end DAG: PDBs -> receptors + 20 ETKDGv3 conformers -> GNINA dock all 15 pockets."""
    pdb_mf = fetch_pdbs()
    rec_mf = prep_receptors(pdb_mf, force=False)
    conf_mf = generate_conformers(
        max_confs=max_confs,
        n_init=n_init,
        n_workers=n_workers,
        force=False,
    )
    targets = [p.strip() for p in proteins.split(",") if p.strip()] if proteins else PRIORITY_PROTEINS
    return [
        dock_one_protein(
            pocket_id=pid,
            receptors_manifest=rec_mf,
            conformers_manifest=conf_mf,
            num_modes=num_modes,
            exhaustiveness=exhaustiveness,
            workers=workers,
            force=force,
        )
        for pid in targets
    ]


# ── Feature Store Tasks (docs/features.md) ───────────────────────────────────


@task()
def _write_etkdgv3_energies(conformers_manifest: File) -> File:
    _ = conformers_manifest
    return File(str(extract_etkdgv3_energies()))


@task()
def _write_gnina_scores(
    pose_manifests: list[File],
    pockets: list[str] | None = None,
    n_workers: int = 15,
) -> File:
    _ = pose_manifests
    return File(str(extract_gnina_scores(pocket_ids=pockets, n_workers=n_workers)))


@task()
def save_gnina_features(proteins: str = "", n_workers: int = 15) -> File:
    """Run (or reuse cached) 15-pocket docking DAG and write gnina/scores.parquet."""
    pose_manifests = run_docking_all(proteins=proteins, n_workers=20)
    targets = [p.strip() for p in proteins.split(",") if p.strip()] if proteins else None
    return _write_gnina_scores(pose_manifests=pose_manifests, pockets=targets, n_workers=n_workers)


@task(executor="gpu")
def save_sand_ligands() -> File:
    """Encode all 9,298 ligands with SAND -> features/sand/ligands.parquet."""
    return File(str(extract_sand_ligands()))


@task(executor="gpu")
def save_sand_ref_ligands(pdb_manifest: File) -> File:
    """Encode all 44 holo reference ligands with SAND -> features/sand/ref-ligands.parquet."""
    return File(str(extract_sand_ref_ligands(Path(pdb_manifest.path))))


@task(executor="gpu")
def save_chemeleon_ligands() -> File:
    """Encode all 9,298 ligands with frozen CheMeleon -> features/chemeleon/ligands.parquet."""
    return File(str(extract_chemeleon_ligands()))


@task(executor="gpu")
def save_drugclip_pockets(pdb_manifest: File) -> File:
    """Encode all 44 holo PDB pockets with DrugCLIP -> features/drugclip/pockets.parquet."""
    return File(str(extract_drugclip_pockets(Path(pdb_manifest.path))))


@task(executor="gpu")
def save_drugclip_etkdgv3(conformers_manifest: File) -> File:
    """Encode all 96,668 ETKDGv3 conformers with DrugCLIP -> features/drugclip/etkdgv3.parquet."""
    _ = conformers_manifest
    return File(str(extract_drugclip_etkdgv3()))


@task(executor="gpu")
def save_drugclip_gnina_pocket(pocket_id: str, pose_manifest: File, force: bool = False) -> File:
    """Encode all GNINA poses of one pocket with DrugCLIP."""
    _ = pose_manifest
    return File(str(extract_drugclip_gnina_pocket(pocket_id=pocket_id, force=force)))


@task()
def _merge_drugclip_gnina(pocket_files: list[File]) -> File:
    return File(str(merge_drugclip_gnina([Path(f.path) for f in pocket_files])))


@task(executor="cpu")
def save_prolif_gnina_pocket(
    pocket_id: str, pose_manifest: File, n_workers: int = 16, force: bool = False
) -> File:
    """Compute sparse ProLIF interaction counts for all poses of one pocket on CPU."""
    _ = pose_manifest
    return File(
        str(extract_prolif_gnina_pocket(pocket_id=pocket_id, n_workers=n_workers, force=force))
    )


@task()
def _merge_prolif_gnina(pocket_files: list[File]) -> File:
    return File(str(merge_prolif_gnina([Path(f.path) for f in pocket_files])))


@task(executor="gpu")
def save_unimol2_etkdgv3(conformers_manifest: File) -> File:
    """Encode all 96,668 ETKDGv3 conformers with Uni-Mol2 1.1B -> features/unimol2/etkdgv3.parquet."""
    _ = conformers_manifest
    release_drugclip_model()
    return File(str(extract_unimol2_etkdgv3()))


@task(executor="gpu")
def save_unimol2_gnina_pocket(
    pocket_id: str, pose_manifest: File, parse_workers: int = 8, force: bool = False
) -> File:
    """Encode all GNINA poses of one pocket with Uni-Mol2 1.1B bf16."""
    _ = pose_manifest
    release_drugclip_model()
    return File(
        str(
            extract_unimol2_gnina_pocket(
                pocket_id=pocket_id, parse_workers=parse_workers, force=force
            )
        )
    )


@task()
def _merge_unimol2_gnina(pocket_files: list[File]) -> File:
    return File(str(merge_unimol2_gnina([Path(f.path) for f in pocket_files])))


# ── Wave & Full-Store Entrypoints ────────────────────────────────────────────


@task()
def build_wave1_features() -> dict[str, File]:
    """Wave 1 (~1 min): energies, gnina scores, SAND, CheMeleon, DrugCLIP pockets."""
    pdb_mf = fetch_pdbs()
    conf_mf = generate_conformers(max_confs=20, n_init=50, n_workers=20, force=False)
    pose_mfs = run_docking_all(n_workers=20)
    return {
        "etkdgv3/energies": _write_etkdgv3_energies(conf_mf),
        "gnina/scores": _write_gnina_scores(pose_manifests=pose_mfs, pockets=None, n_workers=15),
        "sand/ligands": save_sand_ligands(),
        "sand/ref-ligands": save_sand_ref_ligands(pdb_mf),
        "chemeleon/ligands": save_chemeleon_ligands(),
        "drugclip/pockets": save_drugclip_pockets(pdb_mf),
    }


@task()
def _fanout_wave2(
    conf_mf: File, pose_mfs: list[File], prolif_workers: int = 16
) -> dict[str, File]:
    # Runs concurrently on executor="cpu" (16 cores) while GPU handles DrugCLIP + Uni-Mol2
    prolif_parts = [
        save_prolif_gnina_pocket(pid, pmf, n_workers=prolif_workers)
        for pid, pmf in zip(PRIORITY_PROTEINS, pose_mfs, strict=True)
    ]
    dc_etkdg = save_drugclip_etkdgv3(conf_mf)
    dc_parts = [
        save_drugclip_gnina_pocket(pid, pmf)
        for pid, pmf in zip(PRIORITY_PROTEINS, pose_mfs, strict=True)
    ]
    u2_etkdg = save_unimol2_etkdgv3(conf_mf)
    return {
        "prolif/gnina": _merge_prolif_gnina(prolif_parts),
        "drugclip/etkdgv3": dc_etkdg,
        "drugclip/gnina": _merge_drugclip_gnina(dc_parts),
        "unimol2/etkdgv3": u2_etkdg,
    }


@task()
def build_wave2_features(prolif_workers: int = 16) -> dict[str, File]:
    """Wave 2: concurrent CPU ProLIF (15 pockets) + GPU DrugCLIP (etkdgv3 + 15 pockets) + GPU Uni-Mol2 etkdgv3."""
    conf_mf = generate_conformers(max_confs=20, n_init=50, n_workers=20, force=False)
    pose_mfs = run_docking_all(n_workers=20)
    return _fanout_wave2(conf_mf=conf_mf, pose_mfs=pose_mfs, prolif_workers=prolif_workers)


@task()
def _fanout_wave3(pose_mfs: list[File], parse_workers: int = 8) -> File:
    u2_parts = [
        save_unimol2_gnina_pocket(pid, pmf, parse_workers=parse_workers)
        for pid, pmf in zip(PRIORITY_PROTEINS, pose_mfs, strict=True)
    ]
    return _merge_unimol2_gnina(u2_parts)


@task()
def build_wave3_features(parse_workers: int = 8) -> File:
    """Wave 3: Uni-Mol2 1.1B bf16 over all 3.88M GNINA poses (15 per-pocket GPU tasks -> merged Parquet)."""
    pose_mfs = run_docking_all(n_workers=20)
    return _fanout_wave3(pose_mfs=pose_mfs, parse_workers=parse_workers)


@task()
def build_all_features(prolif_workers: int = 16, parse_workers: int = 8) -> dict[str, File]:
    """Build all 11 canonical feature Parquet tables from docs/features.md via redun."""
    w1 = build_wave1_features()
    w2 = build_wave2_features(prolif_workers=prolif_workers)
    w3 = build_wave3_features(parse_workers=parse_workers)
    return {"wave1": w1, "wave2": w2, "unimol2/gnina": w3}
