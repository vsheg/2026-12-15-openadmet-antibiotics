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
    extract_drugclip_gnina_all,
    extract_drugclip_pockets,
)
from src.pipelines.gnina import dock_protein, extract_gnina_scores
from src.pipelines.moljepa import extract_moljepa_ligands
from src.pipelines.prolif_fp import extract_prolif_gnina_all
from src.pipelines.receptors import PRIORITY_PROTEINS, download_pdbs, prepare_all_receptors
from src.pipelines.sand import extract_sand_ligands, extract_sand_ref_ligands
from src.pipelines.unimol2 import extract_unimol2_etkdgv3, extract_unimol2_gnina_all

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
    n_workers: int = 20,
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
    n_workers: int = 20,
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
    n_workers: int = 20,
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
    targets = (
        [p.strip() for p in proteins.split(",") if p.strip()] if proteins else PRIORITY_PROTEINS
    )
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
    pose_manifests = run_docking_all(proteins=proteins)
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
def save_moljepa_ligands() -> File:
    """Encode all 9,298 ligands with Mol-JEPA (cls + 12 modalities) -> features/moljepa/ligands.parquet."""
    return File(str(extract_moljepa_ligands()))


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
def save_drugclip_gnina(pose_manifests: list[File], force: bool = False) -> File:
    """Encode all 3.88M GNINA poses with DrugCLIP (resumable per pocket) -> drugclip/gnina.parquet."""
    _ = pose_manifests
    return File(str(extract_drugclip_gnina_all(force=force)))


@task(executor="cpu")
def save_prolif_gnina(
    pose_manifests: list[File],
    n_workers: int = 16,
    force: bool = False,
) -> File:
    """Compute sparse full-receptor ProLIF counts on CPU (resumable per pocket) -> prolif/gnina.parquet."""
    _ = pose_manifests
    return File(str(extract_prolif_gnina_all(n_workers=n_workers, force=force)))


@task(executor="gpu")
def save_unimol2_etkdgv3(
    conformers_manifest: File,
    after_drugclip: File | None = None,
) -> File:
    """Encode all 96,668 ETKDGv3 conformers with Uni-Mol2 1.1B -> unimol2/etkdgv3.parquet."""
    _ = (conformers_manifest, after_drugclip)
    return File(str(extract_unimol2_etkdgv3()))


@task(executor="gpu")
def save_unimol2_gnina(
    pose_manifests: list[File],
    after_etkdgv3: File | None = None,
    parse_workers: int = 8,
    force: bool = False,
) -> File:
    """Encode all 3.88M GNINA poses with Uni-Mol2 1.1B bf16 (resumable per pocket) -> unimol2/gnina.parquet."""
    _ = (pose_manifests, after_etkdgv3)
    return File(str(extract_unimol2_gnina_all(parse_workers=parse_workers, force=force)))


# ── Wave & Full-Store Entrypoints ────────────────────────────────────────────


@task()
def build_wave1_features() -> dict[str, File]:
    """Wave 1 (~15 s): energies, gnina scores, SAND, CheMeleon, DrugCLIP pockets."""
    pdb_mf = fetch_pdbs()
    conf_mf = generate_conformers()
    pose_mfs = run_docking_all()
    return {
        "etkdgv3/energies": _write_etkdgv3_energies(conf_mf),
        "gnina/scores": _write_gnina_scores(pose_manifests=pose_mfs, pockets=None, n_workers=15),
        "sand/ligands": save_sand_ligands(),
        "sand/ref-ligands": save_sand_ref_ligands(pdb_mf),
        "chemeleon/ligands": save_chemeleon_ligands(),
        "moljepa/ligands": save_moljepa_ligands(),
        "drugclip/pockets": save_drugclip_pockets(pdb_mf),
    }


@task()
def build_all_features(prolif_workers: int = 16, parse_workers: int = 8) -> dict[str, File]:
    """Build all 11 canonical feature tables from docs/features.md with concurrent CPU ProLIF + GPU encoders."""
    w1 = build_wave1_features()
    conf_mf = generate_conformers()
    pose_mfs = run_docking_all()

    # CPU-heavy ProLIF runs concurrently on executor="cpu" (16 cores) alongside GPU tasks
    prolif_gnina = save_prolif_gnina(pose_manifests=pose_mfs, n_workers=prolif_workers)

    # GPU chain ordered cleanly so DrugCLIP finishes and frees VRAM before Uni-Mol2 1.1B loads
    dc_etkdg = save_drugclip_etkdgv3(conf_mf)
    dc_gnina = save_drugclip_gnina(pose_manifests=pose_mfs)
    u2_etkdg = save_unimol2_etkdgv3(conf_mf, after_drugclip=dc_gnina)
    u2_gnina = save_unimol2_gnina(
        pose_manifests=pose_mfs, after_etkdgv3=u2_etkdg, parse_workers=parse_workers
    )
    return {
        "wave1": w1,
        "prolif/gnina": prolif_gnina,
        "drugclip/etkdgv3": dc_etkdg,
        "drugclip/gnina": dc_gnina,
        "unimol2/etkdgv3": u2_etkdg,
        "unimol2/gnina": u2_gnina,
    }
