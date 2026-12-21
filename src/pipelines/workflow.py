"""Redun DAG orchestrating PDB prep, ETKDGv3 conformers, and 15-protein GNINA docking.

Usage:
    redun run src/pipelines/workflow.py generate_conformers
    redun run src/pipelines/workflow.py prep_all
    redun run src/pipelines/workflow.py run_docking_all
    redun run src/pipelines/workflow.py run_docking_all --proteins CYP2D6,HSA_ALB_Site2
    redun run src/pipelines/workflow.py save_gnina_features
"""

from redun import File, task

from src.pipelines.conformers import generate_all_conformers
from src.pipelines.gnina import dock_protein, extract_gnina_scores
from src.pipelines.receptors import PRIORITY_PROTEINS, download_pdbs, prepare_all_receptors

redun_namespace = "openadmet"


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
    """End-to-end DAG: PDBs -> receptors + 20 ETKDGv3 conformers -> GNINA dock all 15 proteins."""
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


@task()
def _write_gnina_scores(
    pose_manifests: list[File],
    pockets: list[str] | None = None,
    n_workers: int = 15,
) -> File:
    _ = pose_manifests
    return File(str(extract_gnina_scores(pocket_ids=pockets, n_workers=n_workers)))


@task()
def save_gnina_features(
    proteins: str = "",
    n_workers: int = 15,
) -> File:
    """Run (or reuse cached) 15-pocket docking DAG and write gnina-scores.parquet."""
    pose_manifests = run_docking_all(proteins=proteins, n_workers=20)
    targets = [p.strip() for p in proteins.split(",") if p.strip()] if proteins else None
    return _write_gnina_scores(pose_manifests=pose_manifests, pockets=targets, n_workers=n_workers)
