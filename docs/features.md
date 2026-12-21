# Features

Canonical Parquet feature tables under `data/processed/features/` (zstd-compressed, dictionary-encoded IDs; pocket registry in [`docs/proteins.md`](./proteins.md)). Every 3D/pose-dependent table is computed over **all conformers** (`etkdgv3`, `96,668` total) and **all docked poses** (`gnina`, `3,877,055` total) with no pre-filtering.

| Path | Columns | Description |
|---|---|---|
| `etkdgv3/energies.parquet` | `ligand_id`, `conf_idx`, `ff_type`, `ff_energy`, `rel_energy_kcal` | Per-conformer MMFF94s/UFF absolute and relative energies (up to 20 ETKDGv3 conformers/ligand) |
| `gnina/scores.parquet` | `pdb_id`, `pocket_id`, `ligand_id`, `pose_idx`, `minimized_affinity`, `cnn_score`, `cnn_affinity`, `cnn_vs` | Per-pose GNINA Vina and GPU CNN scores across all docked pockets (up to 40 poses/complex) |
| `prolif/gnina.parquet` | `pdb_id`, `pocket_id`, `ligand_id`, `pose_idx`, `residue`, `interaction`, `count` | Sparse residue-level ProLIF 3D protein–ligand interaction counts per docked pose |
| `rdkit/fingerprints.parquet` | `ligand_id`, `ecfp4`, `ecfp6`, `fcfp4`, `fcfp6`, `atompair`, `torsion`, `rdk` (`uint8[2048]`), `maccs` (`uint8[167]`) | Chiral-aware RDKit 2D count fingerprints across all 5 orthogonal axes (+ binary MACCS keys; binary FPs derived as `cnt > 0`) |
| `rdkit/2d-descriptors.parquet` | `ligand_id`, 217 RDKit 2D descriptor cols (`float32`) | Full RDKit 2D descriptor suite (`Descriptors._descList`: physchem, VSA, EState, QED, `fr_*` functional groups) |
| `sand/ligands.parquet` | `ligand_id`, `emb` (`float32[512]`) | L2-normalized SAND 2D shape-aware embeddings for all 9,298 challenge ligands |
| `sand/ref-ligands.parquet` | `pdb_id`, `pocket_id`, `emb` (`float32[512]`) | L2-normalized SAND 2D embeddings for the 44 co-crystal reference ligands |
| `chemeleon/ligands.parquet` | `ligand_id`, `emb` (`float16[2048]`) | Frozen CheMeleon pretrained 2D D-MPNN embeddings for all 9,298 challenge ligands |
| `moljepa/ligands.parquet` | `ligand_id`, `modality`, `emb` (`float16[512]`) | Mol-JEPA multimodal embeddings (`cls` + 12 predicted modalities: Boltz, UMA, xTB, TDC, ChEMBL, etc.) |
| `drugclip/pockets.parquet` | `pdb_id`, `pocket_id`, `emb` (`float32[128]`) | L2-normalized DrugCLIP 3D pocket embeddings (6 Å crop around co-crystal ligand) for 44 holo PDBs |
| `drugclip/etkdgv3.parquet` | `ligand_id`, `conf_idx`, `emb` (`float32[128]`) | L2-normalized DrugCLIP 3D ligand embeddings per ETKDGv3 conformer |
| `drugclip/gnina.parquet` | `pdb_id`, `pocket_id`, `ligand_id`, `pose_idx`, `emb` (`float32[128]`) | L2-normalized DrugCLIP 3D ligand embeddings for GNINA-docked poses |
| `unimol2/etkdgv3.parquet` | `ligand_id`, `conf_idx`, `cls` (`float16[1536]`), `atom_mean` (`float16[1536]`) | Uni-Mol2 1.1B 3D molecular embeddings (`[CLS]` and masked atom mean) per ETKDGv3 conformer |
| `unimol2/gnina.parquet` | `pdb_id`, `pocket_id`, `ligand_id`, `pose_idx`, `cls` (`float16[1536]`), `atom_mean` (`float16[1536]`) | Uni-Mol2 1.1B 3D molecular embeddings (`[CLS]` and masked atom mean) for GNINA-docked poses |
