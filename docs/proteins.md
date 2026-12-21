# ADMET Target Proteins

Canonical registry of the **15 protein targets / binding sites** (`45` RCSB structures total) used for receptor preparation, GNINA docking, SAND 2D ligand similarity, and DrugCLIP 3D pocket encoding.

## Identifiers & Data Layout

- **`pocket_id`**: Canonical target/pocket key used across directories and Parquet tables (e.g., `HSA_ALB_Site1` and `HSA_ALB_Site2` share UniProt `P02768` but represent distinct binding pockets).
- **`pdb_id`**: 4-character RCSB PDB identifier (`45` unique entries).
- **`comp_id`**: RCSB Chemical Component Dictionary (CCD) ID of the co-crystal reference ligand defining the binding pocket.

| Path | Contents |
|---|---|
| `data/external/pdb/{pdb_id}.{pdb,cif}` | Raw downloaded RCSB structures (`44` `.pdb` + `8ZYP.cif`) + `proteins_manifest.json` |
| `data/processed/receptors/{pocket_id}/` | Cleaned `receptor.pdb` (protein + `HEM`/`HEC`/`HEA` cofactors), `reflig.pdb`, `box.json` |
| `data/processed/gnina/poses/{pocket_id}/{ligand_id}.sdf` | Up to 40 GNINA-docked poses per `(pocket_id, ligand_id)` |
| `data/processed/features/gnina-scores.parquet` | Tidy pose scores keyed by `(pdb_id, pocket_id, ligand_id, pose_idx)` |

## Target Registry (15 `pocket_id`s, 45 `pdb_id`s)

| `pocket_id` | Assay | Gene (UniProt) | Primary `pdb_id` | Ref Ligand (`comp_id`) | Alternate `pdb_id`s | Role / Binding Site |
|---|---|---|---|---|---|---|
| `hERG_KCNH2` | `hERG_Inhibition` / `hERG_Tier` | `KCNH2` ([Q12809](https://www.uniprot.org/uniprotkb/Q12809)) | [8ZYP](https://www.rcsb.org/structure/8ZYP) (3.19 Å, Cryo-EM) | [A1L2J](https://www.rcsb.org/ligand/A1L2J) | [8ZYQ](https://www.rcsb.org/structure/8ZYQ) (`1II`), [8ZYO](https://www.rcsb.org/structure/8ZYO) (`XB7`) | Cardiac hERG Kv11.1 potassium channel pore block |
| `CYP3A4` | `HLM_CLint` | `CYP3A4` ([P08684](https://www.uniprot.org/uniprotkb/P08684)) | [3NXU](https://www.rcsb.org/structure/3NXU) (2.00 Å, X-ray) | [RIT](https://www.rcsb.org/ligand/RIT) | [4D6Z](https://www.rcsb.org/structure/4D6Z) (`PK9`), [2J0D](https://www.rcsb.org/structure/2J0D) (`ERY`), [5VC0](https://www.rcsb.org/structure/5VC0) (`RIT`) | Primary hepatic drug-metabolizing P450 (~30–50% of drugs) |
| `CYP2D6` | `HLM_CLint` | `CYP2D6` ([P10635](https://www.uniprot.org/uniprotkb/P10635)) | [4WNU](https://www.rcsb.org/structure/4WNU) (2.26 Å, X-ray) | [QDN](https://www.rcsb.org/ligand/QDN) | [3TBG](https://www.rcsb.org/structure/3TBG) (`RTZ`), [4WNV](https://www.rcsb.org/structure/4WNV) (`QI9`), [3QM4](https://www.rcsb.org/structure/3QM4) (`PN0`) | Major hepatic P450 for basic/cationic drugs |
| `CYP2C9` | `HLM_CLint` | `CYP2C9` ([P11712](https://www.uniprot.org/uniprotkb/P11712)) | [1R9O](https://www.rcsb.org/structure/1R9O) (2.00 Å, X-ray) | [FLP](https://www.rcsb.org/ligand/FLP) | [5A5I](https://www.rcsb.org/structure/5A5I) (`XI1`), [5W0C](https://www.rcsb.org/structure/5W0C) (`9W6`), [1OG5](https://www.rcsb.org/structure/1OG5) (`SWF`) | Major hepatic P450 for acidic/neutral drugs |
| `CYP2C19` | `HLM_CLint` | `CYP2C19` ([P33261](https://www.uniprot.org/uniprotkb/P33261)) | [4GQS](https://www.rcsb.org/structure/4GQS) (2.87 Å, X-ray) | [0XV](https://www.rcsb.org/ligand/0XV) | — | Hepatic P450 isoform |
| `CYP1A2` | `HLM_CLint` | `CYP1A2` ([P05177](https://www.uniprot.org/uniprotkb/P05177)) | [2HI4](https://www.rcsb.org/structure/2HI4) (1.95 Å, X-ray) | [BHF](https://www.rcsb.org/ligand/BHF) | — | Hepatic P450 for planar aromatic drugs |
| `CYP2C8` | `HLM_CLint` | `CYP2C8` ([P10632](https://www.uniprot.org/uniprotkb/P10632)) | [2NNJ](https://www.rcsb.org/structure/2NNJ) (2.28 Å, X-ray) | [225](https://www.rcsb.org/ligand/225) | [2VN0](https://www.rcsb.org/structure/2VN0) (`TDZ`), [2NNI](https://www.rcsb.org/structure/2NNI) (`MTK`) | Hepatic P450 for large/acidic drugs |
| `HSA_ALB_Site1` | `PPB_fu` | `ALB` ([P02768](https://www.uniprot.org/uniprotkb/P02768)) | [2BXD](https://www.rcsb.org/structure/2BXD) (3.05 Å, X-ray) | [RWF](https://www.rcsb.org/ligand/RWF) | [2BXC](https://www.rcsb.org/structure/2BXC) (`P1Z`), [6YG9](https://www.rcsb.org/structure/6YG9) (`OQ5`) | Human serum albumin Sudlow Site I (warfarin/acidic pocket) |
| `HSA_ALB_Site2` | `PPB_fu` | `ALB` ([P02768](https://www.uniprot.org/uniprotkb/P02768)) | [2BXG](https://www.rcsb.org/structure/2BXG) (2.70 Å, X-ray) | [IBP](https://www.rcsb.org/ligand/IBP) | [2BXF](https://www.rcsb.org/structure/2BXF) (`DZP`), [8RCO](https://www.rcsb.org/structure/8RCO) (`GOR`) | Human serum albumin Sudlow Site II (ibuprofen/diazepam pocket) |
| `AGP_ORM` | `PPB_fu` | `ORM1`/`ORM2` ([P02763](https://www.uniprot.org/uniprotkb/P02763)) | [3APW](https://www.rcsb.org/structure/3APW) (2.20 Å, X-ray) | [DP0](https://www.rcsb.org/ligand/DP0) | [3APU](https://www.rcsb.org/structure/3APU) (apo), [3APV](https://www.rcsb.org/structure/3APV) (`TP0`), [3KQ0](https://www.rcsb.org/structure/3KQ0) (`JIM`) | Human α-1-acid glycoprotein (basic/neutral plasma protein binding) |
| `Pgp_ABCB1` | `MDCK-MDR1_Papp` | `ABCB1` ([P08183](https://www.uniprot.org/uniprotkb/P08183)) | [8Y6H](https://www.rcsb.org/structure/8Y6H) (2.49 Å, Cryo-EM) | [R0Z](https://www.rcsb.org/ligand/R0Z) | [8Y6I](https://www.rcsb.org/structure/8Y6I) (`R0Z`), [7A69](https://www.rcsb.org/structure/7A69) (`R1Q`), [7A6F](https://www.rcsb.org/structure/7A6F) (`ZQU`) | P-glycoprotein / MDR1 efflux transporter (assayed with elacridar) |
| `BCRP_ABCG2` | `MDCK-MDR1_Papp` | `ABCG2` ([Q9UNQ0](https://www.uniprot.org/uniprotkb/Q9UNQ0)) | [8QCM](https://www.rcsb.org/structure/8QCM) (2.39 Å, Cryo-EM) | [V0U](https://www.rcsb.org/ligand/V0U) | [8Q7B](https://www.rcsb.org/structure/8Q7B) (`BWQ`), [8PY4](https://www.rcsb.org/structure/8PY4) (`I3O`) | Breast cancer resistance protein efflux transporter (elacridar-inhibited) |
| `OCT2_SLC22A2` | `RPTEC_Cytotoxicity` | `SLC22A2` ([O15244](https://www.uniprot.org/uniprotkb/O15244)) | [8ET9](https://www.rcsb.org/structure/8ET9) (3.61 Å, Cryo-EM) | [WRF](https://www.rcsb.org/ligand/WRF) | — | Renal proximal tubule organic cation uptake transporter |
| `OAT1_SLC22A6` | `RPTEC_Cytotoxicity` | `SLC22A6` ([Q4U2R8](https://www.uniprot.org/uniprotkb/Q4U2R8)) | [9M8Y](https://www.rcsb.org/structure/9M8Y) (3.27 Å, Cryo-EM) | [X56](https://www.rcsb.org/ligand/X56) | [9J04](https://www.rcsb.org/structure/9J04) (`L8P`), [9U55](https://www.rcsb.org/structure/9U55) (`RTO`), [9M9V](https://www.rcsb.org/structure/9M9V) (`5HG`) | Renal proximal tubule organic anion uptake transporter (antibiotic/nephrotoxin uptake) |
| `MATE1_SLC47A1` | `RPTEC_Cytotoxicity` | `SLC47A1` ([Q96FL8](https://www.uniprot.org/uniprotkb/Q96FL8)) | [9R1F](https://www.rcsb.org/structure/9R1F) (2.31 Å, Cryo-EM) | [MF8](https://www.rcsb.org/ligand/MF8) | [9R1E](https://www.rcsb.org/structure/9R1E) (`WRF`), [9R10](https://www.rcsb.org/structure/9R10) (`SD9`) | Renal proximal tubule apical cation efflux transporter |

## Notes

- **Canonical list in code:** `PRIORITY_PROTEINS` in [`src/pipelines/receptors.py`](../src/pipelines/receptors.py).
- **Cofactors:** Heme groups (`HEM`, `HEC`, `HEA`) are preserved in cleaned `receptor.pdb` files for all 6 CYP isoforms.
- **Shared co-crystal ligands across structures:** `RIT` (`3NXU`, `5VC0`), `R0Z` (`8Y6H`, `8Y6I`), and `WRF` (`8ET9`, `9R1E`); `3APU` is an apo structure with no co-crystal ligand (`44` holo structures total, `41` unique ligand InChIKeys).
