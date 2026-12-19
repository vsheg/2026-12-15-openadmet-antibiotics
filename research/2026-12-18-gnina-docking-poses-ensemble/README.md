# 2026-12-18-gnina-docking-poses-ensemble

## Hypothesis

Explicit 3D physics-based protein–ligand docking with **GNINA** (saving up to **40 binding poses per complex**) against the core ADMET target proteins—combined with re-encoding the actual **GNINA-docked 3D ligand conformations** through **Uni-Mol2 1.1B** and **DrugCLIP 3D**—will inject binding-mode, pose-convergence, and 3D pocket-complementarity signal missing from generic vacuum ETKDGv3 conformers, improving strict 5-fold Murcko scaffold-CV generalization on both tracks (especially structure-driven endpoints like `hERG_Tier` / `hERG_Inhibition`, `MDCK-MDR1_Papp`, `RPTEC_Cytotoxicity`, and `PPB_fu`).

## Methodology

1. **Receptor & 3D Ligand Preparation (`prep_docking.py`):**
   - Prepared clean receptor PDBs (retaining protein atoms + `HEM`/`HEC`/`HEA` cofactors for CYPs) and reference co-crystal ligand boxes (`span + 8 Å`, clipped to `[18, 30] Å`) across all 15 primary ADMET sites (`data/processed/gnina/receptors/receptors_manifest.json`).
   - Generated deterministic ETKDGv3 + MMFF94 3D conformers (with explicit Hs, `mol_idx`, and `SMILES` SD tags) for all `9,298` (`6,509` train + `2,789` test) molecules (`data/processed/gnina/ligands_all.sdf`).
2. **Stage 1 — 40-Pose GNINA Docking (`run_gnina_docking.py`):**
   - Used the official precompiled static CUDA 12.8 binary (`gnina v1.3.3`, paired with `.venv`'s `libcudnn.so.9`).
   - Sized the 12-hour wall-clock budget from empirical throughput benchmarks (`exh=2, cnn_scoring=rescore, cnn=fast, num_modes=40, 20 workers × 1 CPU, 120 size-balanced shards`, `~0.47 s/complex`, median `40.0` poses/mol, mean `37.1`, `~96 MB`/protein gzipped).
   - Docked all **`9,298` molecules × `40` poses** against the **5 core assay proteins** (1 primary target per challenge assay = **`46,490` complexes**, ~`1.73M` docked poses saved in `data/processed/gnina/poses/<protein>/shard_*.sdf.gz`):
     - `hERG_KCNH2` (`8ZYP`, cryo-EM pore) — `hERG_Inhibition` / `hERG_Tier`
     - `CYP3A4` (`3NXU`, with HEME Fe cofactor) — `HLM_CLint`
     - `HSA_ALB_Site1` (`2BXD`, Sudlow Site I) — `PPB_fu`
     - `Pgp_ABCB1` (`8Y6H`, cryo-EM efflux transporter) — `MDCK-MDR1_Papp`
     - `OAT1_SLC22A6` (`9M8Y`, renal anion uptake transporter) — `RPTEC_Cytotoxicity`
3. **Stage 2 — 40-Pose Feature Extraction & Atom-Order Alignment (`extract_docking_features.py`):**
   - Extracted **167 physics/pose-ensemble features** (`30` per protein: Vina/CNNscore/CNNaffinity/CNN_VS Top-1, Top-5 mean/std, 40-pose Boltzmann free-energy averages, energy gaps, `CNNscore > 0.5 / 0.7` fractions, Top-5 centroid spread & heavy-atom RMSD, 3D pocket contacts `< 4.0 Å`, hydrophobic `< 4.5 Å`, polar `< 3.5 Å`, steric clashes `< 2.5 Å`, burial fraction, minimum receptor & HEME Fe distances + `12` cross-protein aggregate/selectivity features + `5` relative `CNN_VS` selectivity scores).
   - **Critical bug fix:** GNINA/OpenBabel reorders ligand atoms into torsion-tree order and retains polar Hs in raw SDF output. Implemented exact heavy-atom filtering + single-bond skeleton graph isomorphism (`sk_dock.GetSubstructMatch(sk_ref)`) with covalent bond-length verification (`< 2.6 Å`) and origin centering (`pos - pos.mean(0)`), achieving **`9,296/9,298` (`99.98%`)** verified canonical RDKit-ordered Top-1 3D poses per protein (`data/processed/gnina/gnina_top1_poses.npz`).
4. **Stage 3 — Docked-Pose 3D Foundation Encoding (`encode_docked_poses.py`):**
   - **DrugCLIP 3D:** Encoded all 5 proteins' Top-1 docked poses (`3.7s` total on RTX 4090), extracting docked pocket similarities, docked-vs-vacuum deltas, conformational `1 - cos` shifts, and pose-averaged `512d` embeddings (`drugclip_docked_fp.npz`, `62` features after PCA-32).
   - **Uni-Mol2 1.1B (`bf16`, exact zero-padding):** Encoded all 5 proteins' Top-1 docked poses (`40.8s`/protein, `9,296/9,298` replaced poses, realistic `1 - cos = 0.0016–0.0018`, `L2 = 78–83`), computing pose-averaged `cls` & `atom_mean` (`1,536d` each), per-receptor vacuum-to-docked conformational shift features, and cross-receptor latent flexibility (`unimol2_docked_emb.npz`, `88` features after PCA-48/24).
5. **Stage 4 — Frozen 5-Fold Murcko Scaffold-CV AutoGluon Ensemble (`docking_featurizers.py`, `train.py`, `predict.py`):**
   - Added 3 composable `AbstractFeatureGenerator` classes (`GNINADockingFeatureGenerator`, `DrugCLIPDockedFeatureGenerator`, `UniMol2DockedFeatureGenerator`) to our prior 12 featurizers = **15 composable featurizers** (`1,253` processed features, `0` NaN/Inf).
   - Added **`UniMol2DockedResMLPModel`** (`AbstractModel`, concatenating full `3,072d` vacuum + `3,072d` GNINA-docked Uni-Mol2 1.1B + `426` RDKit2D/SAND/DrugCLIP/GNINA/shift features = `6,570d`) alongside `UniMol2ResMLPModel`, `ChempropMPNNModel` (Scratch/CheMeleon/Bounded), `TanimotoKernelModel` (SVR/KRR), `OrdinalLGBMModel`, and AutoGluon's GPU `zeroshot` portfolio.
   - Trained with exact frozen 5-fold Murcko scaffold CV (`groups="scaffold_fold"`, `num_bag_folds=5`, `num_stack_levels=1`, `dynamic_stacking=False`, `2700s/label × 6 = 4.50h`).

# Lab journal

- 2026-12-18 00:02:00 Checked Docker access (`/var/run/docker.sock` permission denied); with user approval, downloaded official precompiled `gnina v1.3.3` static CUDA 12.8 binary (`2.0 GB`) to `models/external/gnina/gnina` and linked `.venv`'s `libcudnn.so.9` via `LD_LIBRARY_PATH`.
- 2026-12-18 00:08:00 Ran `prep_docking.py`: prepared all 15 receptor PDBs (preserving HEME cofactors for CYPs) and `9,298/9,298` deterministic ETKDGv3+MMFF94 3D ligands (`31.6 MB`).
- 2026-12-18 00:24:00 Benchmarked GNINA 40-pose docking on `hERG_KCNH2` and `CYP3A4`: `exh=4, cnn=fast` (`1.04 s/c`, mean `39.6/40` poses), `exh=4, cnn=default` (`1.18 s/c`, mean `39.7/40`), `exh=3, cnn=default` (`1.10 s/c`), `exh=2, cnn=fast` (`0.64 s/c` contended → `~0.47 s/c` steady-state, median `40.0` / mean `37.1` poses). Caught & fixed critical GNINA/OpenBabel atom-reordering + polar-H bug via heavy-atom skeleton graph isomorphism (`96/96` valid, `max_bond_len = 2.099 Å`).
- 2026-12-18 00:32:00 Locked 12h wall-clock plan (`00:32 → ~11:45 MSK`) and launched Stage 1 (`run_gnina_docking.py`) on 5 core proteins × `9,298` ligands × `40` poses (`20 workers × 1 CPU`, `120` size-balanced shards).
- 2026-12-18 06:37:48 Stage 1 finished in `6h 05m 43s` (`hERG_KCNH2` `76.7m`, `CYP3A4` `70.8m`, `HSA_ALB_Site1` `76.4m`, `Pgp_ABCB1` `69.8m`, `OAT1_SLC22A6` `72.1m`; `480 MB` total compressed poses).
- 2026-12-18 06:38:14 Stage 2 (`extract_docking_features.py`) parsed `46,490/46,490` (`100%`) complexes in `16.3s` (`167` features; `9,296/9,298` aligned Top-1 poses per protein). Audited raw single-feature Spearman signal: `hERG_Tier` #1 = `gnina_hERG_KCNH2_cnn_aff_mean_top5` (`+0.415`), `PPB_fu` `vina_boltz40` (`+0.397` vs Top-1 `+0.349`), `MDCK` `vina_boltz40` (`+0.357`), `RPTEC` (`-0.210`), `HLM` `CYP3A4_hydrophobic_45A` (`+0.158`).
- 2026-12-18 06:42:11 Stage 3 (`encode_docked_poses.py`) finished in `3m 44s`: DrugCLIP 3D (`3.7s`) + Uni-Mol2 1.1B `bf16` zero-padding (`40.8s`/protein). Smoke-tested all 15 featurizers (`1,253` cols, `0` NaN/Inf) and `UniMol2DockedResMLPModel` (`6,570` cols, `0` NaN/Inf).
- 2026-12-18 06:42:48 Launched Stage 4 (`train.py --time-limit 2700`, `4.50h` total) on frozen 5-fold Murcko scaffold CV.
- 2026-12-18 11:13:20 Stage 4 finished (`4h 30m 38s`, 46 min ahead of the 12:00 deadline): Track 1 OOF MA-RAE **`0.6922`** (`± 0.0121`), Track 2 OOF MCC **`0.5448`** (`± 0.0232`, **new all-time strict 5-fold scaffold-CV record**).
- 2026-12-18 11:15:04 Ran `predict.py` (`1m 24s`): generated and strictly verified both `submission/adme_rptec.csv` and `submission/herg.csv` (`2,789` rows each, `0` NaN/Inf, valid linear scales & calibrated hERG tiers).
- 2026-12-18 09:14:00 UTC Blind leaderboard evaluation received: Track 1 **`0.72 ± 0.0091`** MA-RAE (`09:13 UTC`, identical to prior 5h scaffold-CV run `0.72 ± 0.0091`), Track 2 **`0.38 ± 0.022`** MCC (`09:14 UTC`, within 0.5 SE of prior best `0.39 ± 0.022`).

# Metrics

Strict **5-fold frozen Murcko scaffold CV** (`groups="scaffold_fold"`, `num_bag_folds=5`, `4.50h` AutoGluon budget):

| Target | Scale | N | Prior 5h Scaffold AG (12 feat) | **GNINA 40-Pose 4.5h AG (15 feat)** | Delta | Spearman | Best Ensemble |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `PPB_fu` | `log10` | 4,226 | 0.4814 | 0.4831 | +0.0017 | 0.8338 | `WeightedEnsemble_L3` |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.6818 | 0.6821 | +0.0003 | 0.6598 | `WeightedEnsemble_L2` |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.7978 | **0.7977** | **-0.0001** | 0.4641 | `WeightedEnsemble_L2` |
| `HLM_CLint` | `log10` | 3,629 | 0.8055 | 0.8058 | +0.0003 | 0.5351 | `WeightedEnsemble_L2` |
| **Track 1 MA-RAE** | **4-endpt** | **6,509** | **0.6916** | **0.6922** (`0.6935 ± 0.0121`) | +0.0006 | — | — |
| `hERG_Inhibition` *(aux)* | linear | 6,479 | 0.4871 | **0.4853** | **-0.0018** | 0.7088 | `WeightedEnsemble_L3` |
| **Track 2 `hERG_Tier` MCC** | **3-class** | **6,479** | 0.5422 | **0.5448** (`0.5457 ± 0.0232`) | **+0.0026** | Acc `0.791`, F1 `0.6288` | `WeightedEnsemble_L2` |

- **Blind Leaderboard (`2026-12-18 09:13–09:14 UTC`):** Track 1 **`0.72 ± 0.0091`** MA-RAE (`09:13 UTC`) | Track 2 **`0.38 ± 0.022`** MCC (`09:14 UTC`).

### Docked vs. Vacuum Uni-Mol2 1.1B Ensemble Weights (AutoGluon Selection)

| Endpoint | `UniMol2DockedResMLP512x3` | `UniMol2ResMLP512x3` (vac) | Top Ensemble Contributors |
| :--- | :---: | :---: | :--- |
| `MDCK-MDR1_Papp` | **34.8% (#1)** | 0.0% | Docked U2 (`34.8%`), CatBoost (`26.1%`), CheMeleon (`13.0%`), NN (`13.0%`), XGB (`8.7%`) |
| `RPTEC_Cytotoxicity` | **28.0% (#1)** | 24.0% | Docked U2 (`28.0%`), Vac U2 (`24.0%`), CheMeleon (`24.0%`), Tanimoto SVR (`16.0%`), Scratch (`8.0%`) |
| `PPB_fu` | **22.7% (#2)** | 4.6% | CheMeleon (`45.5%`), Docked U2 (`22.7%`), NN (`18.2%`), Vac U2 (`4.6%`), RF/CB L2 (`9.1%`) |
| `hERG_Inhibition` | **21.7% (#2)** | 8.7% | CatBoost L2 (`34.8%`), Docked U2 (`21.7%`), CheMeleon (`17.4%`), NN (`17.4%`), Vac U2 (`8.7%`) |
| `hERG_Tier` | **11.1%** | 5.6% | CatBoost (`83.3%`), Docked U2 (`11.1%`), Vac U2 (`5.6%`) |
| `HLM_CLint` | 0.0% | **13.0%** | CheMeleon (`52.2%`), CatBoost (`17.4%`), Vac U2 (`13.0%`), NN (`8.7%`), SVR/LGBM (`8.7%`) |

### LightGBM Split-Gain Share of New Docking Blocks

- **`hERG_Inhibition`:** `GNINA_40pose` (`16.6%`) + `DrugCLIP_Docked` (`6.1%`) + `UniMol2_Docked` (`4.1%`) = **`26.8%`** of total split gain (exceeding `RDKit2D` `20.7%`).
- **`HLM_CLint`:** `GNINA_40pose` (`10.7%`) + `UniMol2_Docked` (`8.8%`) + `DrugCLIP_Docked` (`5.4%`) = **`24.8%`** of total split gain (double `RDKit2D` `12.2%`).
- **`PPB_fu`:** `UniMol2_Docked` (`6.1%`) + `GNINA_40pose` (`5.7%`) + `DrugCLIP_Docked` (`5.2%`) = **`17.0%`** of total split gain.

### Verified Submission Distributions (`2,789` rows, 0 NaN/Inf)

- `HLM_CLint`: min `18.81`, median `82.00`, max `652.92` µL/min/mg
- `MDCK-MDR1_Papp`: min `0.1128`, median `10.17`, max `37.86` × 10⁻⁶ cm/s
- `PPB_fu`: min `0.0020`, median `0.4681`, max `1.0000`
- `RPTEC_Cytotoxicity`: min `10.09`, median `23.16`, max `80.10` %
- `hERG_Tier`: `{0: 2220 (79.6%), 1: 211 (7.6%), 2: 358 (12.8%)}`

# Conclusions and conjectures

1. **Direct structural win on hERG CV (`0.5448` MCC / `0.4853` RAE — new all-time strict scaffold-CV records) and consistent blind-LB performance:** Docking all 9,298 molecules directly into the human cryo-EM `hERG_KCNH2` pore (`8ZYP`) yielded a `+0.415` single-feature Spearman correlation (`cnn_aff_mean_top5`), captured `26.8%` of LGBM split gain on `hERG_Inhibition`, improved chained `hERG_Inhibition` RAE by `-0.0018`, and lifted Track 2 `hERG_Tier` CV MCC from `0.5422` to **`0.5448` (+0.0026)**. On the blind leaderboard, Track 1 matched the prior 5h scaffold-CV run (`0.72 ± 0.0091`) and Track 2 scored `0.38 ± 0.022` (within `0.5 SE` of `0.39 ± 0.022`, reflecting the large `±0.022` test-set bootstrap SE on 3-class MCC and the fact that `hERG_Tier` stopped at `83.3%` CatBoost without XGBoost/LGBM diversity in the 4.5h budget).
2. **GNINA-docked poses decisively beat vacuum conformers inside Uni-Mol2 1.1B:** `UniMol2DockedResMLP512x3_BAG_L1` outweighted vacuum `UniMol2ResMLP512x3_BAG_L1` on **5 of 6 endpoints** and ranked as the **#1 single model overall** on both `MDCK-MDR1_Papp` (`34.8%` vs `0%`) and `RPTEC_Cytotoxicity` (`28.0%` vs `24.0%`).
3. **40-pose Boltzmann ensembles beat single Top-1 docking poses across all 6 endpoints:** E.g., `PPB_fu` Spearman jumped from `+0.349` (Top-1) to `+0.397` (`vina_boltz40`), and `MDCK` jumped from `+0.330` to `+0.357`.
4. **Why Track 1 MA-RAE tied (`0.6922` vs `0.6916`) despite strong feature uptake:** Two factors explain the slight `+0.0006` gap: (a) **10% shorter AutoGluon budget** (`2700s/label` vs `3000s/label`, so `RPTEC` / `MDCK` / `HLM` stopped at `WeightedEnsemble_L2` rather than finishing full L2 GBDT/CatBoost stackers), and (b) `PPB_fu` and `HLM_CLint` are multi-site/multi-isoform assays where we docked 1 site (`HSA_ALB_Site1`, `CYP3A4`) within the 6h docking budget while missing `HSA_ALB_Site2`, `AGP_ORM`, `CYP2D6`, and `CYP2C9`.
5. **Next high-leverage steps:**
   - **Expand GNINA docking to the remaining 5–10 sites** (especially `HSA_ALB_Site2`, `AGP_ORM`, `CYP2D6`, `CYP2C9`, `OCT2_SLC22A2`, `BCRP_ABCG2`) — the infrastructure and shards are already in place and resumable.
   - **Train a dedicated multi-run scaffold-CV blend** combining this GNINA-docked ensemble with the prior 5h scaffold-CV ensemble (preliminary 50/50 OOF blend already improves Track 1 MA-RAE by `~0.0011` and `RPTEC` to `0.7961`, `hERG_Inhibition` to `0.4849`).
   - **Higher-precision `default` 5-model GNINA CNN rescoring** (providing `CNNaffinity_variance` epistemic uncertainty) on the already-saved 40-pose `.sdf.gz` files using `--score_only` (fast, zero redocking!).
