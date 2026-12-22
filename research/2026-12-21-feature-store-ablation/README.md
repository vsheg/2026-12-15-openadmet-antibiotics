# 2026-12-21-feature-store-ablation

## Hypothesis

Fixing a single **TabM** (`tabm-mini`, `k = 32` BatchEnsemble heads, 3 blocks × 512, `dropout = 0.2`) with identical shared hyperparameters and the unified interval-censored `C2` L1 loss (`w = 0.25`) on our **7-fold pure-novel Taylor–Butina split** (`0%` published molecules in any validation cluster, `824` molecules across `694` clusters) will give a clean, apples-to-apples ranking of all **30** 2D and ETKDGv3 3D ligand feature blocks.

## Methodology

- **Split:** Canonical 7-fold pure-novel Taylor–Butina (`src.splits.load_butina_splits()` → `butina_tc35_novel_7fold_splits.json`, `~6,391` train / `115–121` val per fold; `824` pooled pure-unstudied validation molecules).
- **Fixed model (shared across all 30 runs):** `TabM` (`tabm-mini`, `k = 32`, `n_blocks = 3`, `d_block = 512`, `dropout = 0.2`, `num_embeddings = None`), `AdamW(lr = 2e-3, wd = 3e-4)`, cosine LR schedule over `45` fixed epochs (`batch_size = 256`, `seed = 42 + fold`, zero validation peeking).
- **Loss:** Unified 1-term interval-censored `C2` L1 (`w = 1.0` exact, `w = 0.25` `< B` / `> B`, standardized per fold to `median = 0, MAD = 1` across all 5 regression endpoints: `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, `RPTEC_Cytotoxicity`, `hERG_Inhibition`), averaged independently across the `32` heads during training and ensemble-averaged at inference. `hERG_Tier` MCC is scored directly from predicted `hERG_Inhibition` (`30/70` and fold-fit prior-matched cutpoints).
- **Preprocessing:**
  - **Embeddings (`21` runs):** raw `float32` (no `StandardScaler`).
  - **`rdkit_2d` (`1` run):** fold-fit median imputation + `QuantileTransformer(output_distribution="normal")`.
  - **RDKit fingerprints (`8` runs):** `log1p(count)` for the 7 count FPs; raw `0/1` for `maccs`.
  - **Conformer pooling (`etkdgv3`):** Boltzmann weighting at `T = 300 K` (`kT = 0.596161 kcal/mol` on `rel_energy_kcal`) vs minimum-energy conformer (`argmin(rel_energy_kcal)` per ligand).
- **30 Feature Runs:**
  1. `chemeleon` (`chemeleon/ligands.parquet`, `2048`-d)
  2. `drugclip_etkdgv3_boltz`, `drugclip_etkdgv3_minE` (`drugclip/etkdgv3.parquet`, `128`-d)
  3. `moljepa_cls` + 12 individual modalities (`bioxmol`, `boltz`, `boltz_preds`, `chembl_targets`, `ecfp`, `graph`, `moe`, `nabla_targets`, `pcba_targets`, `tdc_targets`, `uma`, `xtb_targets`, `512`-d each)
  4. `rdkit_2d` (`rdkit/2d-descriptors.parquet`, `217`-d)
  5. `fp_ecfp4`, `fp_ecfp6`, `fp_fcfp4`, `fp_fcfp6`, `fp_atompair`, `fp_torsion`, `fp_rdk` (`2048`-d count FPs), `fp_maccs` (`167`-d)
  6. `sand` (`sand/ligands.parquet`, `512`-d)
  7. `unimol2_etkdgv3_mean_boltz`, `unimol2_etkdgv3_cls_boltz`, `unimol2_etkdgv3_mean_minE`, `unimol2_etkdgv3_cls_minE` (`unimol2/etkdgv3.parquet`, `1536`-d each)

# Lab journal

- 2026-12-21 22:32:00 Initialized experiment scripts on 7-fold pure-novel Butina splits.
- 2026-12-22 12:12:00 Locked 30-run 2D + ETKDGv3 TabM comparison spec (raw embeddings without StandardScaler, count FPs, fixed 45-epoch schedule, both Uni-Mol2 `atom_mean` & `cls`, all 13 Mol-JEPA modalities individually).

# Metrics

*Pending run.*

# Conclusions and conjectures

*Pending run.*
