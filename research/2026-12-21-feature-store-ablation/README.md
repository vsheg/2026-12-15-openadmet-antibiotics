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
- 2026-12-22 12:27:00 Verified ETKDGv3 row alignment (`energies.parquet`, `drugclip/etkdgv3.parquet`, `unimol2/etkdgv3.parquet` match exactly on `ligand_id` and `conf_idx`) and executed the full 30-block TabM (`tabm-mini`, `k = 32`) ablation on RTX 4090 (`8m 37s` total). Saved `metrics.csv` and `oof_novel.npz`.

# Metrics

Pooled 7-fold pure-novel Taylor–Butina OOF (`824` novel molecules, sorted by Track-1 `MA-RAE ↓`). Bold highlights the best single block per column.

| Rank | Block | Dim | MA-RAE ↓ | Fold SD | HLM ↓ | MDCK ↓ | PPB ↓ | RPTEC ↓ | hERG RAE ↓ | hERG MCC (30/70) ↑ | hERG MCC (pm) ↑ | Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `chemeleon` | 2048 | **0.8442** | 0.0321 | 0.9401 | **0.7668** | **0.7125** | 0.9573 | 0.6371 | 0.4352 | 0.4236 | 23.4 |
| 2 | `rdkit_2d` | 217 | 0.8556 | 0.0338 | 0.9341 | 0.7872 | 0.7614 | **0.9396** | 0.6669 | 0.4291 | 0.4069 | 14.9 |
| 3 | `unimol2_etkdgv3_mean_boltz` | 1536 | 0.8597 | 0.0228 | 0.9602 | 0.7834 | 0.7369 | 0.9582 | 0.6583 | 0.4261 | 0.4385 | 19.4 |
| 4 | `unimol2_etkdgv3_mean_minE` | 1536 | 0.8629 | 0.0220 | 0.9620 | 0.7868 | 0.7469 | 0.9560 | 0.6605 | 0.4294 | 0.4394 | 19.3 |
| 5 | `moljepa_ecfp` | 512 | 0.8647 | 0.0122 | **0.9313** | 0.8171 | 0.7609 | 0.9495 | 0.6630 | 0.4314 | 0.4375 | 14.2 |
| 6 | `moljepa_cls` | 512 | 0.8685 | 0.0313 | 0.9400 | 0.8195 | 0.7605 | 0.9539 | **0.6288** | 0.4719 | **0.4600** | 14.3 |
| 7 | `moljepa_bioxmol` | 512 | 0.8773 | 0.0211 | 0.9414 | 0.8296 | 0.7965 | 0.9415 | 0.6422 | **0.4785** | 0.4541 | 14.5 |
| 8 | `moljepa_graph` | 512 | 0.8839 | 0.0244 | 0.9536 | 0.8207 | 0.7975 | 0.9636 | 0.6656 | 0.4224 | 0.4230 | 14.2 |
| 9 | `unimol2_etkdgv3_cls_boltz` | 1536 | 0.8845 | 0.0270 | 0.9745 | 0.8047 | 0.8052 | 0.9537 | 0.6995 | 0.3895 | 0.3798 | 19.2 |
| 10 | `unimol2_etkdgv3_cls_minE` | 1536 | 0.8891 | 0.0283 | 0.9730 | 0.8151 | 0.8116 | 0.9568 | 0.7025 | 0.3776 | 0.3711 | 19.2 |
| 11 | `moljepa_uma` | 512 | 0.8899 | 0.0243 | 0.9801 | 0.8349 | 0.7931 | 0.9516 | 0.6559 | 0.4570 | 0.4250 | 14.3 |
| 12 | `moljepa_pcba_targets` | 512 | 0.8903 | 0.0366 | 0.9904 | 0.8447 | 0.7690 | 0.9572 | 0.6424 | 0.4648 | 0.4351 | 14.2 |
| 13 | `moljepa_moe` | 512 | 0.8932 | 0.0344 | 0.9738 | 0.8237 | 0.8095 | 0.9658 | 0.6353 | 0.4297 | 0.4480 | 14.2 |
| 14 | `moljepa_tdc_targets` | 512 | 0.9004 | 0.0378 | 0.9819 | 0.8768 | 0.7852 | 0.9576 | 0.6766 | 0.4465 | 0.3868 | 14.2 |
| 15 | `fp_atompair` | 2048 | 0.9037 | 0.0324 | 0.9641 | 0.8372 | 0.8283 | 0.9851 | 0.7365 | 0.3431 | 0.3284 | 21.5 |
| 16 | `moljepa_boltz` | 512 | 0.9088 | 0.0280 | 1.0048 | 0.8341 | 0.8230 | 0.9734 | 0.6647 | 0.4415 | 0.4026 | 14.4 |
| 17 | `moljepa_chembl_targets` | 512 | 0.9125 | 0.0471 | 0.9853 | 0.8695 | 0.8395 | 0.9559 | 0.6843 | 0.4151 | 0.3835 | 14.3 |
| 18 | `moljepa_boltz_preds` | 512 | 0.9199 | 0.0360 | 1.0280 | 0.8757 | 0.8089 | 0.9670 | 0.6887 | 0.3879 | 0.3932 | 14.2 |
| 19 | `fp_maccs` | 167 | 0.9199 | 0.0211 | 0.9864 | 0.8646 | 0.8686 | 0.9601 | 0.7341 | 0.3500 | 0.3490 | 12.4 |
| 20 | `fp_rdk` | 2048 | 0.9369 | 0.0386 | 1.0045 | 0.9229 | 0.8443 | 0.9759 | 0.7758 | 0.3205 | 0.3284 | 21.8 |
| 21 | `fp_torsion` | 2048 | 0.9384 | 0.0087 | 0.9875 | 0.9099 | 0.8532 | 1.0028 | 0.8041 | 0.2822 | 0.3098 | 22.3 |
| 22 | `fp_ecfp4` | 2048 | 0.9392 | 0.0211 | 0.9914 | 0.9279 | 0.8452 | 0.9923 | 0.7645 | 0.3415 | 0.3539 | 22.1 |
| 23 | `fp_ecfp6` | 2048 | 0.9404 | 0.0169 | 0.9669 | 0.9389 | 0.8741 | 0.9816 | 0.7622 | 0.3116 | 0.3180 | 22.2 |
| 24 | `sand` | 512 | 0.9434 | 0.0286 | 0.9658 | 0.8800 | 0.9131 | 1.0148 | 0.7743 | 0.2912 | 0.3334 | 14.5 |
| 25 | `fp_fcfp6` | 2048 | 0.9491 | 0.0220 | 1.0095 | 0.9052 | 0.8870 | 0.9945 | 0.7603 | 0.3389 | 0.3365 | 22.0 |
| 26 | `fp_fcfp4` | 2048 | 0.9539 | 0.0356 | 0.9954 | 0.9202 | 0.8824 | 1.0174 | 0.7444 | 0.3554 | 0.3564 | 22.2 |
| 27 | `drugclip_etkdgv3_boltz` | 128 | 0.9595 | 0.0367 | 1.0138 | 0.8954 | 0.9310 | 0.9979 | 0.7633 | 0.3249 | 0.3564 | 11.7 |
| 28 | `drugclip_etkdgv3_minE` | 128 | 0.9625 | 0.0374 | 1.0157 | 0.8981 | 0.9351 | 1.0009 | 0.7649 | 0.3439 | 0.3459 | 11.7 |
| 29 | `moljepa_nabla_targets` | 512 | 1.0074 | 0.0338 | 1.0144 | 0.9783 | 1.0367 | 1.0001 | 0.7316 | 0.3359 | 0.3601 | 14.2 |
| 30 | `moljepa_xtb_targets` | 512 | 1.0272 | 0.0310 | 1.0208 | 1.0008 | 1.0691 | 1.0182 | 0.8091 | 0.2897 | 0.2908 | 14.2 |

### Exploratory OOF Blend Complementarity (Equal-Weight Averages)

| Blend | MA-RAE ↓ | Δ vs `chemeleon` | HLM ↓ | MDCK ↓ | PPB ↓ | RPTEC ↓ | hERG RAE ↓ | hERG MCC (30/70) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `chemeleon` (single best) | 0.8442 | — | 0.9401 | 0.7668 | 0.7125 | 0.9573 | 0.6371 | 0.4352 |
| `chemeleon` + `rdkit_2d` (50/50) | 0.8321 | -0.0121 | 0.9180 | 0.7624 | 0.7126 | 0.9353 | 0.6396 | 0.4315 |
| `chemeleon` + `moljepa_cls` (50/50) | 0.8325 | -0.0116 | 0.9179 | 0.7710 | 0.7027 | 0.9386 | 0.6191 | 0.4451 |
| `chemeleon` + `moljepa_ecfp` (50/50) | 0.8326 | -0.0116 | 0.9151 | 0.7712 | 0.7047 | 0.9393 | 0.6342 | 0.4319 |
| `chemeleon` + `unimol2_etkdgv3_mean_boltz` (50/50) | 0.8342 | -0.0100 | 0.9313 | 0.7601 | 0.7010 | 0.9445 | 0.6354 | 0.4303 |
| `chemeleon` + `moljepa_pcba_targets` (50/50) | 0.8354 | -0.0087 | 0.9306 | 0.7770 | 0.7012 | 0.9329 | **0.6142** | **0.4767** |
| Equal 4-way (`chemeleon`, `rdkit_2d`, `unimol2_mean_boltz`, `moljepa_cls`) | 0.8280 | -0.0162 | 0.9200 | **0.7593** | **0.7011** | **0.9316** | 0.6252 | 0.4363 |
| Equal 5-way (+ `moljepa_ecfp`) | **0.8278** | **-0.0164** | **0.9158** | 0.7619 | 0.7017 | 0.9317 | 0.6268 | 0.4490 |

# Conclusions and conjectures

1. **Four clearly distinct Tier-1 feature families dominate pure-novel generalization**, each owning a different endpoint:
   - **`chemeleon`** (`0.8442`) is #1 overall and leads on **MDCK-MDR1_Papp** (`0.7668`) and **PPB_fu** (`0.7125`).
   - **`rdkit_2d`** (`0.8556`, only `217`-d) is #2 overall, leads on **RPTEC_Cytotoxicity** (`0.9396`), and is #2 on **HLM_CLint** (`0.9341`).
   - **`unimol2_etkdgv3_mean_boltz`** (`0.8597`) is the top 3D representation (#2 on MDCK and PPB).
   - **Mol-JEPA (`moljepa_ecfp` `0.8647`, `moljepa_cls` `0.8685`, `moljepa_bioxmol` `0.8773`)** leads on **HLM_CLint** (`moljepa_ecfp` `0.9313`, lowest fold SD `0.0122`), **hERG_Inhibition RAE** (`moljepa_cls` `0.6288`), and **hERG_Tier MCC** (`moljepa_bioxmol` `0.4785` / `moljepa_cls` `0.4719` at 30/70, `0.4600` prior-matched).
2. **Uni-Mol2 `atom_mean` decisively outperforms `cls`**, and **Boltzmann 300 K pooling consistently beats `minE`**:
   - `atom_mean` beats `cls` by `~0.025–0.026` MA-RAE (`0.8597` vs `0.8845` Boltz; `0.8629` vs `0.8891` minE) and `+0.037` to `+0.068` hERG MCC.
   - Boltzmann 300 K weighting edges out `minE` across all 3 conformer pairs (`-0.0030` to `-0.0046` MA-RAE). Drop `cls` and `minE` variants going forward; standardize on `unimol2_etkdgv3_mean_boltz`.
3. **Mol-JEPA modalities span the entire ranking (`0.8647` to `1.0272`)**:
   - High-value modalities: `ecfp`, `cls`, `bioxmol`, `graph`, `uma`, `pcba_targets`, `moe`, `tdc_targets`. Notably, `pcba_targets` (`0.4648`) and `bioxmol` (`0.4785`) carry disproportionately strong hERG/bioactivity signal that complements `chemeleon` (`chemeleon + moljepa_pcba_targets` reaches `hERG RAE = 0.6142`, `MCC = 0.4767`).
   - Pure QM target projections (`moljepa_nabla_targets` `1.0074`, `moljepa_xtb_targets` `1.0272`) are worse than the median baseline on Track 1 and should be excluded from concatenated feature sets.
4. **Raw RDKit fingerprints underperform on novel scaffolds (`0.9037–0.9539`)**:
   - Topological/pharmacophore summaries (`fp_atompair` `0.9037`, `fp_maccs` `0.9199`) generalize better to unseen chemical series than circular hash fingerprints (`fp_ecfp4/6` `~0.940`, `fp_fcfp4/6` `~0.950`). Still, none approach the top 4 families individually in TabM; they may remain useful primarily for tree/kernel models or as compact add-ons (`fp_atompair`, `fp_maccs`).
5. **Standalone protein/pocket-aligned embeddings (`sand` `0.9434`, `drugclip_etkdgv3` `0.9595`) are weak on TabM**:
   - Their value, if any, is likely restricted to specific protein-docking interactions rather than generic ligand-only ADME representations.
6. **Strong cross-family complementarity**:
   - Simply averaging OOF predictions across the 4–5 top complementary blocks (`chemeleon`, `rdkit_2d`, `unimol2_etkdgv3_mean_boltz`, `moljepa_cls`, `moljepa_ecfp`) drops pure-novel MA-RAE from `0.8442` to **`0.8278` (`-0.0164`)** without any weight tuning.
   - **Next conjecture:** Compare (a) early feature-concatenation TabM / GBDT / MLP models built on the pruned Tier-1 core (`chemeleon` + `rdkit_2d` + `unimol2_etkdgv3_mean_boltz` + top Mol-JEPA modalities `ecfp`/`cls`/`bioxmol`/`pcba_targets`) against (b) late ensembling of per-block and multi-block models, and check whether Track-2 hERG specifically benefits from weighting `moljepa_cls` / `moljepa_bioxmol` / `moljepa_pcba_targets` higher.
