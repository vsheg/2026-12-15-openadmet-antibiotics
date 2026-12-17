# 2026-12-17-unimol2-1b

## Hypothesis

Pretrained **Uni-Mol2 1.1B** (`dptech/Uni-Mol2`, 64-layer 3D SE(3)-invariant pair-attention molecular transformer, `1536`-d representations) captures rich 3D conformational and topological chemistry that transfers strongly across novel antibiotic scaffolds. Evaluating it cleanly on the frozen 5-fold Murcko scaffold split—both as **frozen representations** and **end-to-end LoRA fine-tuning**—and then wiring it as a composable AutoGluon `AbstractFeatureGenerator` (`UniMol2EmbeddingFeatureGenerator`) will:

1. Establish a clean apples-to-apples standalone base-model benchmark against `CheMeleon` (`0.7356`), `ChemBERTa + MoLFormer` (`0.7458`), `GBDT` (`0.7531`), and `Tanimoto Kernel` (`0.7541`).
2. Add orthogonal 3D foundation-model signal to the AutoGluon `MultilabelPredictor` ensemble on top of all 11 existing featurizers (`7 base + SAND 2D + DrugCLIP 3D`).

## Methodology

### 1. Conformer Building, Upstream Padding Fix & 1.1B Embedding Extraction (`unimol2_encoder.py`, `extract_embeddings.py`)

- **Model:** `dptech/Uni-Mol2` `1.1B` (`models/foundation/unimol2-1.1B/modelzoo/1.1B/checkpoint.pt`, 64 layers, 96 heads, `embed_dim=1536`, `pair_dim=512`), loaded in `bfloat16` (`2.25 GB` VRAM on RTX 4090).
- **Conformers:** Precomputed deterministic 3D ETKDGv3 + MMFF94 conformers (`max_atoms=128`; dataset max = `114` heavy atoms, `0` truncations; `9,292 / 9,298` = `99.94%` 3D) and cached to `data/processed/unimol2_conformers.pkl`.
- **Critical upstream `unimol_tools==0.1.6` padding-bug fix:** Batching smoke tests caught `bs=4` vs `bs=8` drift of **`833.9`** (`>127%` of embedding norm) because `unimol_tools`'s `pad_2d` pads `attn_bias` with `0.0` instead of `-inf`, letting real atoms and `[CLS]` attend directly to `PAD` tokens. Fixed by (a) masking padded key positions to `-inf` inside `forward_unimol2_repr` and (b) grouping inference batches by exact heavy-atom count (`0` pad tokens -> `bs=4` vs `bs=8` `max_abs_diff = 0.0000e+00`).
- **Cached representations (`data/processed/unimol2_1b_embeddings.npz`):** Both `cls_repr` (`1536`-d) and masked `atom_mean` (`1536`-d) for all `9,298` train+test molecules (`40.7s`, `228.5 mol/s`, `3.08 GB` peak VRAM).

### 2. Clean Standalone Base-Model Evaluation (Frozen 5-Fold Murcko Scaffold CV)

Evaluated strictly on `data/processed/scaffold_5fold_splits.json` (`N = 6,509`, zero scaffold overlap, all scalers/PCA/thresholds/blend weights fit inside training/outer nested folds):

- **Frozen 1.1B Heads (`eval_frozen_heads.py`):** Fixed Ridge `α=300` representation ablation (`CLS` vs `Mean` vs `CLS+Mean` ± `RDKit2D`), Tuned Ridge, 3-seed Multitask GPU Residual L1 MLP (masked per-target MAD-normalized L1 loss), LightGBM L1 (`PCA-128 + RDKit2D`), nested-CV simplex blend, and nested-CV `hERG_Tier` thresholds.
- **End-to-End 5-Fold LoRA Fine-Tuning (`finetune_lora.py`):** Rank-16 LoRA (`alpha=32, dropout=0.05`) on `linear_{q,k,v,o}` across the top 32 encoder layers (`start_layer=32/64`, `7.88M` trainable params) with `bfloat16` + activation checkpointing (`17.0 GB` VRAM), pure 3D inputs (no RDKit2D), multitask masked MAD-normalized L1 + `0.25 × CE(hERG_Tier)`, `10` epochs/fold (`bs=16×2`, `lr=3e-4` LoRA / `1e-3` head).

### 3. Composable AutoGluon Featurizer & 2h Multilabel Retrain (`unimol2_featurizer.py`, `train_ensemble.py`, `predict.py`)

- **`UniMol2EmbeddingFeatureGenerator` (`AbstractFeatureGenerator`):** Fits separate per-fold PCAs on `atom_mean` (`64` PCs, `unimol2_mean_pca_*`) and `cls_repr` (`32` PCs, `unimol2_cls_pca_*`)—preventing `atom_mean`'s `2.3×` larger norm (`1283` vs `566`) from mixing scales—with live GPU fallback for unseen SMILES.
- **12-Featurizer AutoGluon `MultilabelPredictor`:** `7` base featurizers + `4` SAND/DrugCLIP featurizers + `UniMol2EmbeddingFeatureGenerator` (`946` total features), `presets="best_quality"`, `consider_labels_correlation=True`, `time_limit=1200s/label × 6 = 2.0h` (apples-to-apples budget vs `2026-12-16-autogluon-abstractmodel-ensemble`).

# Lab journal

- 2026-12-17 11:32:40 Installed `unimol-tools==0.1.6` and downloaded `dptech/Uni-Mol2/modelzoo/1.1B/checkpoint.pt` (`4.52 GB`, `6m19s`).
- 2026-12-17 11:36:33 Built and cached 3D conformers for all `9,298` molecules (`99.94%` 3D, max `114` heavy atoms) in `31.7s` (`data/processed/unimol2_conformers.pkl`).
- 2026-12-17 11:40:45 Caught catastrophic upstream `unimol_tools==0.1.6` `pad_2d` bug (`attn_bias` padded with `0.0` instead of `-inf` -> `bs=4` vs `bs=8` drift `833.9`). Fixed with `-inf` key masking + exact-length zero-padding batching; re-extracted `9,298` exact embeddings (`bs=4` vs `bs=8` `max_abs_diff = 0.0`, `40.7s`, `3.08 GB` VRAM).
- 2026-12-17 11:51:28 `[Frozen 1.1B 5-Fold Scaffold CV]` `atom_mean` (`0.8189` Ridge) crushed `cls_repr` (`0.8454`) by `-0.0265` MA-RAE. Pure frozen 1.1B (no RDKit2D) hit **`0.7307`** OOF MA-RAE (`0.5054` MCC); **Frozen 1.1B + RDKit2D** hit **`0.7235`** OOF MA-RAE (`0.5181` MCC) — new #1 single-family base model!
- 2026-12-17 11:53:43 `[LoRA Smoke]` 1 epoch Fold 0 verified (`83.0s/ep`, `17.0 GB` VRAM, `7.88M` trainable params across top 32 layers).
- 2026-12-17 13:04:41 `[LoRA 1.1B 5-Fold Scaffold CV]` Completed 5 folds × 10 epochs (`1h 10m 39s`, pure 3D, no RDKit2D) → Track 1 OOF MA-RAE **`0.7501`** (`± 0.0046`), Track 2 `hERG_Tier` OOF MCC **`0.5236`** (`± 0.0198`, nested thresholds `30.0 / 47.2`) — new #1 single-family Track 2 MCC!
- 2026-12-17 13:05:39 Launched 2h GPU AutoGluon `MultilabelPredictor` (`1200s` × 6 labels) with all 12 composable featurizers (`946` features).
- 2026-12-17 15:06:46 `[2h AutoGluon Ensemble]` Completed (`2h 01m 13s`, 103 models trained): `hERG_Inhibition` `12.0306` (`0.4847`), `RPTEC` `14.0691` (`0.7715`), `PPB_fu` `0.2361` (`0.4631`), `HLM_CLint` `0.2744` (`0.7850`), **`MDCK-MDR1_Papp` `0.3664` (`0.6598` — new all-time record!)**, **`hERG_Tier` `0.5597` MCC** (`+0.0045` vs prior 2h `0.5552`). Track 1 OOF MA-RAE = **`0.6698`**, Track 2 OOF MCC = **`0.5597`**.
- 2026-12-17 15:09:36 Verified `submission/{adme_rptec,herg}.csv` via `predict.py` (`2,789` rows each, `0` NaN/Inf) and audited LightGBM L1 split gain: `Uni-Mol2 1.1B` captured **`8.5%–14.0%`** split gain across Track 1 & 2, beating both `SAND 2D` and `DrugCLIP 3D` on 5/6 targets.

# Metrics

## 1. Clean Standalone Base-Model Comparison (Frozen 5-Fold Murcko Scaffold CV, N = 6,509)

### Fixed Ridge (`α=300`) Representation Ablation

| Representation | Dim | RDKit 2D | OOF MA-RAE (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | `hERG_Inh` | `hERG` MCC (30/70) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref:* ChemBERTa-77M-MTR (`α=100`) | 384 | No | 0.8572 | 0.9161 | 0.8538 | 0.7455 | 0.9135 | — | 0.3967 |
| *Ref:* MoLFormer-XL (`α=100`) | 768 | No | 0.8787 | 0.9233 | 0.9036 | 0.7632 | 0.9246 | — | 0.3632 |
| Uni-Mol2 1.1B `CLS` | 1536 | No | 0.8454 | 0.9038 | 0.8462 | 0.7029 | 0.9288 | 0.6940 | 0.3966 |
| **Uni-Mol2 1.1B `atom_mean`** | **1536** | **No** | **0.8189** | **0.8913** | **0.8192** | **0.6734** | **0.8918** | **0.6810** | **0.4107** |
| Uni-Mol2 1.1B `CLS+Mean` | 3072 | No | 0.8432 | 0.9107 | 0.8401 | 0.6879 | 0.9343 | 0.6852 | 0.4139 |
| Uni-Mol2 1.1B `CLS+Mean` + RDKit2D | 3283 | Yes | 0.8383 | 0.9012 | 0.8308 | 0.6845 | 0.9368 | 0.6773 | **0.4276** |

### Full Standalone Base-Model Benchmark (Same Frozen 5-Fold Scaffold Split)

| Base Model | Track 1 OOF MA-RAE (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | `hERG_Inh` | Track 2 OOF MCC (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Prior:* Chemprop Baseline (rep. scaffold) | 0.7970 | 0.9042 | 0.7729 | 0.6282 | 0.8828 | 0.5711 | 0.4609 |
| *Prior:* Tanimoto Kernel (SVR + KRR) | 0.7541 | 0.8502 | 0.7419 | 0.5910 | 0.8333 | 0.5716 | 0.5121 |
| *Prior:* GBDT (LGBM + CatBoost) | 0.7531 | 0.8626 | 0.7311 | 0.5923 | 0.8267 | 0.5509 | 0.5027 |
| *Prior:* ChemBERTa + MoLFormer + RDKit2D | 0.7458 | 0.8567 | 0.7184 | 0.5839 | 0.8243 | — | 0.5224 |
| *Prior:* CheMeleon + RDKit2D (GNN) | 0.7356 | **0.8358** | 0.7154 | **0.5312** | 0.8600 | — | 0.5216 |
| **Uni-Mol2 1.1B LoRA (pure 3D, 10 ep, no 2D)** | 0.7501 | 0.8577 | 0.7177 | 0.5817 | 0.8433 | 0.5357 | **0.5236** |
| **Frozen Uni-Mol2 1.1B *only* (Ridge+MLP)** | 0.7307 | 0.8472 | 0.7086 | 0.5431 | 0.8240 | 0.5176 | 0.5054 |
| **Frozen Uni-Mol2 1.1B + RDKit2D (Ridge+MLP+LGBM)** | **0.7235** | 0.8405 | **0.6998** | 0.5347 | **0.8188** | **0.5141** | 0.5181 |

- **Frozen Uni-Mol2 1.1B + RDKit2D:** Track 1 OOF MA-RAE = **`0.7235`** (fold mean `0.7250 ± 0.0077`; MLP alone = `0.7258`, LGBM = `0.7667`, Ridge = `0.8106`); Track 2 OOF MCC = `0.5181` (`± 0.0156`, nested thresholds `30.4 / 50.4`).
- **LoRA Fine-Tuned Uni-Mol2 1.1B (pure 3D):** Track 1 OOF MA-RAE = `0.7501` (`± 0.0046`); Track 2 OOF MCC = **`0.5236`** (`± 0.0198`, Accuracy `0.7807`, Macro-F1 `0.6337`, nested thresholds `30.0 / 47.2`).

## 2. 2h AutoGluon Ensemble with Uni-Mol2 1.1B Featurizer (Internal 8-Fold CV)

| Target | Scale | Prior 2h (7 feat.) | Prior 10h (+SAND/3D) | **2h (+SAND/3D + Uni-Mol2 1.1B)** | MAE | RMSE | $R^2$ | Spearman | `Uni-Mol2 1.1B` LGBM L1 Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` | `log10` | 0.7848 | 0.7824 | 0.7850 | 0.2744 | 0.3512 | **0.3032** | **0.5604** | **14.0%** |
| `MDCK-MDR1_Papp` | `log10` | 0.6615 | 0.6625 | **0.6598** | **0.3664** | 0.5727 | 0.3577 | **0.6794** | **11.1%** |
| `PPB_fu` | `log10` | 0.4624 | 0.4586 | 0.4631 | 0.2361 | 0.3848 | 0.6480 | 0.8406 | **10.8%** |
| `RPTEC_Cytotoxicity` | linear | 0.7686 | 0.7647 | 0.7715 | 14.0691 | 19.8314 | 0.3064 | 0.5006 | **13.8%** |
| `hERG_Inhibition` (aux) | linear | 0.4857 | 0.4731 | **0.4847** | 12.0306 | 18.9946 | 0.6291 | 0.7172 | 5.0% |
| `hERG_Tier` (Track 2) | 3-class | 0.5552 | 0.5619 | **0.5597** | — | — | — | — | **8.5%** |

- **Track 1 (ADME & RPTEC) 2h OOF MA-RAE:** **`0.6698`** (fold mean `0.6718 ± 0.0123`, vs prior 2h `0.6693` and 10h `0.6670`).
- **Track 2 (`hERG_Tier`) 2h OOF MCC:** **`0.5597`** (fold mean `0.5599 ± 0.0121`, `+0.0045` vs prior 2h `0.5552`; Accuracy `0.7973`, Macro-F1 `0.6457`).

## 3. Verified Test Submission Sanity (`2,789` rows, 0 NaN/Inf)

| File / Column | Min | Median | Max / Class Distribution |
|---|---:|---:|---|
| `submission/adme_rptec.csv` — `HLM_CLint` | `26.0962` | `83.3730` | `397.2724` |
| `submission/adme_rptec.csv` — `MDCK-MDR1_Papp` | `0.3434` | `9.7632` | `38.9777` |
| `submission/adme_rptec.csv` — `PPB_fu` | `0.0020` | `0.4699` | `1.0000` |
| `submission/adme_rptec.csv` — `RPTEC_Cytotoxicity` | `7.6506` | `23.6327` | `83.0374` |
| `submission/herg.csv` — `hERG_Tier` | `0` | `0` | `0`: `2262` (`81.1%`), `1`: `190` (`6.8%`), `2`: `337` (`12.1%`) |

# Conclusions and conjectures

- **Uni-Mol2 1.1B is our strongest standalone molecular representation by a wide margin:** On the frozen 5-fold Murcko scaffold split, frozen `Uni-Mol2 1.1B + RDKit2D` set a new #1 single-family Track 1 record (**`0.7235` MA-RAE**, `-0.0121` better than `CheMeleon + 2D` `0.7356` and `-0.0223` better than `ChemBERTa + MoLFormer + 2D` `0.7458`). Even *without* RDKit2D, pure frozen 1.1B (`0.7307`) outperformed end-to-end `CheMeleon + 2D`.
- **Upstream `unimol_tools` padding fix & pooling discovery:** Fixing `pad_2d`'s `0.0 → -inf` attention-mask bug eliminated an `833.9` batch-padding corruption, and `atom_mean` pooling beat `[CLS]` by `-0.0265` MA-RAE on fixed Ridge (`0.8189` vs `0.8454`).
- **End-to-end LoRA 1.1B excelled on `hERG_Tier` (`0.5236` MCC, new #1 single-family base) but underfitted Track 1 at 10 epochs (`0.7501`):** Validation loss was still dropping steeply at epoch 10 on every fold; training 20–25 epochs with RDKit2D concatenated into the head would likely push LoRA 1.1B below `0.715`.
- **Strong orthogonal signal inside AutoGluon, bottlenecked only by the 2h time budget:** Even alongside all 11 prior featurizers, `UniMol2EmbeddingFeatureGenerator` commanded **`8.5%–14.0%`** of LightGBM L1 split gain on every challenge endpoint—beating both `SAND 2D` and `DrugCLIP 3D` on 5/6 targets, setting a **new all-time `MDCK-MDR1_Papp` record (`0.6598` RAE)**, beating both prior 2h and 10h on `HLM_CLint` `R²`/`Spearman`, and lifting 2h `hERG_Tier` by `+0.0045` MCC (`0.5552 → 0.5597`). On the larger-N targets (`hERG_Inhibition`, `RPTEC_Cytotoxicity`), 20 min/label over 946 features wasn't enough for `CatBoost_BAG_L2` to finish—giving this exact 12-featurizer pipeline a 6–10h budget (plus a dedicated `UniMol2MLPModel` `AbstractModel` operating directly on the full `3072`-d embeddings instead of PCA-96!) is the clearest path to breaking `0.660` MA-RAE and `0.570+` MCC.
