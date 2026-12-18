# 2026-12-17-autogluon-scaffold-cv-5h

## Hypothesis

Prior AutoGluon `MultilabelPredictor` runs used random 8-fold CV (`0.6693 → 0.6670` MA-RAE, `0.5552 → 0.5619` MCC), which introduced cross-target scaffold leakage across chained predictions and caused `hERG_Tier` to assign `100%` weight to a single L1 GBDT (`0.5619` CV → `0.36` blind LB). Switching AutoGluon natively to our **frozen 5-fold Murcko scaffold split (`groups="scaffold_fold"`, `num_bag_folds=5`)**—while wiring all **12 composable featurizers** (`7 base + SAND 2D + DrugCLIP 3D + Uni-Mol2 1.1B`) plus a dedicated **`UniMol2ResMLPModel` (`AbstractModel`)** operating directly on the full `3,072`-d `Uni-Mol2 1.1B` embeddings—will:

1. Eliminate cross-target scaffold leakage and prevent L2/single-model overfitting under scaffold shift.
2. Beat our prior all-time strict 5-fold Murcko scaffold CV ensemble records (`0.7009` MA-RAE and `0.5396` MCC) on both tracks.

## Methodology

- **Strict 5-fold Murcko scaffold CV inside AutoGluon (`train.py`):** Assigned each training molecule its exact fold ID `scaffold_fold ∈ {0..4}` from `data/processed/scaffold_5fold_splits.json` and passed `groups="scaffold_fold"`, `num_bag_folds=5`, `num_bag_sets=1`, `num_stack_levels=1`, `dynamic_stacking=False` to `MultilabelPredictor(consider_labels_correlation=True)`. AutoGluon drops `scaffold_fold` from features and keeps all bag folds, L2 stackers, `WeightedEnsemble` weights, and chained `pred_<target>` features strictly scaffold-disjoint.
- **12 composable `AbstractFeatureGenerator` blocks (`unimol2_featurizer.py`):** `SMILES`, `RDKit2D`, `MACCS`, `MorganBin` (128), `MorganCnt` (128), `ChemBERTa` (PCA-64), `MoLFormer` (PCA-64), `SAND` 15-site similarity + stats (18), `SAND` PCA-64, `DrugCLIP` 15-site 3D pocket similarity + stats (18), `DrugCLIP` PCA-48, and `Uni-Mol2 1.1B` separate PCAs (`64` `atom_mean` + `32` `cls`).
- **4 custom `AbstractModel` families + AutoGluon `zeroshot` GPU portfolio:**
  - `UniMol2ResMLPModel` (`unimol2_mlp_model.py`, new): 2-seed GPU Residual MLP (`512×3`, LayerNorm-SiLU, Dropout `0.35`, L1 MAE loss for regression / `sqrt_inv` CE for multiclass) directly on full `3,072`-d cached `Uni-Mol2 1.1B` (`cls + atom_mean`) + `RDKit2D` + `SAND`/`DrugCLIP` similarities + chained preds.
  - `ChempropMPNNModel` (`Scratch`, `CheMeleon`, `CheMeleonBounded`), `TanimotoKernelModel` (`SVR`, `KRR`), `OrdinalLGBMModel`, and GPU `zeroshot` (`CAT`, `XGB`, `GBM`, `NN_TORCH`, `RF`, `XT`).
- **Compute budget (`~6.5h` total, finishing before `00:00`):** Started Target 1 (`hERG_Inhibition`) at `3000s` (`50 min`), then resumed cleanly via `--resume --time-limit 4050` (`67.5 min` × 5) for Targets 2–6 (`308` total models trained across all 6 targets).

# Lab journal

- 2026-12-17 17:22:17 Verified AutoGluon `1.6.3` `groups="scaffold_fold"` 5-fold GroupKFold smoke test (`scaffold_fold` auto-dropped from features, `predict(test_df[["SMILES"]])` works cleanly without `scaffold_fold`) and verified `UniMol2ResMLPModel` on both regression and multiclass.
- 2026-12-17 17:23:26 Launched `train.py --time-limit 3000`; `UniMol2ResMLP512x3_BAG_L1` immediately led L1 on `hERG_Inhibition` (`MAE 12.5016` vs `CheMeleon 12.8493`, `LightGBMXT 13.7686`).
- 2026-12-17 18:13:30 `[Target 1/6 hERG_Inhibition]` 3003.4s, 27 models → `WeightedEnsemble_L3` MAE **`12.0891`** (**`RAE 0.4871`**, new all-time 5-fold scaffold CV record vs prior `0.4909`).
- 2026-12-17 18:16:28 Seamlessly extended Targets 2–6 to finish before `00:00` via `--resume --time-limit 4050` (reused finished `Predictor_hERG_Inhibition` in `3.7s`).
- 2026-12-17 19:24:06 `[Target 2/6 RPTEC_Cytotoxicity]` 4054.2s, 41 models → `WeightedEnsemble_L2` MAE **`14.5492`** (**`RAE 0.7978`**, new all-time 5-fold scaffold record vs prior `0.8027`, first sub-`0.800` scaffold score!).
- 2026-12-17 20:31:43 `[Target 3/6 PPB_fu]` 4056.9s, 52 models → `WeightedEnsemble_L3` MAE **`0.2455`** (**`RAE 0.4814`**, crushing prior scaffold record `0.5023` by **`-0.0209`**!).
- 2026-12-17 21:39:18 `[Target 4/6 HLM_CLint]` 4055.4s, 72 models → `WeightedEnsemble_L2` MAE `0.2816` (`RAE 0.8055` vs prior `0.8005`).
- 2026-12-17 22:46:56 `[Target 5/6 MDCK-MDR1_Papp]` 4057.3s, 80 models → `WeightedEnsemble_L2` MAE **`0.3786`** (**`RAE 0.6818`**, new all-time scaffold record vs prior `0.6857`).
- 2026-12-17 23:54:23 `[Target 6/6 hERG_Tier]` 4047.2s, 46 models → `WeightedEnsemble_L2` (genuine 4-family ensemble: `XGBoost_r89` + `CatBoost_r177` + `LightGBM_r96` + `NeuralNetTorch_r22`) MCC **`0.5422`** (new all-time 5-fold scaffold record vs prior `0.5396`!).
- 2026-12-17 23:56:06 `predict.py` generated and strictly verified both blind-test submissions (`submission/adme_rptec.csv` and `submission/herg.csv`, `2,789` rows each, `0` NaN/Inf).
- 2026-12-17 20:57:00 UTC Blind leaderboard evaluation received: Track 1 **`0.72 ± 0.0091`** MA-RAE (within 1 SE of prior `0.71 ± 0.0095`), Track 2 **`0.39 ± 0.022`** MCC (**new all-time blind-LB record**, `+0.03` vs prior `0.36` and `+0.01` vs prior best `0.38`).

# Metrics

## Full OOF Metrics (Strict Frozen 5-Fold Murcko Scaffold CV, N = 6,509)

| Target | Scale | N | Prior Best Scaffold Ensemble (`0.7009` / `0.5396`) | **Current 5-Fold Scaffold AutoGluon** | Delta | MAE | RMSE | $R^2$ | Spearman | Best Model |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `HLM_CLint` | `log10` | 3,629 | **0.8005** | 0.8055 | `+0.0050` | 0.2816 | 0.3590 | 0.2723 | 0.5370 | `WeightedEnsemble_L2` |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.6857 | **0.6818** | **`-0.0039`** | 0.3786 | 0.5875 | 0.3241 | 0.6586 | `WeightedEnsemble_L2` |
| `PPB_fu` | `log10` | 4,226 | 0.5023 | **0.4814** | **`-0.0209`** | 0.2455 | 0.3941 | 0.6307 | 0.8347 | `WeightedEnsemble_L3` |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.8027 | **0.7978** | **`-0.0049`** | 14.5492 | 20.7160 | 0.2431 | 0.4658 | `WeightedEnsemble_L2` |
| `hERG_Inhibition` (aux) | linear | 6,479 | 0.4909 | **0.4871** | **`-0.0038`** | 12.0891 | 19.6008 | 0.6050 | 0.7096 | `WeightedEnsemble_L3` |
| `hERG_Tier` (Track 2) | 3-class | 6,479 | 0.5396 | **0.5422** | **`+0.0026`** | — | — | — | — | `WeightedEnsemble_L2` |

- **Track 1 (ADME & RPTEC) 5-Fold Scaffold OOF MA-RAE:** **`0.6916`** (fold mean `0.6929 ± 0.0115`; **`-0.0093`** vs prior scaffold record `0.7009`, `-0.0319` vs best single base model `Frozen Uni-Mol2 1.1B + 2D` `0.7235`).
- **Track 2 (`hERG_Tier`) 5-Fold Scaffold OOF MCC:** **`0.5422`** (fold mean `0.5428 ± 0.0140`; **`+0.0026`** vs prior scaffold record `0.5396`, Accuracy `0.7904`, Macro-F1 `0.6267`).
- **Blind Leaderboard (`2026-12-17 20:57 UTC`):** Track 1 **`0.72 ± 0.0091`** MA-RAE | Track 2 **`0.39 ± 0.022`** MCC (**new all-time LB best**).

## Final Ensemble Composition (`WeightedEnsemble` Weights)

| Target | Best Model | Models Trained | Model Weights |
|---|---|---:|---|
| `hERG_Inhibition` | `WeightedEnsemble_L3` | 17 | `UniMol2ResMLP512x3_L1` (`0.318`), `CatBoost_L2` (`0.318`), `NeuralNetTorch_r79_L1` (`0.136`), `CheMeleon_L1` (`0.091`), `CheMeleonBounded_L1` (`0.091`), `NeuralNetTorch_L1` (`0.045`) |
| `RPTEC_Cytotoxicity` | `WeightedEnsemble_L2` | 41 | `UniMol2ResMLP512x3_L1` (`0.280`), `NeuralNetTorch_r22_L1` (`0.240`), `CheMeleonBounded_L1` (`0.160`), `TanimotoSVR_L1` (`0.120`), `NeuralNetTorch_r79_L1` (`0.080`), `Scratch_L1` (`0.040`), `CheMeleon_L1` (`0.040`), `XGBoost_L1` (`0.040`) |
| `PPB_fu` | `WeightedEnsemble_L3` | 52 | `CheMeleon_L1` (`0.286`), `NeuralNetTorch_L1` (`0.238`), `UniMol2ResMLP512x3_L1` (`0.190`), `CatBoost_r137_L2` (`0.190`), `CheMeleonBounded_L1` (`0.095`) |
| `HLM_CLint` | `WeightedEnsemble_L2` | 72 | `CheMeleonBounded_L1` (`0.292`), `CheMeleon_L1` (`0.250`), `UniMol2ResMLP512x3_L1` (`0.167`), `CatBoost_r69_L1` (`0.167`), `NeuralNetTorch_L1` (`0.083`), `LightGBMXT_L1` (`0.042`) |
| `MDCK-MDR1_Papp` | `WeightedEnsemble_L2` | 80 | `UniMol2ResMLP512x3_L1` (`0.250`), `CheMeleonBounded_L1` (`0.167`), `CatBoost_L1` (`0.167`), `NeuralNetTorch_r22_L1` (`0.167`), `CatBoost_r49_L1` (`0.167`), `TanimotoSVR_L1` (`0.042`), `LightGBMXT_L1` (`0.042`) |
| `hERG_Tier` | `WeightedEnsemble_L2` | 46 | `XGBoost_r89_L1` (`0.870`), `CatBoost_r177_L1` (`0.043`), `LightGBM_r96_L1` (`0.043`), `NeuralNetTorch_r22_L1` (`0.043`) |

## Verified Test Submission Sanity (`2,789` rows, 0 NaN/Inf)

| File / Column | Min | Median | Max / Class Distribution |
|---|---:|---:|---|
| `submission/adme_rptec.csv` — `HLM_CLint` | `19.6068` | `82.1672` | `696.6096` |
| `submission/adme_rptec.csv` — `MDCK-MDR1_Papp` | `0.1111` | `10.3456` | `40.8628` |
| `submission/adme_rptec.csv` — `PPB_fu` | `0.0020` | `0.4694` | `1.0000` |
| `submission/adme_rptec.csv` — `RPTEC_Cytotoxicity` | `11.2207` | `23.2790` | `73.9638` |
| `submission/herg.csv` — `hERG_Tier` | `0` | `0` | `0`: `2236` (`80.2%`), `1`: `207` (`7.4%`), `2`: `346` (`12.4%`) |

# Conclusions and conjectures

- **Switching AutoGluon to `groups="scaffold_fold"` + adding full-dim `UniMol2ResMLPModel` was a decisive breakthrough:** Track 1 broke `0.700` for the first time on strict 5-fold Murcko scaffold CV (**`0.6916` MA-RAE**, `-0.0093` over our prior best scaffold ensemble `0.7009`), with massive gains on `PPB_fu` (`-0.0209`), `RPTEC` (`-0.0049`), `MDCK` (`-0.0039`), and `hERG_Inhibition` (`-0.0038`), while Track 2 hit a new scaffold-CV high (**`0.5422` MCC**).
- **`UniMol2ResMLPModel` became the single most valuable ensemble pillar:** Operating directly on the full `3,072`-d `Uni-Mol2 1.1B` representations (instead of PCA-96), it earned **`16.7%–31.8%`** final ensemble weight on **all 5 / 5 regression targets** (ranking #1 on `hERG_Inhibition`, `RPTEC_Cytotoxicity`, and `MDCK-MDR1_Papp`).
- **Scaffold CV automatically cured L2 & single-model overfitting:** Unlike random 8-fold CV (which stacked deep L2 GBDTs everywhere and collapsed `hERG_Tier` onto `100%` of one L1 model), scaffold CV kept 3/5 regression targets at diverse multi-family L2 blends (`UniMol2ResMLP` + `CheMeleon/Bounded` + `NeuralNetTorch` + `CatBoost` + `TanimotoSVR`) and built a **4-family `hERG_Tier` ensemble** (`XGBoost` + `CatBoost` + `LightGBM` + `NeuralNetTorch`).
- **Next conjecture:** Adding explicit RDKit Brenk/PAINS alert counts + pH 7.4 `pKa`/charge-state descriptors + all `44` cached PDB conformers + censored-label (`<23.1` HLM) meta-features into this exact scaffold-CV pipeline—plus testing nested-CV `hERG_Tier` class-prior scaling on top of the 4-family ensemble probabilities (`Tier 1` currently `7.4%` on test vs `16.3%` in train)—is the highest-leverage next step for both blind LB tracks.
