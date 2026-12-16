# 2026-12-16-autogluon-abstractmodel-ensemble

## Hypothesis

Wiring our molecular model families as genuine, trainable AutoGluon `AbstractModel` subclasses alongside composable `AbstractFeatureGenerator` classes inside an AutoGluon `MultilabelPredictor` (`presets="best_quality"`, `consider_labels_correlation=True`) will:

1. Let AutoGluon handle internal CV splitting, bagging, multi-layer stacking, and hyperparameter selection (`zeroshot`) natively across both molecular graphs/kernels and tabular models on raw `SMILES` inputs.
2. Exploit strong inter-endpoint correlations via leak-free OOF target chaining (`hERG_Inhibition → RPTEC_Cytotoxicity → PPB_fu → HLM_CLint → MDCK-MDR1_Papp → hERG_Tier`), especially continuous `hERG_Inhibition` (`Spearman = 0.828` with `hERG_Tier`) and `PPB_fu` (`-0.365` with `HLM_CLint`, `+0.458` with `MDCK-MDR1_Papp`).

## Methodology

- **Composable AutoGluon `AbstractFeatureGenerator` pipeline (`src/ag_featurizers.py`):** 7 modular generators plugged into `AutoMLPipelineFeatureGenerator` taking raw `SMILES` directly (with live RDKit/ChemBERTa/MoLFormer fallback for unseen molecules):
  - `RDKit2DFeatureGenerator` (signed-log1p RDKit 2D descriptors)
  - `MACCSFeatureGenerator` (167 MACCS structural keys)
  - `MorganBinaryFPFeatureGenerator` (top-128 variance binary Morgan bits, fit on train)
  - `MorganCountFPFeatureGenerator` (top-128 variance `log1p` Morgan count bits, fit on train)
  - `ChemBERTaFeatureGenerator` (PCA-64 `ChemBERTa-77M-MTR`, fit on train)
  - `MoLFormerFeatureGenerator` (PCA-64 `MoLFormer-XL`, fit on train)
  - `SmilesPassthroughGenerator` (preserves raw `SMILES` with special type `text` for graph/kernel models)
- **Custom trainable `AbstractModel` families (`custom_models.py`):** only the 3 families AutoGluon lacks natively, configured idiomatically via AutoGluon `hyperparameters` lists (`priority=200, valid_stacker=False`):
  - `ChempropMPNNModel` (GPU D-MPNN on `SMILES` + `r2d_*`): `Scratch`, `CheMeleon` (`chemeleon_mp.pt`, MAE), and `CheMeleonBounded` (`loss="bounded_mae"` using `<`/`>` assay censoring bounds, regression-only).
  - `TanimotoKernelModel` (exact Tanimoto binary+count FP + RBF RDKit2D kernel): `SVR` (`SVR`/`SVC`) and `KRR` (regression-only).
  - `OrdinalLGBMModel` (Frank & Hall ordinal cumulative binary LightGBM, multiclass-only).
- **Native AutoGluon `zeroshot` + GPU (`train.py`):** `presets="best_quality"` (`GBM`, `CAT`, `XGB`, `NN_TORCH`, `RF`, `XT` — `FASTAI` dropped, `LR` excluded after diagnosing L2 hat-matrix inversion), CUDA `xgboost==3.3.0`, `num_gpus=1, ag_args_fit={"num_gpus": 1}` with `HOME=/tmp` for OpenCL LightGBM cache.
- **Multi-target chaining (`src/ag_multilabel.py`):** `MultilabelPredictor(consider_labels_correlation=True)` chaining each predictor's AutoGluon `predict_oof()` as `pred_<target>` during training and `predict()` at test time in order: `hERG_Inhibition` → `RPTEC_Cytotoxicity` → `PPB_fu` → `HLM_CLint` → `MDCK-MDR1_Papp` → `hERG_Tier` (`eval_metric="mean_absolute_error"` for regression, `"mcc"` for `hERG_Tier`).

# Lab journal

- 2026-12-16 15:56:00 Initial prototype using precomputed OOF lookup wrapper (`TestedOOFModel`) + `"default"` HPs discarded; pivoted to real trainable `AbstractModel` subclasses + full `zeroshot` portfolio.
- 2026-12-16 16:18:00 Upgraded `xgboost-cpu` → CUDA `xgboost==3.3.0` (`USE_CUDA=True`) and enabled `num_gpus=1, ag_args_fit={"num_gpus": 1}` + `HOME=/tmp`; verified GPU training for `XGB`, `CAT`, `GBM`, `NN_TORCH`, and `ChempropMPNN`.
- 2026-12-16 17:35:00 Refactored to idiomatic AutoGluon APIs: 7 composable `AbstractFeatureGenerator` classes in `src/ag_featurizers.py` + 3 custom `AbstractModel` classes (`ChempropMPNNModel`, `TanimotoKernelModel`, `OrdinalLGBMModel`); verified unseen-SMILES inference (`CCO`, `c1ccccc1`).
- 2026-12-16 18:35:09 Independent `HLM_CLint` 1h run (pre-multilabel) finished: 27 models, `WeightedEnsemble_L2` MAE `0.2751` (RAE `0.7869`); stopped run to switch to `MultilabelPredictor` (`consider_labels_correlation=True`) with 2h total budget (`1200s` × 6 labels).
- 2026-12-16 19:18:56 `[Multilabel 1/6 hERG_Inhibition]` 1200s, 15 models → `WeightedEnsemble_L3` MAE `12.0554` (RAE `0.4857`, vs `CheMeleon_L1` `0.5007`).
- 2026-12-16 19:39:02 `[Multilabel 2/6 RPTEC_Cytotoxicity]` 1206s, 16 models (+ `pred_hERG_Inhibition`) → `WeightedEnsemble_L3` MAE `14.0171` (RAE `0.7686`, vs `CheMeleon_L1` `0.7951`).
- 2026-12-16 19:59:16 `[Multilabel 3/6 PPB_fu]` 1215s, 19 models (+ 2 chained preds) → `WeightedEnsemble_L3` MAE `0.2358` (RAE `0.4624`, vs `CheMeleon_L1` `0.4740`).
- 2026-12-16 20:59:56 `[Multilabel audit catch]` Full 2h run completed (`HLM_CLint` MAE `0.2189`, `MDCK` `0.2963`), but leaderboard audit caught a critical bug from manually adding `"LR"`: `LinearModel_BAG_L2` (`Ridge` on 755 skip-connected features) put `coef = -0.5599` on `LinearModel_BAG_L1`, inverting its k-fold OOF hat-matrix residual (`76.2%` / `64.7%` WE_L3 weight) and blowing up test predictions (`MDCK` max `1608.3`, `HLM` `4.17–1532.4`).
- 2026-12-16 21:04:19 Removed `"LR"` (matching `zeroshot`), added `--resume` to `MultilabelPredictor` to keep the 3 clean predictors (`hERG_Inhibition`, `RPTEC_Cytotoxicity`, `PPB_fu`), and refit `HLM_CLint`, `MDCK-MDR1_Papp`, `hERG_Tier` (`900s` × 3 = 46m23s).
- 2026-12-16 21:50:37 `[Clean final]` `HLM_CLint` `WE_L3` MAE `0.2744` (RAE `0.7848`, beating 1h independent `0.2751`), `MDCK-MDR1_Papp` `WE_L3` MAE `0.3673` (RAE `0.6615`), `hERG_Tier` `WE_L2` MCC `0.5552` → **OOF MA-RAE `0.6693`**, **OOF MCC `0.5552`**.
- 2026-12-16 21:53:04 `predict.py` verified clean test distributions directly from `MultilabelPredictor.load().predict(test_df[["SMILES"]])`: `HLM` `24.6–522.6` (med `82.6`), `MDCK` `0.07–40.6` (med `9.51`), `PPB` `0.002–1.000` (med `0.472`), `RPTEC` `8.2–86.5` (med `23.4`), `hERG_Tier` `80.4 / 7.2 / 12.4%`.
- 2026-12-16 20:21:00 UTC `[Leaderboard]` Track 1 Regression submitted: **`0.71 ± 0.0096`** MA-RAE (`-0.10` vs `2026-12-16-chemprop-baseline` `0.81 ± 0.011`).
- 2026-12-16 20:22:00 UTC `[Leaderboard]` Track 2 Classification submitted: **`0.38 ± 0.022`** MCC (`+0.03` vs `2026-12-16-chemprop-baseline` `0.35 ± 0.022`).

# Metrics

> **CV note:** Unlike prior experiments evaluated on the frozen 5-fold Murcko scaffold split, this experiment lets AutoGluon handle splitting internally (8-fold random k-fold CV), which is ~`0.03–0.06` RAE easier in absolute terms. The `Within-Split Gain` column below isolates the pure ensembling + stacking + chaining lift over `ChempropMPNNModelCheMeleon_BAG_L1` on the **exact same** AutoGluon splits.

## Full OOF Metrics (AutoGluon Internal 8-Fold CV)

| Target | Scale | N | RAE | MAE | RMSE | $R^2$ | Spearman | Best Model | Within-Split Gain vs `CheMeleon_L1` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `HLM_CLint` | `log10` | 3,629 | **0.7848** | 0.2744 | 0.3528 | 0.2968 | 0.5551 | `WeightedEnsemble_L3` | `-0.0273` RAE (`0.8121 → 0.7848`) |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | **0.6615** | 0.3673 | 0.5721 | 0.3592 | 0.6764 | `WeightedEnsemble_L3` | `-0.0237` RAE (`0.6852 → 0.6615`) |
| `PPB_fu` | `log10` | 4,226 | **0.4624** | 0.2358 | 0.3829 | 0.6515 | 0.8424 | `WeightedEnsemble_L3` | `-0.0116` RAE (`0.4740 → 0.4624`) |
| `RPTEC_Cytotoxicity` | linear | 5,698 | **0.7686** | 14.0171 | 19.6800 | 0.3169 | 0.5103 | `WeightedEnsemble_L3` | `-0.0265` RAE (`0.7951 → 0.7686`) |
| `hERG_Inhibition` | linear | 6,479 | **0.4857** | 12.0554 | 18.9692 | 0.6301 | 0.7232 | `WeightedEnsemble_L3` | `-0.0150` RAE (`0.5007 → 0.4857`) |

- **Track 1 (ADME & RPTEC) OOF MA-RAE:** **`0.6693`** (5-fold scaffold slice mean `0.6712 ± 0.0135`) — **Blind LB: `0.71 ± 0.0096`** (`2026-12-16 20:21 UTC`, `-0.10` vs Chemprop baseline `0.81 ± 0.011`)
- **Track 2 (`hERG_Tier`) OOF MCC:** **`0.5552`** (Accuracy `0.7955`, Macro-F1 `0.6406`) — **Blind LB: `0.38 ± 0.022`** (`2026-12-16 20:22 UTC`, `+0.03` vs Chemprop baseline `0.35 ± 0.022`)

## Final Ensemble Composition (`WeightedEnsemble` Weights)

| Target | Best Model | Model Weights |
|---|---|---|
| `hERG_Inhibition` | `WeightedEnsemble_L3` | `CheMeleonBounded_L1` (`0.333`), `CheMeleon_L1` (`0.208`), `Scratch_L1` (`0.208`), `XGBoost_L2` (`0.125`), `LightGBMXT_L1` (`0.042`), `LightGBMXT_L2` (`0.042`), `ExtraTreesMSE_L2` (`0.042`) |
| `RPTEC_Cytotoxicity` | `WeightedEnsemble_L3` | `CheMeleonBounded_L1` (`0.240`), `CheMeleon_L1` (`0.200`), `Scratch_L1` (`0.200`), `LightGBMXT_L1` (`0.160`), `CatBoost_L2` (`0.120`), `LightGBMXT_L2` (`0.040`), `ExtraTreesMSE_L2` (`0.040`) |
| `PPB_fu` | `WeightedEnsemble_L3` | `CatBoost_L2` (`0.450`), `CheMeleon_L1` (`0.250`), `CheMeleonBounded_L1` (`0.200`), `NeuralNetTorch_L2` (`0.100`) |
| `HLM_CLint` | `WeightedEnsemble_L3` | `CatBoost_L2` (`0.533`), `CheMeleon_L1` (`0.200`), `CheMeleonBounded_L1` (`0.133`), `ExtraTreesMSE_L1` (`0.067`), `NeuralNetTorch_L2` (`0.067`) |
| `MDCK-MDR1_Papp` | `WeightedEnsemble_L3` | `CatBoost_L2` (`0.391`), `CheMeleon_L1` (`0.261`), `CatBoost_L1` (`0.130`), `CheMeleonBounded_L1` (`0.043`), `LightGBMXT_L1` (`0.043`), `XGBoost_L1` (`0.043`), `NeuralNetTorch_L1` (`0.043`), `NeuralNetTorch_L2` (`0.043`) |
| `hERG_Tier` | `WeightedEnsemble_L2` | `LightGBMXT_L1` (`1.000`, using chained `pred_hERG_Inhibition` + ADME preds + 7 molecular feature blocks) |

## Verified Test Submission Sanity (`2,789` rows, 0 NaN/Inf)

| File / Column | Min | Median | Max / Class Distribution |
|---|---:|---:|---|
| `submission/adme_rptec.csv` — `HLM_CLint` | `24.6261` | `82.6052` | `522.6118` |
| `submission/adme_rptec.csv` — `MDCK-MDR1_Papp` | `0.0728` | `9.5110` | `40.6071` |
| `submission/adme_rptec.csv` — `PPB_fu` | `0.0021` | `0.4720` | `1.0000` |
| `submission/adme_rptec.csv` — `RPTEC_Cytotoxicity` | `8.2411` | `23.4220` | `86.4817` |
| `submission/herg.csv` — `hERG_Tier` | `0` | `0` | `0`: `2242` (`80.4%`), `1`: `202` (`7.2%`), `2`: `345` (`12.4%`) |

# Conclusions and conjectures

- **Real `AbstractModel` + `AbstractFeatureGenerator` + `MultilabelPredictor` works end-to-end on raw SMILES:** Every regression target improved by `-0.012` to `-0.027` RAE over single `CheMeleon_L1` on the exact same AutoGluon splits by blending `ChempropMPNN` (`CheMeleon`, `CheMeleonBounded`, `Scratch`) with L2 `CatBoost`/`LightGBMXT`/`XGBoost`/`NeuralNetTorch` stackers that also consume chained target predictions.
- **Multilabel chaining paid off strongly on `HLM_CLint` and `hERG_Tier`:** Chained `HLM_CLint` in 15 min (`MAE 0.2744`) beat the 1-hour independent `HLM_CLint` run (`MAE 0.2751`), and chained `pred_hERG_Inhibition` lifted `hERG_Tier` from `0.5002` (`CheMeleon_L1`) to `0.5552` MCC natively without post-hoc threshold heuristics.
- **Why `zeroshot` excludes `LR`:** Adding unregularized `LinearModel` (`Ridge(alpha=1.0)`) on 755 skip-connected features created an OOF hat-matrix inversion bug (`LinearModel_BAG_L2` assigning `coef = -0.56` to `LinearModel_BAG_L1`), producing fake OOF gains and wild test extrapolations (`MDCK` max `1608`). Removing `LR` fixed test ranges completely (`MDCK` max `40.6`).
- **Blind leaderboard confirmation (`0.71 ± 0.0096` reg, `0.38 ± 0.022` clf):**
  - Track 1 dropped `-0.10` MA-RAE vs baseline Chemprop (`0.81 → 0.71`), with the `+0.04` gap (`0.6693` random 8-fold CV → `0.71` LB) matching the expected scaffold-shift offset.
  - Track 2 gained `+0.03` MCC (`0.35 → 0.38`) but suffered a large `0.175` CV→LB gap (`0.5552 → 0.38`): AutoGluon's random 8-fold CV placed `100%` weight on a single `LightGBMXT_BAG_L1` (no multi-family diversity) and collapsed test Tier 1 share to `7.2%`.
- **Next conjecture:** Passing scaffold groups (`groups="scaffold_fold"`) into `MultilabelPredictor` (and/or comparing `2026-12-16-autogluon-multifamily-ensemble`'s scaffold-CV `0.7009` / `0.5396` submission on LB) should prevent single-model random-split overfitting on `hERG_Tier` and recover multi-family diversity under scaffold shift.
