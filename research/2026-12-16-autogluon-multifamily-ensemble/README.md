# 2026-12-16-autogluon-multifamily-ensemble

## Hypothesis

Combining native AutoGluon Tabular models (`LightGBM L1/XT`, `CatBoost MAE`, `XGBoost L1`, `NeuralNetTorch` GPU, `ExtraTrees`, `RandomForest`, `LinearModel`) trained on dense molecular representations with all 6 previously tested orthogonal model families (`CheMeleon + MAE + RDKit2D`, `Pretrained ChemBERTa-2 + MoLFormer-XL`, `GBDT FP+RDKit2D`, `Tanimoto+RBF SVR/KRR/Huber/Ridge`, `Calibrated Censored Bounded-MAE`, and `hERG Multi-Strategy`) inside AutoGluon's scaffold-grouped (`groups="fold_id"`) bagging, stacking, and `WeightedEnsemble` framework will outperform every individual model family on both Track 1 (`MA-RAE < 0.7356`) and Track 2 (`MCC > 0.5371`) with zero scaffold leakage.

## Methodology

- **Validation & Zero-Leakage Protocol:** Frozen non-overlapping 5-fold Bemis-Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`, 6,509 compounds). Every AutoGluon `TabularPredictor` receives `groups="fold_id"` with `num_bag_folds=5` (`GroupKFold` on exact scaffold folds), ensuring fold `k` OOF predictions come strictly from models trained on `fold != k`. To eliminate any `WeightedEnsemble` optimism, all meta-ensemble headline scores are additionally evaluated via **strictly nested outer 5-fold CV** (`nested_l1_blend` for Track 1; `nested_mcc_mult` / `nested_mcc_thresh` for Track 2).
- **Assembled Tested Base Models (`assemble_base_preds.py`):** 94 strictly aligned OOF (`6,509`) and test (`2,789`) columns in exact `log10` (for `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`) and linear units across all 6 completed experiments: `chemeleon` (5), `embeddings` (`mlp/lgbm/linear/blend/mc`, 23), `gbdt` (`lgb/cb` reg+cls, 16), `tanimoto` (`svr/krr/huber/ridge/svc/logreg`, 26), `censored` (calibrated + raw latent, 9), and `herg_opt` (`cp_mc/lgb_mc/cb_mc/ord/reg`, 15).
- **Stage 1 — Native AutoGluon (`r01`):** Trained 8 native AutoGluon model families (`LightGBML1`, `LightGBML1XT`, `CatBoost MAE`, `XGBoost L1`, `NeuralNetTorch` on RTX 4090 GPU, `ExtraTrees`, `RandomForest`, `LinearModel`) on 506 compact molecular features (`211` `signed_log1p` RDKit 2D + `167` MACCS + `64` PCA ChemBERTa-77M-MTR + `64` PCA MoLFormer-XL; 240s/target, `feature_fraction/colsample/rsm=0.30–0.35`, `ag_args_fit={"num_gpus": 0}` on GBDTs to avoid OpenCL overhead and `num_gpus: 1` on `NN_TORCH`).
- **Stage 2 — 10-Round AutoGluon Meta-Ensemble HPO (`train.py`, `r01–r10`):** Systematic ablations over tested-only vs tested+native meta-features, cross-endpoint multitask features, per-endpoint uncertainty/disagreement stats, top-25 RDKit2D physchem context, regularized small-N hyperparameters, 2-layer AutoGluon stacking (`num_stack_levels=1`), hybrid nested-CV L1 simplex blending (`r09`), and dedicated Track 2 AutoGluon multiclass stacking + regression probability fusion (`r10`).
- **Inference (`predict.py`):** Exports inverse-transformed linear predictions and integer `hERG_Tier` labels via `src.submission.save_and_verify_submissions()`.

# Lab journal

- 2026-12-16 14:11:31 Seeded experiment; installed `autogluon.tabular[lightgbm,catboost,xgboost]` (`1.6.3`) and verified `groups="fold_id"` 5-fold scaffold bagging.
- 2026-12-16 14:19:21 [Prep] Assembled & verified 94 aligned OOF+test columns across all 6 completed experiments in 18s (bit-exact OOF MA-RAE check: CheMeleon `0.7356`, Embeddings `0.7458`, GBDT-LGB `0.7547`, Tanimoto-SVR `0.7607`, Censored `0.7696`).
- 2026-12-16 14:28:57 [Setup Fix] First Stage 1 attempt on 1,530 dense features hit 150s timeout after 2 LightGBMs; compressed embeddings via PCA-64 (`506` features), added `feature_fraction/colsample/rsm=0.3–0.35`, and pinned GBDTs to CPU (`num_gpus=0`) + `NN_TORCH` to GPU (`num_gpus=1`) so all 8 native families complete cleanly on every endpoint.
- 2026-12-16 14:40:04 [AG r01 Native Standalone] 506 mol feats (`XGB/CAT/GBM/NN/XT/RF/LR`, 5-fold scaffold bag, 667s) → OOF MA-RAE **0.7288** (new single-exp record!) | HLM 0.8296, MDCK 0.7194, PPB 0.5534, RPTEC 0.8128, hERG_Inh 0.5247 | hERG MCC 0.5060.
- 2026-12-16 14:41:39 [AG r02] Tested-only same-target meta (L1 bag, 94s) → Nested OOF MA-RAE **0.7025** (-0.0263, new best; AG-WE 0.7016) | HLM 0.8053, MDCK 0.6937, PPB 0.5049, RPTEC 0.8061, hERG_Inh 0.4934.
- 2026-12-16 14:43:23 [AG r03] Tested + Native AG same-target meta (L1 bag, 104s) → Nested OOF MA-RAE 0.7026 (+0.0001; AG-WE 0.7012) | HLM 0.8062, MDCK 0.6963, PPB **0.5023**, RPTEC 0.8055, hERG_Inh 0.4929.
- 2026-12-16 14:47:33 [AG r04] Tested + Native AG cross-endpoint meta (L1 bag, 250s) → Nested OOF MA-RAE 0.7068 (+0.0043; AG-WE 0.7043) | HLM 0.8114, MDCK 0.6939, PPB 0.5108, RPTEC 0.8110, hERG_Inh 0.4927.
- 2026-12-16 14:52:15 [AG r05] Cross-endpoint + uncertainty/disagreement stats (282s) → Nested OOF MA-RAE 0.7045 (+0.0020; AG-WE 0.7028) | HLM 0.8098, MDCK **0.6857**, PPB 0.5118, RPTEC 0.8105, hERG_Inh **0.4909**.
- 2026-12-16 14:57:12 [AG r06] Cross-endpoint + stats + top-25 RDKit2D context (297s) → Nested OOF MA-RAE 0.7072 (+0.0047; AG-WE 0.7057) | HLM 0.8111, MDCK 0.6942, PPB 0.5120, RPTEC 0.8114, hERG_Inh 0.4927.
- 2026-12-16 14:58:44 [AG r07] Regularized small-N AG zoo on `r02` feats (L1 bag, 92s) → Nested OOF MA-RAE 0.7046 (+0.0021; AG-WE 0.7032) | HLM 0.8097, MDCK 0.6896, PPB 0.5116, RPTEC 0.8073, hERG_Inh 0.4948.
- 2026-12-16 15:02:56 [AG r08] 2-layer AG stacking (`num_stack_levels=1`) on `r02` feats (251s) → Nested OOF MA-RAE **0.7021** (-0.0004, new best; AG-WE 0.7000) | HLM 0.8013, MDCK 0.6910, PPB 0.5122, RPTEC 0.8038, hERG_Inh 0.4952.
- 2026-12-16 15:02:58 [AG r09 Hybrid Base + AG Stackers] Nested-CV L1 simplex over Tested + Native AG + `r07/r08` AG stackers → Nested OOF MA-RAE **0.7009** (-0.0012, new overall best!) | HLM **0.8005**, MDCK 0.6908, PPB 0.5110, RPTEC **0.8014**, hERG_Inh 0.4940.
- 2026-12-16 15:04:06 [AG r10 Track 2 hERG Meta] AutoGluon multiclass (`GBM/CAT/XGB/NN/XT/LR`) + calibrated ensemble `hERG_Inhibition` regression probs (67s) → winner `ag_herg_plus_ens_reg_blend`: OOF MCC **0.5396** (new overall best!), Macro-F1 **0.6403**, Acc **78.28%** (test mix `72.1% / 13.3% / 14.7%`).
- 2026-12-16 15:04:30 [Submission] Exported and strictly verified `submission/adme_rptec.csv` and `submission/herg.csv` via `predict.py` (2,789 rows each, 0 NaN/Inf, strictly `> 0` log10 targets, realistic medians matching train).

# Metrics

## 1. Track 1 HPO & Meta-Ensemble Progression (Frozen 5-Fold Scaffold CV, N = 6,509)

| Round | Description | Nested OOF MA-RAE (↓) | AG-WE OOF MA-RAE | `HLM` RAE | `MDCK` RAE | `PPB` RAE | `RPTEC` RAE | `hERG_Inh` RAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r01` | Native AutoGluon standalone (506 mol feats, 8 families) | 0.7288 | 0.7288 | 0.8296 | 0.7194 | 0.5534 | 0.8128 | 0.5247 |
| `r02` | AG Meta — tested-only same-target (L1 bag) | 0.7025 | 0.7016 | 0.8053 | 0.6937 | 0.5049 | 0.8061 | 0.4934 |
| `r03` | AG Meta — tested + Native AG same-target (L1 bag) | 0.7026 | 0.7012 | 0.8062 | 0.6963 | **0.5023** | 0.8055 | 0.4929 |
| `r04` | AG Meta — cross-endpoint multitask features | 0.7068 | 0.7043 | 0.8114 | 0.6939 | 0.5108 | 0.8110 | 0.4927 |
| `r05` | AG Meta — cross-endpoint + disagreement/uncertainty stats | 0.7045 | 0.7028 | 0.8098 | **0.6857** | 0.5118 | 0.8105 | **0.4909** |
| `r06` | AG Meta — cross-endpoint + stats + top-25 RDKit2D context | 0.7072 | 0.7057 | 0.8111 | 0.6942 | 0.5120 | 0.8114 | 0.4927 |
| `r07` | AG Meta — regularized small-N zoo (`r02` feats, L1 bag) | 0.7046 | 0.7032 | 0.8097 | 0.6896 | 0.5116 | 0.8073 | 0.4948 |
| `r08` | AG Meta — 2-layer stacking (`num_stack_levels=1`, `r02` feats) | 0.7021 | **0.7000** | 0.8013 | 0.6910 | 0.5122 | 0.8038 | 0.4952 |
| **`r09`** | **Hybrid Nested-CV L1 Simplex (Tested + Native AG + `r07/r08` Stackers)** | **0.7009** | — | **0.8005** | 0.6908 | 0.5110 | **0.8014** | 0.4940 |

## 2. Track 2 (`hERG_Tier`) AutoGluon Meta-Ensemble Comparison (`herg_strategy_comparison.csv`)

| Strategy | OOF MCC (↑) | Macro-F1 | Accuracy | OOF Mix `0/1/2` (%) | Test Mix `0/1/2` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ag_herg_plus_ens_reg_blend` (tuned `m1=1.55, m2=1.85`)** | **0.5396** | 0.6403 | 0.7828 | 72.7 / 9.7 / 17.7 | **72.1 / 13.3 / 14.7** |
| `ag_herg_WE` (tuned multipliers) | 0.5330 | **0.6541** | 0.7736 | 69.1 / 14.1 / 16.8 | 65.1 / 22.6 / 12.3 |
| `ens_herg_reg_nested_thresh` (regression thresholds only) | 0.5327 | 0.6401 | 0.7813 | 73.5 / 10.1 / 16.4 | 72.8 / 13.7 / 13.4 |
| `ag_herg_WE_raw` (uncalibrated argmax) | 0.5300 | 0.6100 | **0.7848** | 77.9 / 5.6 / 16.5 | 79.1 / 8.0 / 12.8 |

*Nested-CV NLL blend weights for Track 2 winner: `LightGBMXT_BAG_L1 57.9%`, `CatBoost_BAG_L1 14.2%`, `NeuralNetTorch_BAG_L1 13.5%`, `ens_reg_probs 8.3%`, `LinearModel_BAG_L1 5.9%`.*

## 3. Final Selected Ensemble Full OOF Metrics (`metrics.csv`)

| Target | Scale | N | RAE | MAE | RMSE | R² | Spearman ρ | MCC | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HLM_CLint` | log10 | 3,629 | **0.8005** | 0.2798 | 0.3571 | 0.2798 | 0.5384 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 1,961 | **0.6908** | 0.3836 | 0.5850 | 0.3300 | 0.6450 | — | — | — |
| `PPB_fu` | log10 | 4,226 | **0.5110** | 0.2606 | 0.4125 | 0.5955 | 0.8167 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 5,698 | **0.8014** | 14.6142 | 20.8820 | 0.2309 | 0.4596 | — | — | — |
| `hERG_Inhibition` *(aux)* | linear | 6,479 | **0.4940** | 12.2602 | 19.9599 | 0.5904 | 0.7004 | — | — | — |
| `hERG_Tier` | 3-class | 6,479 | — | — | — | — | — | **0.5396** | 0.7828 | 0.6403 |

- **Track 1 (ADME & RPTEC) Full OOF MA-RAE:** **`0.7009`** (fold mean `0.7022 ± 0.0134`; `-0.0961` vs `0.7970` Chemprop baseline, `-0.0347` vs best single model CheMeleon `0.7356`, `-0.0114` vs 5-family linear blend `0.7123`).
- **Track 2 (`hERG_Tier`) Full OOF MCC:** **`0.5396`** (fold mean `0.5403 ± 0.0188`; `+0.0787` vs `0.4609` baseline, `+0.0025` vs dedicated `hERG MCC` fusion `0.5371`).

# Conclusions and conjectures

1. **Native AutoGluon on compact molecular features is remarkably strong (`r01`: `0.7288`):** Compressing ChemBERTa-2 and MoLFormer-XL via PCA-64 alongside RDKit2D + MACCS (`506` features) allowed all 8 native AutoGluon families to finish cleanly, with AutoGluon's `NeuralNetTorch` + `LightGBML1XT` + `CatBoost` + `XGBoost` setting a new single-experiment Track 1 record (`0.7288`, beating CheMeleon `0.7356` on `HLM_CLint`, `RPTEC_Cytotoxicity`, and `hERG_Inhibition`).
2. **Nonlinear AutoGluon stacking beats linear blending by `-0.0114` MA-RAE:** Compared to the best linear 5-family simplex blend (`0.7123`), AutoGluon's scaffold-grouped meta-stacking dropped nested-CV MA-RAE to `0.7021` (`r08`, 2-layer stack) and **`0.7009`** (`r09`, hybrid L1 simplex combining AutoGluon L2 stackers with direct CheMeleon and Native AutoGluon `NeuralNetTorch` residual anchors).
3. **Feature parsimony matters for meta-learning (`r02/r03` vs `r04–r06`):** Same-target meta-features (`r02: 0.7025`, `r03: 0.7026`) outperformed bloated 130+ column cross-endpoint + physchem tables overall (`0.7045–0.7072`), **except** on the lowest-N endpoint `MDCK-MDR1_Papp`, where cross-endpoint + model-disagreement stats (`r05`) reached **`0.6857`**—suggesting per-endpoint meta-feature selection could push overall MA-RAE below `0.695` in a future iteration.
4. **Track 2 (`hERG_Tier`) reaches `0.5396` MCC with natural class balance:** Blending AutoGluon's regularized multiclass stackers (`LightGBMXT`, `CatBoost`, `NeuralNetTorch`, `LinearModel`) with nested-CV calibrated probabilities from our `0.4940`-RAE `hERG_Inhibition` regression ensemble reached **`0.5396` MCC** while naturally preserving a realistic test tier mix (`72.1% / 13.3% / 14.7%` vs training prior `67.3% / 16.3% / 16.4%`)—unconstrained and `min_t1 >= 8%` solutions converged identically.
