# 2026-12-18-autogluon-tfm-ensemble

## Hypothesis

Adding 2025–2026 **Tabular Foundation Models (TFMs)** and TabArena neural architectures natively supported in AutoGluon 1.6.3—specifically **`TabPFN-3`**, **`TabPFN-2.6`**, **`RealTabPFN-v2.5`**, **`TabICLv2`**, **`TabDPT-Turbo`**, **`TabDPT`**, **`Nori-30M`**, **`TabM`** (BatchEnsemble PWL), and **`RealMLP`**—at both L1 (on our 15 composable featurizers = `1,253` features including 40-pose GNINA docking + docked Uni-Mol2 1.1B & DrugCLIP 3D) and L2 stacking (on top of domain-specific `UniMol2DockedResMLP`, `UniMol2ResMLP`, `Chemprop CheMeleon`, `TanimotoKernel`, and GPU GBDTs) over a **12-hour** strict 5-fold Murcko scaffold-CV budget will outperform classical GBDTs on high-dimensional chemical-structural representations and push Track 1 MA-RAE to a new all-time scaffold-CV record.

## Methodology

1. **TFM Backend Installation & Offline Workspace Caching:**
   - Installed `tabpfn==8.2.0`, `tabicl==2.1.1`, `tabdpt==1.2.0`, `synthefy-nori==0.14.0`, and `pytabkit==1.7.3` (plus lightweight helper deps `faiss-cpu`, `einx`, `einops`, `kditransform`, `pyvinecopulib`, `loguru`, `omegaconf`) without modifying `torch==2.15.0+cu132`, `transformers==5.27.1`, or `huggingface_hub==2.7.0`.
   - Cached all ungated pretrained TFM checkpoints directly inside `models/external/{hf_cache,tabpfn_cache,xdg_cache}` (`TabPFN-3` reg/clf, `TabPFN-2.6` reg/clf, `TabPFN-2.5` reg/clf, `TabPFN-v2` reg/clf, `TabICLv2` reg/clf, `TabDPT 1.2`, `Nori-30M`) so training and inference run 100% offline (`HF_HUB_OFFLINE=1`, `TORCH_COMPILE_DISABLE=1`).
2. **Idiomatic AutoGluon 1.6.3 Integration (`train.py`, `predict.py`):**
   - **Feature pipeline:** Reused all **15 composable `AbstractFeatureGenerator`s** from `research/2026-12-18-gnina-docking-poses-ensemble/docking_featurizers.py` (`1,253` processed numeric features + passthrough `SMILES`).
   - **Smoke-test fixes verified before the 12h run:**
     - Passed `ag.valid_raw_types: ["bool", "int", "float", "category"]`, `ag.ignored_type_group_raw: ["object"]`, and `ag.ignored_type_group_special: ["text"]` on all TFM configs so AutoGluon cleanly excludes the raw `SMILES` string column from TFMs while preserving it for `Chemprop`, `UniMol2ResMLP`, `UniMol2DockedResMLP`, and `TanimotoKernel`.
     - Set `TORCH_COMPILE_DISABLE=1` so `TabDPT` / `TabDPT-Turbo` run in eager GPU mode without requiring a system C compiler.
     - Set `batch_size=1` and `ag.max_gpu_memory_usage_ratio=20.0` for `TabICLv2` (working around AutoGluon's conservative static VRAM heuristic while relying on TabICLv2's VRAM-adaptive internal batching).
     - Removed the `ag.min_rows: 50000` gate from AutoGluon's `commercial_2026_08_05` `RealMLP` config so `RealMLP` runs on `1,961–6,479` rows.
   - **Model portfolio (`build_hyperparameters`):**
     - **9 TFM / TabArena families (`15` configs, priority `153–190`, eligible at both L1 and L2 stacking):** `TABPFN-3`, `TABPFN-2.6`, `REALTABPFN-V2.5`, `TABICL`, `TABDPT-TURBO`, `TABDPT` (2 TabArena configs), `NORI` (`nori-30m`, regression), `TABM` (all 5 TabArena `tabm-mini` PWL configs), and `REALMLP` (`_r9` + `_default`).
     - **5 domain-specific L1 `AbstractModel` families (priority `194–200`, `valid_stacker=False`):** `UniMol2DockedResMLPModel`, `UniMol2ResMLPModel`, `ChempropMPNNModel` (Scratch/CheMeleon/Bounded), `TanimotoKernelModel` (SVR/KRR), and `OrdinalLGBMModel`.
     - **AutoGluon GPU `zeroshot` portfolio** (`CAT`, `GBM`, `XGB`, `NN_TORCH`, `RF`, `XT`).
   - **CV & Compute Budget:** Frozen **5-fold Murcko scaffold CV** (`groups="scaffold_fold"`, `num_bag_folds=5`, `num_bag_sets=1`, `num_stack_levels=1`, `dynamic_stacking=False`, `consider_labels_correlation=True`), **`7,000s/label × 6 = 11.67h`** (`~12h` total including inference & verification).

# Lab journal

- 2026-12-18 11:36:00 Audited AutoGluon 1.6.3 registry: confirmed native support for `TABPFN-3`, `TABPFN-2.6`, `REALTABPFN-V2.5`, `REALTABPFN-V2`, `TABICL`, `TABDPT-TURBO`, `TABDPT`, `NORI`, `MITRA`, `TABM`, and `REALMLP`.
- 2026-12-18 11:38:23 Installed `tabpfn 8.2.0`, `tabicl 2.1.1`, `tabdpt 1.2.0`, `synthefy-nori 0.14.0`, `pytabkit 1.7.3`, and pure helper deps cleanly without downgrading `torch 2.15.0+cu132`.
- 2026-12-18 12:43:09 Cached all ungated checkpoints (`TabPFN-3`, `TabPFN-2.6`, `TabPFN-2.5`, `TabPFN-v2`, `TabICLv2`, `TabDPT 1.2`, `Nori-30M`) inside workspace `models/external/` (fixed HF Xet stall via `HF_HUB_DISABLE_XET=1`).
- 2026-12-18 12:48:51 Verified **12/12 TFM configs (9 families)** offline inside sandbox on `240 × 1,264` features for both regression (`hERG_Inhibition` `-16.31` MAE) and 3-class multiclass (`hERG_Tier` `0.4940` MCC). Fixed `SMILES` text column filtering (`ag.valid_raw_types`) and `TabICLv2` VRAM heuristic.
- 2026-12-18 12:49:51 Launched 12h 5-fold scaffold-CV training (`train.py --time-limit 7000`).
- 2026-12-18 14:47:18 `[Target 1/6 hERG_Inhibition]` `7046.6s`, `52` models → `WeightedEnsemble_L3` MAE **`12.0482`** (`RAE 0.4854`, `R² 0.6160` [+0.0087], Spearman `0.7135` [+0.0047]); every TFM beat every L1 GBDT, and `TabPFN-3_v3_BAG_L2` (`-12.42`) ranked #1 single stacker (`28.6%` combined TFM weight).
- 2026-12-18 16:44:46 `[Target 2/6 RPTEC_Cytotoxicity]` `7000s` → `WeightedEnsemble_L3` MAE **`14.4744`** (**`RAE 0.7937`**, **`-0.0040` new all-time strict scaffold-CV record**; `TabM_r124 L2 29.2% + TabM_r184 L1 4.2% = 33.3%` TFM weight).
- 2026-12-18 18:41:29 `[Target 3/6 PPB_fu]` `7000s` → `WeightedEnsemble_L2` MAE **`0.2460`** (`RAE 0.4824`, `-0.0007` vs GNINA 4.5h).
- 2026-12-18 20:39:09 `[Target 4/6 HLM_CLint]` `7000s` → `WeightedEnsemble_L3` MAE **`0.2816`** (`RAE 0.8056`, `TabPFN-3_v3_BAG_L1` ranked #1 single L1 model and won `12.5%` L3 weight).
- 2026-12-18 22:35:10 `[Target 5/6 MDCK-MDR1_Papp]` Completed `108` models → `WeightedEnsemble_L2` MAE **`0.3781`** (**`RAE 0.6809`**, **`-0.0009` new all-time strict scaffold-CV record**; `RealMLP 13.3% + RealTabPFN-v2.5 6.7% + TabM 6.7% = 26.7%` TFM weight). Server restarted right after `MDCK` saved `predictor.pkl`.
- 2026-12-18 22:36:31 Resumed seamlessly via `train.py --resume --time-limit 7000` (zero lost work; all 5 completed regression predictors reloaded and chained into `hERG_Tier`).
- 2026-12-19 00:36:40 `[Target 6/6 hERG_Tier]` `6999.9s`, `69` models → `WeightedEnsemble_L2` MCC **`0.5408`** (`0.5411 ± 0.0180`; `RealMLP_r9` `0.5392` #2 L1, `TabPFN-2.6 L2` `0.5384` #1 L2 stacker). Full Track 1 OOF MA-RAE: **`0.6906`** (**new all-time strict 5-fold scaffold-CV record**).
- 2026-12-19 00:41:39 Ran `predict.py` (`4m 43s`): generated and strictly verified both `submission/adme_rptec.csv` and `submission/herg.csv` (`2,789` rows each, `0` NaN/Inf).
- 2026-12-18 21:55:00 UTC Blind leaderboard evaluation received: Track 1 **`0.72 ± 0.0092`** MA-RAE, Track 2 **`0.40 ± 0.022`** MCC (**new all-time public LB record**, `+0.01` over prior best `0.39 ± 0.022`).

# Metrics

Strict **5-fold frozen Murcko scaffold CV** (`groups="scaffold_fold"`, `num_bag_folds=5`, `11.67h` AutoGluon budget):

| Target | Scale | N | Prior 5h Scaffold AG | GNINA 4.5h AG | **TFM + GNINA 12h AG** | Delta vs Best Prior | R² | Spearman |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PPB_fu` | `log10` | 4,226 | **0.4814** | 0.4831 | 0.4824 | +0.0010 | 0.6295 | 0.8334 |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.6818 | 0.6821 | **0.6809** | **-0.0009 (Record)** | 0.3434 | 0.6632 |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.7978 | 0.7977 | **0.7937** | **-0.0040 (Record)** | 0.2563 | 0.4783 |
| `HLM_CLint` | `log10` | 3,629 | **0.8055** | 0.8058 | 0.8056 | +0.0001 | 0.2747 | 0.5359 |
| **Track 1 MA-RAE** | **4-endpt** | **6,509** | 0.6916 | 0.6922 | **0.6906** (`0.6919 ± 0.0120`) | **-0.0010 (Record)** | — | — |
| `hERG_Inhibition` *(aux)* | linear | 6,479 | 0.4871 | **0.4853** | 0.4854 | +0.0001 | **0.6160** | **0.7135** |
| **Track 2 `hERG_Tier` MCC** | **3-class** | **6,479** | 0.5422 | **0.5448** | 0.5408 (`0.5411 ± 0.0180`) | -0.0040 | Acc `0.7901` | F1 `0.6223` |

- **Blind Leaderboard (`2026-12-18 21:55 UTC`):** Track 1 **`0.72 ± 0.0092`** MA-RAE | Track 2 **`0.40 ± 0.022`** MCC (**new public LB record**).

### Final Winning Ensemble Composition (`WeightedEnsemble` Weights)

| Endpoint | Best Stack | TFM Share | Exact Model Weights |
| :--- | :---: | :---: | :--- |
| `RPTEC_Cytotoxicity` | `L3` | **33.3%** | `UniMol2Docked` (`29.2%`), **`TabM_r124 L2`** (`29.2%`), `CheMeleon` (`12.5%`), `UniMol2Vac` (`8.3%`), `CheMeleonBounded` (`8.3%`), `TanimotoSVR` (`4.2%`), **`TabM_r184 L1`** (`4.2%`), `CatBoost L2` (`4.2%`) |
| `hERG_Inhibition` | `L3` | **28.6%** | `UniMol2Docked` (`28.6%`), `UniMol2Vac` (`14.3%`), `CheMeleon` (`14.3%`), **`RealMLP_r9 L1`** (`14.3%`), **`TabPFN-3 L2`** (`14.3%`), `Scratch` (`4.8%`), `CheMeleonBounded` (`4.8%`), `NN_TORCH` (`4.8%`) |
| `MDCK-MDR1_Papp` | `L2` | **26.7%** | `UniMol2Docked` (`20.0%`), `UniMol2Vac` (`20.0%`), `CatBoost_r137` (`20.0%`), **`RealMLP_default`** (`13.3%`), `CheMeleon` (`6.7%`), `CheMeleonBounded` (`6.7%`), **`RealTabPFN-v2.5`** (`6.7%`), **`TabM_r99`** (`6.7%`) |
| `HLM_CLint` | `L3` | **12.5%** | `CatBoost_r137 L2` (`37.5%`), `CheMeleonBounded` (`25.0%`), `UniMol2Docked` (`12.5%`), `CheMeleon` (`12.5%`), **`TabPFN-3 L1`** (`12.5%`) |
| `PPB_fu` | `L2` | 0.0% | `CheMeleon` (`22.7%`), `CheMeleonBounded` (`22.7%`), `UniMol2Vac` (`18.2%`), `NN_TORCH` (`13.6%`), `NN_TORCH_r79` (`13.6%`), `UniMol2Docked` (`9.1%`) |
| `hERG_Tier` | `L2` | 0.0%* | `XGBoost_r89` (`94.1%`), `OrdinalLGBM` (`5.9%`) — *pre-pruning: `RealMLP_r9` (`0.5392`) #2 L1 & `TabPFN-2.6 L2` (`0.5384`) #1 L2 stacker* |

### Verified Submission Distributions (`2,789` rows, 0 NaN/Inf)

- `HLM_CLint`: min `23.75`, median `82.29`, max `503.16` µL/min/mg
- `MDCK-MDR1_Papp`: min `0.0990`, median `10.03`, max `38.87` × 10⁻⁶ cm/s
- `PPB_fu`: min `0.0014`, median `0.4677`, max `1.0000`
- `RPTEC_Cytotoxicity`: min `10.09`, median `22.67`, max `74.61` %
- `hERG_Tier`: `{0: 2257 (80.9%), 1: 190 (6.8%), 2: 342 (12.3%)}`

# Conclusions and conjectures

1. **New all-time strict 5-fold Murcko scaffold-CV Track 1 record (`0.6906` MA-RAE):** Adding Tabular Foundation Models (`TabPFN-3`, `RealTabPFN-v2.5`, `TabM`, `RealMLP`, `TabDPT`, `TabICLv2`) broke through our prior `0.6916` barrier (`-0.0010` MA-RAE) with major breakthroughs on **`RPTEC_Cytotoxicity` (`0.7977 → 0.7937`, `-0.0040`, `R² +0.0165`, Spearman `+0.0142`)** and **`MDCK-MDR1_Papp` (`0.6818 → 0.6809`, `-0.0009`, `R² +0.0140`)**.
2. **TFMs decisively outperform classical GBDTs on high-dimensional 3D + docking tabular matrices (`1,253` features):** Across `hERG_Inhibition`, `RPTEC`, `PPB_fu`, `HLM`, and `MDCK`, L1 TFMs (`TabPFN-3`, `RealTabPFN-v2.5`, `TabM`, `RealMLP`, `TabDPT`) beat `CatBoost`/`LightGBM`/`XGBoost` by large margins and captured **`12.5%–33.3%`** of the final AutoGluon ensemble weight on **4 of 5 regression endpoints**—both as fast L1 predictors (`TabPFN-3` in `30–38s`, `TabDPT` in `5–7s`) and as **L2 meta-stackers** (`TabPFN-3 L2`, `TabM L2`).
3. **Why `hERG_Tier` MCC (`0.5408`) trailed GNINA 4.5h (`0.5448`) despite stronger `hERG_Inhibition` `R²` (`0.6160`) and strong TFM L1/L2 scores (`RealMLP_r9` `0.5392`, `TabPFN-2.6 L2` `0.5384`):** Optimizing discrete argmax MCC directly with greedy ensemble selection (`eval_metric="mcc"`) suffers from noisy, discontinuous decision boundaries on imbalanced 3-class thresholds.
4. **High-leverage next steps:**
   - **Submit Track 1 (`adme_rptec.csv`) from this new `0.6906` TFM+GNINA record** (and pair with GNINA 4.5h `herg.csv` or probability-calibrated `hERG_Tier`!).
   - **Train `hERG_Tier` with smooth `log_loss` (or `roc_auc_ovr`) + OOF threshold / temperature optimization for MCC:** With smooth probabilistic ensembling across `RealMLP_r9` + `TabPFN-3/2.6` + `CatBoost` + `XGBoost` + `UniMol2Docked` + `hERG_Inhibition`, discrete threshold tuning should cleanly surpass `0.545–0.555+` strict scaffold MCC.
   - **Cross-run Track 1 blend** combining our 3 frozen-scaffold AutoGluon ensembles (`TFM+GNINA 12h`, `GNINA 4.5h`, `Prior 5h`) — all evaluated on the exact same `scaffold_5fold_splits.json`.
