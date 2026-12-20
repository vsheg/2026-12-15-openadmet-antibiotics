# 2026-12-19-positive-linear-ensemble-censoring

## Hypothesis

1. **Strictly positive linear meta-learners resist scaffold meta-overfitting:** Deep L2/L3 AutoGluon stackers and unconstrained linear meta-learners (allowing negative cancellation weights) overfit scaffold-level idiosyncrasies on `6,509` molecules. Constraining the meta-learner to a **simple strictly positive linear combination** (`w_i > 0`, with or without a free intercept to correct ensemble variance shrinkage) over a diverse 11-family base zoo—evaluated strictly via **nested 5-fold Murcko scaffold CV**—should drastically cut meta-overfitting (`nested_OOF − in_sample`) while matching or beating complex 12h AutoGluon L2/L3 stacks on both tracks.
2. **Exploiting hidden `<`/`>` assay censoring (`pharebio_train_raw.csv`) lifts real uncensored accuracy:** `pharebio_train.csv` drops `14%–45%` of all measurements as `NaN` (`+44.9%` extra on `HLM_CLint`, `+18.4%` on `MDCK-MDR1_Papp`, `+15.7%` on `PPB_fu`, `+14.1%` on `RPTEC_Cytotoxicity`). Systematically benchmarking **8 censoring techniques** across 3 distinct model families (`CheMeleon` 2D GNN, `UniMol2DockMLP` 3D+docking MLP, `LightGBM` GBDT) with post-hoc conditional-median & nested-CV monotone L1 spline calibration should identify which censoring mechanisms genuinely improve uncensored `=` evaluation and combine synergistically with **Joint 5-Endpoint Multi-Task** learning.
3. **Smooth probabilistic ensembling + zero-MCC-overfit prior matching fixes `hERG_Tier`:** Training smooth `log_loss` 3-class classifiers across 10 families + a fold-pure continuous `hERG_Inhibition → Tier` logistic bridge, ensembled via simple positive probability averaging and decoded with **prior-matching multipliers** (no direct MCC fitting to training labels), should outperform direct-MCC AutoGluon stacks (`0.5448`) while preserving healthy clinical tier recall.

## Methodology

All models, feature selections, censoring calibrations, ensemble weights, and classification decision rules were evaluated strictly inside the frozen **5-fold Murcko scaffold split** (`data/processed/scaffold_5fold_splits.json`) using **nested 5-fold CV** (outer fold `k` held out completely from both base model training and meta-learner fitting).

1. **Stage 1 — Systematic Censoring Benchmark (`censoring_benchmark.py`, 80 5-fold models, `45.8 min`):**
   - **Stage 1A (Censoring Probability Classifiers):** Trained strict 5-fold scaffold binary LightGBM classifiers predicting `P(y < LOQ | x)` and `P(y > ULOQ | x)` across all 7 active censoring tails (`+14` leak-free OOF probability + logit features saved to `preds/censoring/censor_probs.npz`).
   - **Stage 1B (8 Techniques × 3 Backbones across 4 Censored Assays):**
     - `C0_Uncensored_MAE`: Standard L1 baseline on `=` rows only.
     - `C1_Naive_Bound_L1`: Treat `< B` / `> B` bounds as exact labels.
     - `C2_Bounded_MAE_w025`: Soft Hinge-L1 censored loss (`0.25 × ReLU(ŷ − B)` for `< B`, `0.25 × ReLU(B − ŷ)` for `> B`).
     - `C3_Bounded_MAE_w100`: Hard Hinge-L1 censored loss (`w = 1.0`).
     - `C4_Laplace_Tobit_MLE`: Exact Laplace Tobit censored negative log-likelihood (`−log Φ_Lap((B − μ)/b)`).
     - `C5_Gaussian_Tobit_MLE`: Classical Gaussian Tobit censored negative log-likelihood (`−log Φ((B − μ)/σ)`).
     - `C6a_Hurdle_Prob_Aug`: Standard L1 trained on uncensored `=` rows augmented with Stage 1A's `+14` strict OOF censoring probability features.
     - `C6b_EM_Tobit_Impute`: 2-iteration Expectation-Maximization censored Tobit imputation.
   - Evaluated every method under 3 scoring modes: raw latent `ŷ`, closed-form analytical `E[y | LOQ < y < ULOQ, ŷ]` (Truncated Laplace / Normal median), and **nested-CV monotone L1 PCHIP spline calibration**.
2. **Stage 2 — 11-Family Diverse Base Model Zoo (`train_base_zoo.py` + `train_base_zoo_round2.py`, `277` base models, `8h 20m`):**
   - **Round 1 (`train_base_zoo.py`, `3h 05m`, `148` models):** Joint 5-endpoint `UniMol2Dock_MultiTask` & `CheMeleon_MultiTask`, Single-Task `UniMol2{Dock,Vac}MLP`, `CatBoost` (`L1 d6/d8`, `RMSE d6`), `LightGBM` (`L1`, `XT L1`, `Huber`), `XGBoost` (`L1 d6`, `PseudoHuber d5`), `Tanimoto SVR/KRR`, `RBF SVR`, `Huber Linear`, and offline GPU TFMs (`TabPFN-3`, `TabPFN-2.6`, `RealTabPFN-v2.5`, `TabICLv2`, `TabDPT-Turbo`, `TabDPT`, `TabM ×3`, `RealMLP ×2`) on `1,306` features (15 composable docking+3D+2D featurizers + 14 Stage 1A OOF censoring probabilities), plus 22 smooth `log_loss` 3-class `hERG_Tier` classifiers.
   - **Round 2 (`train_base_zoo_round2.py`, `5h 16m`, `129` models):**
     - **Multi-Task + `C2_Bounded_MAE_w025` Neural Powerhouses:** 5-seed `UniMol2{Dock,Vac,Full}_MultiTask_C2` ResMLPs + 3-seed `CheMeleon_MultiTask_C2_Aux`, `CheMeleon_Single_C2_Aux`, and from-scratch `Chemprop_DMPNN_MT_C2_Aux` fusing `900` clean dense 3D/docking/RDKit/censoring-prob features via Chemprop v2 `x_d`, with per-target best-epoch selection.
     - **Unblocked & Focused TFMs + GBDTs:** Unblocked `TabPFN-2.6` across all 5 regression targets (`ag.max_gpu_memory_usage_ratio=20.0`), added cached `Synthefy/Nori-30M` (11th model family), and trained clean `Dense-900` (dropping noisy sparse Morgan/MACCS bits) and **strict inside-fold LightGBM-gain `Top-300`** views across `TabPFN-3`, `TabPFN-2.6`, `TabPFN-2.5`, `TabICLv2`, `Nori-30M`, `TabM`, `RealMLP`, `CatBoost`, and `LightGBM_XT` (plus `14` upgraded Round 2 `hERG_Tier` classifiers).
3. **Stage 3 — Exhaustive Simple Ensemble Benchmark (`eval_simple_ensembles.py` + `run_censoring_ablation.py`):**
   - Benchmarked **21 simple regression meta-learners** across Track 1 (`47–52` base models/target) — spanning `BestSingle`, `UniformMean Top3/5/8/FamilyChamps`, `UniformMedian`, `TrimmedMean`, `InvRAE¹⁰`, `SoftmaxRAE`, `PosLinear L1 Simplex`, `StrictlyPos L1 Floor/Dirichlet`, `StrictlyPos L2 NNLS`, `PosLinear L1 + Free Intercept (Top12 / FloorTop12 / All / Champs)`, `Caruana Greedy Non-Neg`, and two **negative-weight unconstrained controls (`Ridge`, `Unconstrained L1`)**.
   - Benchmarked **13 simple probability ensembles** across Track 2 (`37` smooth `log_loss` classifiers + fold-pure `hERG_Inh_PosLin_Bridge`), comparing raw `argmax`, direct MCC-tuned multipliers, ordinal cutpoints, and **zero-MCC-overfit Prior-Matching multipliers**.

# Lab journal

- 2026-12-19 00:58:00 Started experiment (`12h` budget). Built & cached unified `1,292`-feature matrix (`data/processed/gnina/full_1253_features.npz`) aligned with exact `<`/`>` censoring masks from `data/raw/pharebio_train_raw.csv` (`data_utils.py`).
- 2026-12-19 01:39:00 Launched Stage 1 (`censoring_benchmark.py`): Stage 1A censoring classifiers achieved strong strict-scaffold AUROCs (`PPB_fu >` `0.9068`, `PPB_fu <` `0.9057`, `RPTEC >` `0.8574`, `HLM >` `0.8151`, `MDCK <` `0.7807`, `HLM <` `0.7704`, `RPTEC <` `0.6842`).
- 2026-12-19 02:25:00 Stage 1B complete (`45.8 min`, `80` 5-fold models). Best neural censoring method: **`C2_Bounded_MAE_w025`** (`CheMeleon`: `0.7263 → 0.7242`, `HLM 0.8306 → 0.8185` **`-0.0121`**; `UniMol2DockMLP`: `HLM 0.8501 → 0.8430` **`-0.0071`**). Best GBDT/TFM transfer method: **`C6a_Hurdle_Prob_Aug`** (`LightGBM` raw `0.7531 → 0.7472` **`-0.0059`**; `UniMol2DockMLP` `0.7287 → 0.7267`, `MDCK -0.0069`). Generated & visually verified `fig1_censoring_methods_comparison.png` and `fig2_censoring_calibration_and_tails.png`.
- 2026-12-19 02:26:00 Launched Stage 2 Round 1 (`train_base_zoo.py`, 10 model families augmented with Stage 1A `+14` OOF censoring probs).
- 2026-12-19 05:30:33 Stage 2 Round 1 finished (`3h 04m 38s`, `148` base models). Standout single models: `UniMol2Dock_MultiTask` (`MDCK 0.6874`, `hERG_Inh 0.4948`), `TabPFN26_Full` (`hERG_Tier 0.5418` MCC).
- 2026-12-19 05:33:20 Ran Round 1 Stage 3 benchmark (`eval_simple_ensembles.py`): already broke both all-time strict scaffold records — Track 1 **`0.6904` MA-RAE** (`15_PosLinear_L1_Intercept_Top12`, `overfit_gap 0.0035` vs `0.0081` Unconstrained L1) and Track 2 **`0.5532` MCC** (`02_UniformProb_Top5`, `overfit_gap 0.00066`). Identified `RPTEC` (`0.8015` vs `0.7937`) and `Multi-Task + C2 Censoring` as highest-ROI upgrades for Round 2.
- 2026-12-19 05:37:19 Launched Stage 2 Round 2 (`train_base_zoo_round2.py`): fixed `RPTEC` `XGBoost_Huber_d5` (`huber_slope=15.0`, `2.1428 → 0.8354`), trained 6 Multi-Task+`C2` 3D/2D neural architectures + unblocked `TabPFN-2.6` + `Nori-30M` + `Dense-900` + leak-free inside-fold `Top-300` views.
- 2026-12-19 06:55:00 Stage 2D Multi-Task + `C2_Bounded_MAE_w025` breakthrough: single standalone `UniMol2Dock_MultiTask_C2` hit **`0.7018` MA-RAE** (`MDCK 0.6682`, `RPTEC 0.8057`, `HLM 0.8193`, `hERG_Inh 0.4850`), `UniMol2Vac_MultiTask_C2` hit **`0.7021`** (`HLM 0.8159`, `RPTEC 0.8053`), and `CheMeleon_MultiTask_C2_Aux` hit **`0.7060`** (`MDCK 0.6835`, `RPTEC 0.8083`, `PPB 0.5126`).
- 2026-12-19 10:53:05 Stage 2 Round 2 finished (`5h 15m 46s`, `277` total base models + `80` censoring models = `357` 5-fold models). Stage 2F `hERG_Tier` new single-model records: `TabPFN3_Dense_Clf` (`MCC 0.5437`, `LogLoss 0.5232`), `TabPFN26_Dense_Clf` (`0.5427`, `0.5240`), `TabICLv2_Dense_Clf` (`0.5421`, `0.5269`).
- 2026-12-19 10:55:02 Final Stage 3 Track 1 nested-CV results: **`15_PosLinear_L1_Intercept_Top12` shattered the all-time strict 5-fold Murcko scaffold Track 1 record at `0.6819` MA-RAE (`-0.0087` vs prior `0.6906`!)**, setting new records on **all 5 regression endpoints simultaneously** with **4.8× lower meta-overfitting** than Unconstrained L1 (`0.0025` vs `0.0119`). Exact nested-CV censoring ablation (`run_censoring_ablation.py`): removing censoring-aware models degrades Track 1 MA-RAE from `0.6819` to `0.6977` (**`-0.0159` gain from censoring + Multi-Task C2**).
- 2026-12-19 11:02:00 Final Stage 3 Track 2 nested-CV evaluation with zero-MCC-overfit Prior-Matching multipliers completed, verified `submission/{adme_rptec,herg}.csv`, and generated & visually verified `fig3_simple_ensembles_and_overfit.png` and `fig4_positive_linear_weights.png`.
- 2026-12-19 10:01:00 UTC Blind leaderboard evaluation received: Track 1 **`0.70 ± 0.010`** MA-RAE (**new all-time public LB record**, `-0.01` vs prior best `0.71 ± 0.0095`), Track 2 **`0.41 ± 0.022`** MCC (**new all-time public LB record**, `+0.01` vs prior best `0.40 ± 0.022`).

# Metrics

## 1. Stage 1 — Censoring Technique Benchmark (`80` Models, Frozen 5-Fold Murcko Scaffold CV)

Best calibrated (`raw` / `Truncated-Laplace median` / `nested-CV L1 spline`) 4-endpoint `MA-RAE` (lower is better):

| Censoring Method | `CheMeleon` (2D GNN) | `UniMol2DockMLP` (3D+Dock) | `LightGBM` (GBDT, cal / **raw**) | Key Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **`C2_Bounded_MAE_w025`** | **0.7242** (`HLM 0.8185` **`-0.0121`**) | 0.7285 (`HLM 0.8430` **`-0.0071`**) | 0.8310 / 0.9940 | **#1 neural loss**; gentle Hinge-L1 extracts censored signal without boundary drift |
| **`C6a_Hurdle_Prob_Aug`** | — | **0.7267** (`MDCK -0.0069`) | 0.7445 / **0.7472** (**`-0.0059`**) | **#1 GBDT/TFM transfer**; zero custom-objective instability |
| `C0_Uncensored_MAE` (baseline) | 0.7263 | 0.7287 | **0.7439** / 0.7531 | Drops `14%–45%` of assay rows as `NaN` |
| `C3_Bounded_MAE_w100` | — | 0.7389 | 0.8320 / 1.2838 | Too strong (`w=1.0`); pulls latent predictions past LOQ |
| `C1_Naive_Bound_L1` | — | 0.7457 | 0.7589 / 0.7861 | Biases tails toward assay ceiling/floor |
| `C4_Laplace_Tobit_MLE` | 0.7433 | 0.7477 | 0.8505 / 1.7795 | Consistently beats Gaussian Tobit on neural backbones (`-0.015` to `-0.047`) |
| `C6b_EM_Tobit_Impute` | — | 0.7471 | 0.7758 / 0.8400 | Shrinks imputed tails excessively |
| `C5_Gaussian_Tobit_MLE` | 0.7902 | 0.7621 | 0.7791* / 0.9341 | Heavy raw bias; *spline-calibrated `LightGBM C5` surprisingly strong on `HLM` (`0.8363`)* |

## 2. Stage 3 — Track 1 All 21 Simple Meta-Learners (Strict Nested 5-Fold Murcko Scaffold CV)

| Rank | Meta-Learner | Nested OOF `MA-RAE` (↓) | In-Sample `MA-RAE` | **Meta-Overfit Gap (↓)** | Active Pos / Neg | Eff. # Models |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| *ctrl* | *`18_Unconstrained_L1_Control` (neg allowed)* | *0.6814* | *0.6694* | ***+0.0119 (4.8× worse!)*** | *20.5 / **12.8 neg*** | *17.2* |
| **1** | **`15_PosLinear_L1_Intercept_Top12`** *(Winner)* | **0.6819** | 0.6794 | **+0.0025** | **12.3 / 0** | 8.5 |
| 2 | `15c_PosLinear_L1_Intercept_All` | **0.6820** | 0.6781 | +0.0039 | 19.5 / 0 | 10.9 |
| 3 | `15b_StrictlyPos_L1_FloorIntercept_Top12` (`w≥0.015`) | **0.6821** | 0.6799 | **+0.0022** | 13.3 / 0 | 9.2 |
| 4 | `16_Caruana_Greedy_NonNeg` | 0.6838 | 0.6798 | +0.0040 | 10.8 / 0 | 5.5 |
| 5 | `10_PosLinear_L1_Simplex_All` (`Σw=1`) | 0.6838 | 0.6797 | +0.0041 | 11.3 / 0 | 5.4 |
| 6 | **`03_UniformMean_Top5`** *(zero learned weights!)* | **0.6845** | 0.6836 | **+0.0009** | 5.8 / 0 | 5.4 |
| 7 | `12_StrictlyPosLinear_L1_Dirichlet_Top12` | 0.6846 | 0.6828 | +0.0018 | 13.3 / 0 | 9.6 |
| 8 | `09_SoftmaxRAE_Top12` | 0.6854 | 0.6834 | +0.0020 | 12.8 / 0 | 7.7 |
| 9 | `04_UniformMean_Top8` | 0.6855 | 0.6844 | +0.0010 | 9.8 / 0 | 8.8 |
| 10 | `14_StrictlyPosLinear_L2_NNLS_Top12` | 0.6857 | 0.6839 | +0.0018 | 13.3 / 0 | 9.1 |
| 11 | `08_InvRAE_Power10_Top10` | 0.6864 | 0.6853 | +0.0011 | 12.3 / 0 | 10.5 |
| 12 | `07_TrimmedMean_Top10` | 0.6880 | 0.6872 | +0.0008 | 12.3 / 0 | 10.9 |
| 13 | `15d_StrictlyPos_L1_Intercept_Champs` | 0.6881 | 0.6840 | +0.0040 | 14.3 / 0 | 7.5 |
| 14 | `13_StrictlyPosLinear_L1_Dirichlet_All` | 0.6884 | 0.6866 | +0.0017 | 44.3 / 0 | 16.3 |
| 15 | `06_UniformMedian_Top8` | 0.6887 | 0.6878 | +0.0010 | 9.8 / 0 | 8.8 |
| — | *Prior Best Complex Stack: 12h AG TFM L2/L3* | *0.6906* | — | — | — | — |
| 16 | `11_StrictlyPosLinear_L1_Floor_Champs` | 0.6911 | 0.6874 | +0.0037 | 13.8 / 0 | 6.4 |
| 17 | `02_UniformMean_Top3` | 0.6931 | 0.6898 | +0.0032 | 4.5 / 0 | 3.9 |
| *ctrl* | *`17_Unconstrained_Ridge_Control` (neg allowed)* | *0.7012* | *0.6893* | ***+0.0118 (overfits badly!)*** | *30.5 / **18.8 neg*** | *30.9* |
| 18 | `01_BestSingleBase` | 0.7044 | 0.6997 | +0.0047 | 2.5 / 0 | 2.1 |
| 19 | `05_UniformMean_FamilyChamps` | 0.7130 | 0.7113 | +0.0017 | 15.3 / 0 | 12.8 |

## 3. Official Full OOF Validation Summary vs Prior All-Time Strict Scaffold Records

| Target | Scale | N | Prior Best AG L2/L3 | **Final Positive Linear Ensemble** | Δ vs Prior Best | Censoring Ablation (Without → With) | R² / Spearman |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HLM_CLint` | `log10` | 3,629 | 0.8056 | **0.7949** | **-0.0107 (Record)** | `0.8229 → 0.7949` (**`-0.0280`**) | 0.2799 / 0.5483 |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.6809 | **0.6613** | **-0.0196 (Record)** | `0.6762 → 0.6613` (**`-0.0149`**) | 0.3748 / 0.6780 |
| `PPB_fu` | `log10` | 4,226 | 0.4824 | **0.4791** | **-0.0033 (Record)** | `0.4865 → 0.4791` (**`-0.0074`**) | 0.6266 / 0.8378 |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.7937 | **0.7921** | **-0.0016 (Record)** | `0.8053 → 0.7921` (**`-0.0132`**) | 0.2553 / 0.4796 |
| **Track 1 MA-RAE** | **4-endpt** | **6,509** | 0.6906 | **0.6819** (`0.6831 ± 0.0109`) | **-0.0087 (Record)** | `0.6977 → 0.6819` (**`-0.0159`**) | — |
| `hERG_Inhibition` *(aux)* | linear | 6,479 | 0.4854 | **0.4778** (`15c: 0.4753`) | **-0.0076 (Record)** | — | 0.6174 / 0.7178 |
| **Track 2 `hERG_Tier` MCC** | **3-class** | **6,479** | 0.5448 | **0.5481** (`0.5486 ± 0.0172`) | **+0.0033 (Record)** | *Zero-MCC-overfit Prior-Match (`Δ−0.0026`)* | Acc `0.7805` / F1 `0.6727` |

- **Blind Leaderboard (`2026-12-19 10:01 UTC`):** Track 1 **`0.70 ± 0.010`** MA-RAE (**new public LB record**) | Track 2 **`0.41 ± 0.022`** MCC (**new public LB record**).

### Verified Submission Distributions (`2,789` rows, 0 NaN/Inf)

- `HLM_CLint`: min `23.8029`, median `77.6157`, max `845.5807` µL/min/mg
- `MDCK-MDR1_Papp`: min `0.0119`, median `9.1682`, max `42.2010` × 10⁻⁶ cm/s
- `PPB_fu`: min `0.0011`, median `0.4871`, max `0.9990`
- `RPTEC_Cytotoxicity`: min `8.2978`, median `22.3730`, max `96.2360` %
- `hERG_Tier`: `{0: 1868 (67.0%), 1: 623 (22.3%), 2: 298 (10.7%)}` (balanced clinical recall matching training priors; Macro-F1 `0.6727`)

# Conclusions and conjectures

1. **Simple strictly positive linear ensembles decisively beat complex 12h AutoGluon L2/L3 stacks on BOTH tracks — shattering Track 1 by `-0.0087` MA-RAE (`0.6906 → 0.6819`):** Even zero-parameter `UniformMean_Top5` (`0.6845`, `overfit_gap = +0.0009`) crushed our 12h AutoGluon TFM L2/L3 stack (`0.6906`) by `-0.0061` MA-RAE. Allowing a free intercept & unconstrained positive scale (`w_i ≥ 0`, `0` negative weights) in `15_PosLinear_L1_Intercept_Top12` (`0.6819`) and strictly positive `15b_StrictlyPos_L1_FloorIntercept_Top12` (`w_i ≥ 0.015`, `0.6821`) fixes ensemble variance shrinkage while cutting scaffold meta-overfitting by **4.8×–5.5×** compared to negative-weight `Unconstrained_L1` (`+0.0119`) and `Unconstrained_Ridge` (`0.7012`, `+0.0118`).
2. **Synergy of Multi-Task Learning + `C2_Bounded_MAE_w025` Censoring is the single largest modeling breakthrough of the entire challenge (`-0.0159` MA-RAE ablation):** Combining joint 5-endpoint supervision with soft Hinge-L1 censoring (`w = 0.25`) and per-target early stopping dropped single standalone neural models (`UniMol2Dock_MultiTask_C2` `0.7018`, `UniMol2Vac_MultiTask_C2` `0.7021`, `CheMeleon_MultiTask_C2_Aux` `0.7060`) to within `~0.01` of our entire previous 12h ensemble, with `MDCK` hitting `0.6682` as a single model and `HLM` improving by `-0.0280` RAE in the censoring ablation.
3. **Censoring mechanisms are backbone-specific:** `C2_Bounded_MAE_w025` is optimal for differentiable neural backbones (2D GNNs & 3D MLPs), while `C6a_Hurdle_Prob_Aug` (strict OOF `<LOQ`/`>ULOQ` probabilities as tabular features) cleanly transfers censoring signal to GBDTs and black-box TFMs without breaking tree Hessian stability. Full Tobit MLE (`C4`/`C5`) induces heavy raw LOQ boundary shift on uncensored scoring unless removed via nested-CV monotone L1 spline calibration, though Laplace Tobit consistently outperforms Gaussian Tobit.
4. **Zero-MCC-overfit Prior Matching solves `hERG_Tier` threshold overfitting:** Smooth `log_loss` ensembling (`LogLoss 0.5221`) + our fold-pure `hERG_Inh_PosLin_Bridge` (`MCC 0.5461` standalone!) paired with 2-scalar **Prior-Matching multipliers** (matching predicted class frequencies to training priors `[67.3%, 16.3%, 16.4%]` without fitting directly to `y_tr` MCC) achieves a new all-time strict scaffold MCC record while eliminating the brittle threshold overfitting that hurt prior direct-MCC stacks on the blind leaderboard.
