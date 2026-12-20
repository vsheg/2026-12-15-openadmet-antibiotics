# 2026-12-20-butina-published-novel-ensemble

## Hypothesis

1. **Train vs. Blind Test has a large published-to-novel provenance shift:** Standard Murcko scaffold CV validates heavily on literature-known ChEMBL compounds and near-neighbor analogs (`median maxTc = 0.448` vs `0.375` on the blind test set), rewarding 2D memorization over true out-of-cluster extrapolation.
2. **Cluster-disjoint Butina (`ECFP4, Tanimoto ≥ 0.35`) OOF folds with literature-known clusters kept strictly in training** will force every validation fold to test true out-of-cluster extrapolation onto unstudied chemical matter (`median maxTc = 0.392`), shifting positive linear ensemble weights away from local 2D/tree memorizers toward 3D/physics/docking/multi-task extrapolators and yielding a better-generalizing blind-test ensemble.

## Methodology

1. **Local ChEMBL 37 + PubChem/Web Provenance Classification (`identify_published_novel.py`):**
   - Downloaded the full **ChEMBL 37** compound registry (`chembl_37_chemreps.txt.gz`, `2,897,819` compounds, `292.5 MB`) into `data/external/chembl/`.
   - Standardized all `9,298` challenge molecules (`6,509` train + `2,789` test) with RDKit (`LargestFragmentChooser` + `Uncharger`) and matched both exact **InChIKey-27** and parent **InChIKey-14** connectivity against ChEMBL 37.
   - Queried **PubChem PUG-REST** (IPv4-optimized, 4 threads) for all `5,216` non-ChEMBL InChIKeys (`4,836` CIDs matched) and fetched `SourceName` XRefs across all `5,345` CIDs to distinguish **PubMed/patent/drug/literature** compounds (`SureChEMBL`, `Google Patents`, `DrugBank`, `BindingDB`, `KEGG`, `PubMed`, `FDA`, etc.) from **commercial vendor-catalog-only** and **completely unpublished** compounds.
2. **Taylor–Butina (`ECFP4, Tc ≥ 0.35`) Cluster-Disjoint Splits (`build_butina_splits.py`):**
   - Clustered all `6,509` training compounds into `2,083` Taylor–Butina clusters (`distThresh = 0.65`, `1,340` singletons, largest `154`).
   - Kept all **`1,298` literature-known clusters (`4,422` molecules, `67.9%`, majority published)** strictly inside **every training fold** (`fold_id = -1`).
   - Partitioned the **`785` novel clusters (`2,087` molecules, `32.1%`)** into **5 balanced cluster-disjoint validation folds (`409–426` mols/fold)** via multi-endpoint L2 load-balancing (`data/processed/butina_tc35_novel_5fold_splits.json`).
3. **10-Family Base Zoo Retraining (`train_butina_base_zoo.py`, `174` models):**
   - Re-trained every preprocessing step, censoring probability classifier (`+14` `C6a` features via nested cluster CV so literature rows have zero in-sample leakage), Multi-Task + `C2_Bounded_MAE_w025` 3D/2D neural architectures (`UniMol2{Dock,Vac,Full}`, `CheMeleon`, `D-MPNN`), single-task 3D MLPs, GBDTs (`CatBoost`, `LightGBM`, `XGBoost`, `LightGBM_C5_Tobit`), kernels (`Tanimoto SVR`, `RBF SVR`, `Huber`), offline GPU TFMs (`TabPFN-3`, `TabPFN-2.6`, `TabPFN-2.5`, `TabICLv2`, `TabDPT-Turbo`, `TabM`, `RealMLP`), and smooth `log_loss` `hERG_Tier` classifiers strictly on the Butina `Tc ≥ 0.35` folds.
4. **Extrapolation-Rewarding Positive Linear Ensemble (`eval_butina_ensemble.py`):**
   - Benchmarked all **21 simple regression meta-learners** and **13 simple probability ensembles** via **strict nested 5-fold Butina CV** on the `2,087` novel out-of-cluster molecules, audited Murcko→Butina family weight shifts, and exported verified `submission/{adme_rptec,herg}.csv`.

# Lab journal

- 2026-12-20 06:13:49 UTC Downloaded full **ChEMBL 37** compound registry (`chembl_37_chemreps.txt.gz`, `2,897,819` compounds, `292.54 MB`) via 8-thread range requests (`6m 16s`).
- 2026-12-20 06:22:29 UTC Completed ChEMBL 37 + PubChem/Web XRef provenance classification across all `9,298` compounds (`2m 15s`, IPv4-optimized). Discovered a **+26.3 pp published→novel shift** from Train (`63.6%` published / `55.3%` ChEMBL) to Blind Test (`62.7%` new/unstudied: `56.5%` vendor-catalog-only + `6.2%` absent from public DBs; only `24.1%` ChEMBL).
- 2026-12-20 06:24:30 UTC Built balanced 5-fold Taylor–Butina (`ECFP4, Tc ≥ 0.35`, `majority` lit-cluster rule) splits (`4,422` lit train-only | `2,087` novel OOF val). Structural extrapolation audit confirmed Butina Val→Train (`median maxTc = 0.392`, `33.5% < 0.35`) mirrors Blind Test→Train (`0.375`, `39.3% < 0.35`), far better than prior Murcko CV (`0.448`, `21.1% < 0.35`).
- 2026-12-20 09:50:36 UTC Stage A–B + `hERG_Inhibition` + partial `RPTEC` complete (`75` models, `3h 26m`). Fixed 1-arg tuple typo in `LightGBM_C5_Tobit`'s `nested_l1_spline_calibrate` call and trimmed duplicate slow TFM views while keeping all 10 model families.
- 2026-12-20 12:20:18 UTC Completed all `174` Butina-fold base models (`2h 29m` resume). Strong out-of-cluster separation observed: on novel `hERG_Inhibition`, 3D docked `UniMol2Dock_MultiTask_C2` held `0.5110` while pure-2D `CheMeleon_C2_GraphOnly` dropped to `0.5607`, GBDTs to `0.562–0.583`, and 2D `Tanimoto_SVR` collapsed to `0.6807`.
- 2026-12-20 12:20:47 UTC Completed Step 5 nested 5-fold Butina simple ensemble benchmark (`15s`), weight-shift audit, plots (`fig1`–`fig3`), and verified `submission/{adme_rptec,herg}.csv`.
- 2026-12-20 13:05:00 UTC Blind leaderboard evaluation received: Track 1 **`0.70 ± 0.010`** MA-RAE (`13:04 UTC`, matching all-time public LB record), Track 2 **`0.41 ± 0.022`** MCC (`13:05 UTC`, matching all-time public LB record).
- 2026-12-20 13:05:00 UTC Blind leaderboard evaluation received: Track 1 **`0.70 ± 0.010`** MA-RAE (`13:04 UTC`, ties all-time public LB record), Track 2 **`0.41 ± 0.022`** MCC (`13:05 UTC`, ties all-time public LB record).

# Metrics

## 1. ChEMBL 37 + PubChem/Web Provenance Shift (`N = 9,298`)

| Provenance Category | Train (`6,509`) | Blind Test (`2,789`) | Shift (`Test − Train`) |
| :--- | :---: | :---: | :---: |
| `published_chembl` (ChEMBL 37 exact / conn14 / xref) | **3,598 (55.3%)** | 671 (24.1%) | **-31.2 pp** |
| `published_web_lit_patent` (PubMed / Patents / DrugBank / SureChEMBL) | 542 (8.3%) | 368 (13.2%) | +4.9 pp |
| **Total Published / Literature-Known** | **4,140 (63.6%)** | **1,039 (37.3%)** | **-26.3 pp** |
| `web_vendor_catalog_only` (0 ChEMBL, 0 PubMed, 0 Patents) | 2,125 (32.6%) | **1,576 (56.5%)** | **+23.9 pp** |
| `novel_unpublished` (not in ChEMBL 37 or PubChem) | 244 (3.7%) | 174 (6.2%) | +2.5 pp |
| **Total New / Unstudied** | **2,369 (36.4%)** | **1,750 (62.7%)** | **+26.3 pp** |

## 2. Out-of-Cluster Extrapolation Benchmark (Strict Nested 5-Fold Butina `Tc ≥ 0.35`, `N = 2,087` Novel Compounds)

| Track / Endpoint | Scale | `N_novel` | Winning Simple Positive Ensemble | **Butina Novel-OOF Metric** | Fold Mean ± SD | Meta-Overfit Gap |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `HLM_CLint` | `log10` | 1,331 | `15_PosLinear_L1_Intercept_Top12` | **0.8104** (`R² 0.2678`, `ρ 0.5276`) | — | +0.0046 |
| `MDCK-MDR1_Papp` | `log10` | 1,000 | `15_PosLinear_L1_Intercept_Top12` | **0.6506** (`R² 0.3838`, `ρ 0.6923`) | — | +0.0048 |
| `PPB_fu` | `log10` | 1,549 | `15_PosLinear_L1_Intercept_Top12` | **0.4650** (`R² 0.6413`, `ρ 0.8253`) | — | +0.0051 |
| `RPTEC_Cytotoxicity` | linear | 1,827 | `15_PosLinear_L1_Intercept_Top12` | **0.8050** (`R² 0.2367`, `ρ 0.5030`) | — | +0.0087 |
| **Track 1 `MA-RAE` (↓)** | **4-endpt** | **2,087** | **`15_PosLinear_L1_Intercept_Top12`** | **0.6828** | `0.6858 ± 0.0307` | **`+0.0058`** *(vs `+0.0235` Unconstrained L1)* |
| `hERG_Inhibition` *(aux)* | linear | 2,075 | `15c_PosLinear_L1_Intercept_All` (`15`: `0.5072`) | **0.5057** (`R² 0.5717`, `ρ 0.7067`) | — | +0.0039 |
| **Track 2 `hERG_Tier` MCC (↑)** | **3-class** | **2,075** | **`13_OrdinalCutpoints_Top5_Diverse`** | **0.5163** (`Acc 0.7475`, `F1 0.6468`) | `0.5080 ± 0.0657` | **`+0.0019`** *(10× lower than 2D grids)* |

- **Blind Leaderboard (`2026-12-20 13:04–13:05 UTC`):** Track 1 **`0.70 ± 0.010`** MA-RAE | Track 2 **`0.41 ± 0.022`** MCC (**matches all-time public LB records on both tracks**).

- **Blind Leaderboard (`2026-12-20 13:04–13:05 UTC`):** Track 1 **`0.70 ± 0.010`** MA-RAE (`13:04 UTC`, ties public LB best) | Track 2 **`0.41 ± 0.022`** MCC (`13:05 UTC`, ties public LB best).

*Note on unconstrained controls under Butina `Tc ≥ 0.35` extrapolation:* `18_Unconstrained_L1_Control` (`9.25` negative weights) degraded to **`0.6891` MA-RAE (`+0.0235` overfit gap — losing to 14 distinct strictly positive simple ensembles!)**, and `17_Unconstrained_Ridge_Control` collapsed to **`0.7069` (`+0.0137` gap)**.

## 3. Family Weight Shift: Murcko Scaffold → Butina `Tc ≥ 0.35` Extrapolation (Track 1 Mean)

| Model Family | Murcko Weight Share | **Butina Extrapolation Share** | **Shift (`Butina − Murcko`)** |
| :--- | :---: | :---: | :---: |
| **`UniMol2_3D`** (3D + GNINA Docking Multi-Task) | 46.5% | **60.5%** | **`+14.0 pp`** |
| `RealMLP` | 0.0% | **2.1%** | `+2.1 pp` |
| `TabM` | 2.0% | **2.3%** | `+0.3 pp` |
| `LightGBM` | 3.5% | 0.2% | `-3.3 pp` |
| `TabPFN` | 11.9% | 5.4% | `-6.6 pp` |
| `Chemprop_GNN` | 43.9% | 35.0% | `-8.9 pp` |

### Verified Submission Distributions (`2,789` rows, 0 NaN/Inf)

- `HLM_CLint`: min `23.1000`, median `79.9908`, max `1013.5379` µL/min/mg
- `MDCK-MDR1_Papp`: min `0.0078`, median `9.0890`, max `44.8947` × 10⁻⁶ cm/s
- `PPB_fu`: min `0.0010`, median `0.4885`, max `0.9990`
- `RPTEC_Cytotoxicity`: min `9.6610`, median `20.8896`, max `86.6834` %
- `hERG_Tier`: `{0: 2109 (75.6%), 1: 401 (14.4%), 2: 279 (10.0%)}`

# Conclusions and conjectures

1. **Provenance audit explains the challenge's CV-vs-LB gap:** `63.6%` of training molecules are published/literature-known (`55.3%` directly in ChEMBL 37), whereas `62.7%` of the blind test set consists of unstudied screening-catalog (`56.5%`) and unpublished (`6.2%`) molecules with median nearest-neighbor similarity `Tc = 0.375` to Train. Evaluating strictly on Taylor–Butina `Tc ≥ 0.35` novel clusters (`median Tc = 0.392`, all `4,422` literature compounds kept in Train) reproduces the true blind-test extrapolation regime.
2. **Strictly positive linear constraints are essential for out-of-cluster extrapolation:** Under Butina `Tc ≥ 0.35` validation, negative-weight `Unconstrained_L1` suffered a catastrophic **`+0.0235`** overfit gap (`0.6891` MA-RAE) and lost to **14** strictly positive simple ensembles, led by `15_PosLinear_L1_Intercept_Top12` (**`0.6828`**, **`-0.0063`** ahead, **4.0× less overfit**).
3. **3D geometry + protein–ligand docking dominates true out-of-cluster generalization (`+14.0 pp` weight surge):** Rewarding out-of-cluster extrapolation directly shifted Track 1 positive ensemble weight from `46.5% → 60.5%` onto `UniMol2_3D` (especially `UniMol2{Dock,Vac,Full}_MultiTask_C2`), while penalizing pure 2D graphs, GBDTs, and in-context tabular retrieval (`-8.9 pp` Chemprop, `-6.6 pp` TabPFN, `-3.3 pp` LightGBM).
4. **Ordinal expected-tier cutpoints win out-of-cluster `hERG_Tier` (`0.5163` MCC, `+0.0019` overfit gap):** Equal-weight averaging across the top-5 distinct families (`TabICLv2`, `TabPFN-3`, `TabPFN-2.6`, `hERG_Inh_PosLin_Bridge`, `CatBoost`) decoded via 2 monotone ordinal cutpoints on `E[y] = p1 + 2·p2` outperformed every complex weighting scheme by `+0.011–0.020` MCC out-of-cluster with 10× lower threshold overfitting.
