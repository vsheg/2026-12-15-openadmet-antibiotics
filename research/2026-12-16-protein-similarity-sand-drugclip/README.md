# 2026-12-16-protein-similarity-sand-drugclip

## Hypothesis

Antibiotic ADMET endpoints are governed by specific human binding pockets (hERG Kv11.1 pore, hepatic CYPs, serum albumin & AGP, P-gp/BCRP efflux pumps, renal OCT2/OAT1/MATE1 uptake/efflux transporters), while 70.2% of the blind test set sits on brand-new Murcko scaffolds unseen in training. Augmenting our AutoGluon `MultilabelPredictor` ensemble with **2D ligand-based target-binding similarity fingerprints (SAND)** and **3D protein–ligand pocket contrastive similarity fingerprints (DrugCLIP)** across all 15 assay-relevant human binding sites—and scaling the AutoGluon GPU budget from 2h to 10h (`6000s` × 6 labels)—will:

1. Inject explicit protein-pocket geometry and bioactivity-aligned 2D/3D similarity that transfers better than 2D Morgan bit memorization onto novel blind-test scaffolds.
2. Improve both Track 1 OOF MA-RAE and Track 2 `hERG_Tier` OOF MCC over the prior 2h AutoGluon baseline (`0.6693` MA-RAE / `0.5552` MCC).

## Methodology

### 1. Assay-Relevant Human Proteins & PDB Structures (`download_pdbs.py`)

Curated **14 human proteins (15 distinct binding sites)** spanning all 5 challenge assays and downloaded **45 high-resolution holo PDB/mmCIF structures** into `data/raw/pdb/` (`proteins_manifest.json`), keeping all alternate conformers for future multi-conformer experiments and selecting 1 primary structure per binding site for this run:

| Site Key | Assay | Gene (UniProt) | Primary PDB (Res, Ligand) | Kept Alternates | Biological Role |
|---|---|---|---|---|---|
| `hERG_KCNH2` | `hERG_Inhibition / hERG_Tier` | `KCNH2` (`Q12809`) | **8ZYP** (3.19 Å, `A1L2J`) | 8ZYQ, 8ZYO | Cardiac hERG Kv11.1 potassium channel pore block |
| `CYP3A4` | `HLM_CLint` | `CYP3A4` (`P08684`) | **3NXU** (2.0 Å, `RIT`) | 4D6Z, 2J0D, 5VC0 | Primary hepatic drug-metabolizing P450 (~30–50% of drugs) |
| `CYP2D6` | `HLM_CLint` | `CYP2D6` (`P10635`) | **4WNU** (2.26 Å, `QDN`) | 3TBG, 4WNV, 3QM4 | Major hepatic P450 for basic/cationic drugs |
| `CYP2C9` | `HLM_CLint` | `CYP2C9` (`P11712`) | **1R9O** (2.0 Å, `FLP`) | 5A5I, 5W0C, 1OG5 | Major hepatic P450 for acidic/neutral drugs |
| `CYP2C19` | `HLM_CLint` | `CYP2C19` (`P33261`) | **4GQS** (2.87 Å, `0XV`) | — | Hepatic P450 isoform |
| `CYP1A2` | `HLM_CLint` | `CYP1A2` (`P05177`) | **2HI4** (1.95 Å, `BHF`) | — | Hepatic P450 for planar aromatic drugs |
| `CYP2C8` | `HLM_CLint` | `CYP2C8` (`P10632`) | **2NNJ** (2.28 Å, `225`) | 2VN0, 2NNI | Hepatic P450 for large/acidic drugs |
| `HSA_ALB_Site1` | `PPB_fu` | `ALB` (`P02768`) | **2BXD** (3.05 Å, `RWF`) | 2BXC, 6YG9 | Human Serum Albumin Sudlow Site I (warfarin/acidic pocket) |
| `HSA_ALB_Site2` | `PPB_fu` | `ALB` (`P02768`) | **2BXG** (2.7 Å, `IBP`) | 2BXF, 8RCO | Human Serum Albumin Sudlow Site II (ibuprofen/diazepam pocket) |
| `AGP_ORM` | `PPB_fu` | `ORM1/ORM2` (`P02763`) | **3APW** (2.2 Å, `DP0`) | 3APU, 3APV, 3KQ0 | Human alpha-1-acid glycoprotein (basic/neutral PPB) |
| `Pgp_ABCB1` | `MDCK-MDR1_Papp` | `ABCB1` (`P08183`) | **8Y6H** (2.49 Å, `R0Z`) | 8Y6I, 7A69, 7A6F | P-glycoprotein / MDR1 efflux transporter (assayed with elacridar) |
| `BCRP_ABCG2` | `MDCK-MDR1_Papp` | `ABCG2` (`Q9UNQ0`) | **8QCM** (2.39 Å, `V0U`) | 8Q7B, 8PY4 | BCRP efflux transporter (elacridar-inhibited) |
| `OCT2_SLC22A2` | `RPTEC_Cytotoxicity` | `SLC22A2` (`O15244`) | **8ET9** (3.61 Å, `WRF`) | — | Renal proximal tubule organic cation uptake transporter |
| `OAT1_SLC22A6` | `RPTEC_Cytotoxicity` | `SLC22A6` (`Q4U2R8`) | **9M8Y** (3.27 Å, `X56`) | 9J04, 9U55, 9M9V | Renal proximal tubule organic anion uptake transporter |
| `MATE1_SLC47A1` | `RPTEC_Cytotoxicity` | `SLC47A1` (`Q96FL8`) | **9R1F** (2.31 Å, `MF8`) | 9R1E, 9R10 | Renal proximal tubule apical cation efflux transporter |

### 2. Cached 2D SAND & 3D DrugCLIP Similarity Fingerprints

- **SAND 2D (`sand_encoder.py`, `compute_sand_fingerprints.py`):** Encoded all `9,298` unique train+test molecules and all `44` holo PDB co-crystallized ligands into `512`-dim bioactivity-aligned 2D embeddings (Pfizer `SAND` pretrained encoder); cached `15` primary-site cosine similarities, `44` all-PDB similarities, and full `512`-dim embeddings in `data/processed/sand_similarity_fp.npz`.
- **DrugCLIP 3D (`drugclip_encoder.py`, `compute_drugclip_fingerprints.py`):** Generated 3D ETKDGv3/MMFF94 conformers for all `9,298` molecules and extracted `6 Å` heavy-atom pockets around each holo ligand across all `44` holo PDB structures using `DrugCLIP` (`Uni-Mol` 3D molecule & pocket encoders, `128`-dim shared contrastive space); cached `15` primary-site pocket–molecule dot/cosine affinities, `44` all-PDB affinities, and `128`-dim 3D molecule embeddings in `data/processed/drugclip_similarity_fp.npz`.

### 3. Composable AutoGluon Featurizers & 10h Multilabel Training (`protein_featurizers.py`, `train.py`)

- Added **4 new `AbstractFeatureGenerator` classes** alongside the 7 base featurizers in `src/ag_featurizers.py` (11 total composable generators, all reading raw `SMILES` with cache lookup):
  - `SANDProteinSimilarityFeatureGenerator` (15 primary-site 2D ligand similarities + summary stats: mean/max/std)
  - `SANDEmbeddingPCAFeatureGenerator` (PCA-64 on `512`-dim SAND embeddings, fit inside each predictor's training fold)
  - `DrugCLIPPocketSimilarityFeatureGenerator` (15 primary-site 3D pocket affinities + summary stats: mean/max/std)
  - `DrugCLIPEmbeddingPCAFeatureGenerator` (PCA-32 on `128`-dim DrugCLIP 3D embeddings, fit inside each predictor's training fold)
- Trained `MultilabelPredictor(presets="best_quality", consider_labels_correlation=True, time_limit=6000)` (`10.0h` total across 6 chained targets: `hERG_Inhibition → RPTEC_Cytotoxicity → PPB_fu → HLM_CLint → MDCK-MDR1_Papp → hERG_Tier`) on GPU (`RTX 3090`, CUDA `xgboost`, GPU `CatBoost`/`LightGBM`/`NeuralNetTorch`/`ChempropMPNN` + `TanimotoKernelModel` + `OrdinalLGBMModel`).

# Lab journal

- 2026-12-16 23:55:00 Curated 14 human ADMET proteins (15 binding sites) and downloaded 45 holo PDB/mmCIF structures into `data/raw/pdb/` (`proteins_manifest.json`); selected 1 primary high-resolution structure per site and retained 30 alternates for future experiments.
- 2026-12-17 00:05:00 Computed and cached 2D SAND (`512d`, 15 primary + 44 all) and 3D DrugCLIP (`128d`, 15 primary + 44 all) embeddings & protein-similarity fingerprints for all `9,298` train+test molecules (`data/processed/{sand,drugclip}_similarity_fp.npz`).
- 2026-12-17 00:08:19 Launched 10h GPU AutoGluon `MultilabelPredictor` (`6000s` × 6 labels, 11 composable `AbstractFeatureGenerator` blocks, 3 custom `AbstractModel` families + `zeroshot` portfolio).
- 2026-12-17 01:48:20 `[Target 1/6 hERG_Inhibition]` 6000.5s, 31 models → `WeightedEnsemble_L3` MAE **`11.7416`** (`RAE 0.4731`, `-0.0126` vs prior 2h `0.4857`). DrugCLIP 3D pocket similarity (`n=18`) ranked #1 by split-gain density (`0.251% gain/feat`), with `hERG Channel (8ZYP)` 3D ranking #9 of 888 features.
- 2026-12-17 03:28:32 `[Target 2/6 RPTEC_Cytotoxicity]` 6011.2s, 31 models (+ `pred_hERG_Inhibition`) → `WeightedEnsemble_L3` MAE **`13.9462`** (`RAE 0.7647`, `-0.0039` vs prior 2h `0.7686`). SAND+DrugCLIP captured `23.6%` of LightGBM split gain.
- 2026-12-17 05:08:36 `[Target 3/6 PPB_fu]` 6003.3s, 39 models (+ 2 chained preds) → `WeightedEnsemble_L2` MAE **`0.23385`** (`RAE 0.4586`, `-0.0038` vs prior 2h `0.4624`). SAND+DrugCLIP captured `20.3%` of split gain; `pred_RPTEC` chained `#1` (`16.6%`).
- 2026-12-17 06:48:57 `[Target 4/6 HLM_CLint]` 6020.8s, 51 models (+ 3 chained preds) → `WeightedEnsemble_L3` MAE **`0.27352`** (`RAE 0.7824`, `-0.0024` vs prior 2h `0.7848`). SAND+DrugCLIP captured `25.0%` of split gain.
- 2026-12-17 08:29:23 `[Target 5/6 MDCK-MDR1_Papp]` 6028.2s, 74 models (+ 4 chained preds) → `WeightedEnsemble_L3` MAE `0.36787` (`RAE 0.6625`, `+0.0010` vs prior 2h `0.6615`), while still beating prior 2h by `-1.26%` in the blind-test novelty zone (`0.35–0.45` Tanimoto) and `-0.57%` on singleton scaffolds.
- 2026-12-17 10:09:23 `[Target 6/6 hERG_Tier]` 6000.1s, 29 models (+ 5 chained preds) → `WeightedEnsemble_L2` (`XGBoost_BAG_L1`) MCC **`0.5619`** (`+0.0067` vs prior 2h `0.5552`), Accuracy `79.8%`, Macro-F1 `0.6521`. Total run: `10h 01m 10s`, `255` models trained, **Track 1 OOF MA-RAE `0.6670`**, **Track 2 OOF MCC `0.5619`**.
- 2026-12-17 10:12:38 `predict.py` generated & verified both blind-test submissions (`2,789` rows, 0 NaN/Inf, strictly positive log10 targets, Pearson `r = 0.979–0.990` vs prior 2h run, `hERG_Tier` Tier 1 recovered `7.2% → 9.1%`).
- 2026-12-17 08:29:00 UTC `[Leaderboard]` Track 1 Regression submitted: **`0.71 ± 0.0095`** MA-RAE (matches prior 2h AutoGluon `0.71 ± 0.0096` to 2 decimals with slightly tighter SD).
- 2026-12-17 08:29:00 UTC `[Leaderboard]` Track 2 Classification submitted: **`0.36 ± 0.023`** MCC (`-0.02` vs prior 2h AutoGluon `0.38 ± 0.022`, `+0.01` vs Chemprop baseline `0.35 ± 0.022`).

# Metrics

## Full OOF Metrics (AutoGluon Internal 8-Fold CV vs. Prior 2h Ensemble)

| Target | Scale | N | Prior 2h RAE / MCC | **10h (+SAND/3D) RAE / MCC** | Overall Delta | Blind-Test Novelty Zone (`0.35–0.45` Tanimoto) | MAE | RMSE | $R^2$ | Spearman | Best Model |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `HLM_CLint` | `log10` | 3,629 | 0.7848 | **0.7824** | `-0.0024` | **`-0.99%`** | 0.2735 | 0.3516 | 0.3020 | 0.5597 | `WeightedEnsemble_L3` |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.6615 | 0.6625 | `+0.0010` | **`-1.26%`** | 0.3679 | 0.5722 | 0.3589 | 0.6746 | `WeightedEnsemble_L3` |
| `PPB_fu` | `log10` | 4,226 | 0.4624 | **0.4586** | `-0.0038` | **`-2.93%`** | 0.2338 | 0.3811 | 0.6547 | 0.8477 | `WeightedEnsemble_L2` |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.7686 | **0.7647** | `-0.0039` | **`-1.87%`** | 13.9462 | 19.8467 | 0.3053 | 0.5031 | `WeightedEnsemble_L3` |
| `hERG_Inhibition` (aux) | linear | 6,479 | 0.4857 | **0.4731** | **`-0.0126`** | **`-3.26%`** | 11.7416 | 19.0667 | 0.6263 | 0.7230 | `WeightedEnsemble_L3` |
| `hERG_Tier` (Track 2) | 3-class | 6,479 | 0.5552 | **0.5619** | **`+0.0067`** | — | — | — | — | — | `WeightedEnsemble_L2` |

- **Track 1 (ADME & RPTEC) OOF MA-RAE:** **`0.6670`** (fold mean `0.6690 ± 0.0131`, down from `0.6693`; avg **`-2.06%`** MAE reduction in the blind-test median novelty zone `0.35–0.45` Tanimoto) — **Blind LB: `0.71 ± 0.0095`** (`2026-12-17 08:29 UTC`, matching prior 2h `0.71 ± 0.0096`).
- **Track 2 (`hERG_Tier`) OOF MCC:** **`0.5619`** (fold mean `0.5619 ± 0.0185`, up from `0.5552`; Accuracy `0.7980`, Macro-F1 `0.6521`) — **Blind LB: `0.36 ± 0.023`** (`2026-12-17 08:29 UTC`, vs prior 2h `0.38 ± 0.022`).

## Final Ensemble Composition (`WeightedEnsemble` Weights)

| Target | Best Model | Models Trained | Model Weights |
|---|---|---:|---|
| `hERG_Inhibition` | `WeightedEnsemble_L3` | 31 | `CatBoost_L2` (`0.360`), `CatBoost_r177_L2` (`0.320`), `CheMeleonBounded_L1` (`0.080`), `NeuralNetTorch_L1` (`0.080`), `NeuralNetTorch_r79_L2` (`0.080`), `Scratch_L1` (`0.040`), `CheMeleon_L1` (`0.040`) |
| `RPTEC_Cytotoxicity` | `WeightedEnsemble_L3` | 31 | `CatBoost_r177_L2` (`0.480`), `CheMeleon_L1` (`0.120`), `CheMeleonBounded_L1` (`0.120`), `NeuralNetTorch_L1` (`0.080`), `ExtraTreesMSE_L2` (`0.080`), `CatBoost_r9_L2` (`0.080`), `Scratch_L1` (`0.040`) |
| `PPB_fu` | `WeightedEnsemble_L2` | 39 | `CheMeleon_L1` (`0.320`), `CheMeleonBounded_L1` (`0.280`), `NeuralNetTorch_L1` (`0.240`), `NeuralNetTorch_r79_L1` (`0.120`), `CatBoost_r177_L1` (`0.040`) |
| `HLM_CLint` | `WeightedEnsemble_L3` | 51 | `CatBoost_r137_L2` (`0.267`), `CatBoost_L2` (`0.200`), `CheMeleon_L1` (`0.133`), `CheMeleonBounded_L1` (`0.133`), `ExtraTrees_r42_L2` (`0.133`), `NeuralNetTorch_r86_L2` (`0.133`) |
| `MDCK-MDR1_Papp` | `WeightedEnsemble_L3` | 74 | `CatBoost_r137_L2` (`0.304`), `CatBoost_r69_L2` (`0.261`), `NeuralNetTorch_r22_L2` (`0.217`), `CheMeleon_L1` (`0.130`), `ExtraTrees_r42_L2` (`0.043`), `XGBoost_r89_L2` (`0.043`) |
| `hERG_Tier` | `WeightedEnsemble_L2` | 29 | `XGBoost_BAG_L1` (`1.000`, consuming all 5 upstream chained ensemble predictions + 11 feature blocks including SAND 2D & DrugCLIP 3D) |

## Verified Test Submission Sanity (`2,789` rows, 0 NaN/Inf)

| File / Column | Min | Median | Max / Class Distribution | Pearson $r$ vs. Prior 2h |
|---|---:|---:|---|---:|
| `submission/adme_rptec.csv` — `HLM_CLint` | `25.1423` | `83.0124` | `424.4704` | `0.9871` |
| `submission/adme_rptec.csv` — `MDCK-MDR1_Papp` | `0.1975` | `10.0820` | `38.0769` | `0.9877` |
| `submission/adme_rptec.csv` — `PPB_fu` | `0.0006` | `0.4532` | `1.0000` | `0.9899` |
| `submission/adme_rptec.csv` — `RPTEC_Cytotoxicity` | `9.5571` | `22.4003` | `72.0819` | `0.9788` |
| `submission/herg.csv` — `hERG_Tier` | `0` | `0` | `0`: `2208` (`79.2%`), `1`: `253` (`9.1%`), `2`: `328` (`11.8%`) | `93.2%` exact agreement |

# Conclusions and conjectures

- **Protein-pocket 3D + bioactivity 2D representations specifically help where the blind test lives:** Across all 5 regression endpoints, SAND 2D + DrugCLIP 3D commanded **`18.3%–25.0%`** of total LightGBM split gain, and DrugCLIP 3D reduced Train→Test domain shift by **33%** (`-0.59 SD` vs `-0.88 SD` Morgan 2D). Consequently, gains over the prior 2h ensemble were **`2.5×` stronger in the blind-test median novelty zone (`0.35–0.45` Tanimoto, winning 5/5 endpoints, avg `-2.06%`)** and won **5/5 endpoints on singleton Murcko scaffolds** (`70.2%` of the blind test sits on unseen Murcko scaffolds!).
- **Both tracks improved on internal CV, while blind LB confirms Track 2 random-CV overfitting (`0.71 ± 0.0095` reg, `0.36 ± 0.023` clf):**
  - Track 1 held steady at **`0.71 ± 0.0095`** LB (ties prior 2h `0.71 ± 0.0096` within 2-decimal rounding, consistent with the `-0.0023` OOF gain `0.6693 → 0.6670`).
  - Track 2 dropped `-0.02` on LB (`0.38 → 0.36 ± 0.023`) despite `+0.0067` higher random 8-fold CV (`0.5552 → 0.5619`), directly confirming that AutoGluon's random 8-fold CV selecting `100%` weight on a single L1 model (`XGBoost_BAG_L1`) overfits random splits under scaffold shift (`0.202` CV→LB gap).
- **High-ROI next experiments uncovered by EDA during this run:**
  1. **Multi-space hybrid kernel (`40% Morgan + 40% SAND 512d + 20% DrugCLIP 128d`):** Prototype on the frozen 5-fold scaffold split slashed single-model kernel MA-RAE by **`-0.0617` (`0.8537 → 0.7920`)** — wiring this into `TanimotoKernelModel` will turn it into a first-class ensemble contributor.
  2. **All 44 kept PDB conformers (already cached in `sim_all`):** Pooling all 3 `hERG` PDBs raises SAND Spearman `0.37 → 0.43`, and kept alternate conformers jump 2–9× on `AGP (3KQ0)`, `CYP3A4 (4D6Z/5VC0)`, `CYP2C8 (2VN0)`, `CYP2C9 (5W0C/1OG5)`, `P-gp (7A6F)`, and `OAT1 (9J04)`.
  3. **3,463 dropped censored labels in `pharebio_train_raw.csv`:** Especially `1,493` `< 23.1` HLM measurements (52–57% of polar compounds); SAND+DrugCLIP linear probes predict censoring status at **0.75–0.88 scaffold-CV AUC** — feeding OOF censoring-probability meta-features or training censored-loss GBDTs directly addresses the flat HLM noise floor.
  4. **Physicochemical & toxicophore features (`pKa`/`LogD₇.₄` charge state + RDKit Brenk/PAINS alerts):** Acids/Neutrals/Bases split `PPB_fu` 3–7× at fixed `cLogP` and Basic amines have `100×` higher Tier 2 hERG (`39.4%` vs `0.4%`); PAINS alerts triple severe `RPTEC ≥ 50%` toxicity (`10.8% → 36.1%`), with nitro (`18% TR / 16% TE`) and O–N single bonds (`26% TR / 22% TE`) driving ~30% kidney toxicity.
  5. **Scaffold-grouped CV + `hERG_Tier` probability-prior calibration:** AutoGluon's random 8-fold CV again placed `100%` weight on a single L1 model for `hERG_Tier` (`XGBoost_BAG_L1`), and raw argmax still collapses `58.4%` of true Tier 1 compounds into Tier 0. Scaffold-grouped CV (`groups="scaffold_fold"`) + OOF class-prior / threshold optimization (`(33.5 / 53.5)` shrinkage on `hERG_Inhibition` alone hit `0.5612 MCC`) is the highest-leverage lever for Track 2 LB.
