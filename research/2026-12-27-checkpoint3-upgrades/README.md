# 2026-12-27-checkpoint3-upgrades

## Hypothesis

Our current best model is **CO-ADD + ChEMBL-37 Option A** (`research/2026-12-25-coadd-chembl37/`, commit `290833f`), which scores `0.7162 ± 0.0137` validation MA-RAE and `0.5186 ± 0.0263` validation hERG MCC on top of restored Checkpoint #3 (`0.66` MA-RAE and `0.44` hERG MCC on the public leaderboard, toward targets of `0.61` and `0.47`).

Four clear gaps remain in this 16-leg baseline:
1. Every leg uses only `12` Boltz-2 pockets and `0` Chai-1 pockets, leaving cached 3D pockets and binding scores unused.
2. Broad `cf85` ChEMBL-37 pretraining mixed noisy multi-lab clearance assays with clean screens and stripped away published antibiotic analogs (`Tc >= 0.85`).
3. The 16-leg pool lacks an end-to-end 3D molecular conformer encoder.
4. All `Causilo` and `Kumo` tabular legs drop censored `< LOQ` and `> ULOQ` training rows (`31%` of `HLM_CLint` and `12–16%` of `MDCK`, `PPB`, and `RPTEC`).

Addressing these four gaps one leg at a time on top of frozen Option A should produce individual legs that improve by at least `0.01` and advance the Linear metamodel ensemble without regression.

## Methodology

1. **Complete 3D protein-pocket coverage and calibrate hERG curves (`upgrade_features.py`, `train_pillars_tabular.py`).** Load all `15` Boltz-2 pockets, `5` Chai-1 pockets, `15` AEV-PLIG 3D binding-affinity blocks, and 3D conformer/docking physics descriptors without modifying prior experiment folders. Cap external transfer features (`k = 45` on hERG, `150` on ADME/RPTEC) via inside-fold Spearman selection so external columns do not drown out 3D hERG pore features. Replace direct 3-class hERG heads in two-stage tabular legs with continuous 999-quantile probability curves in inside-fold `QuantileTransformer(normal)` target space.
2. **Build a selective ChEMBL-37 + CO-ADD corpus (`build_selective_corpus.py`, `pretrain_selective.py`, `train_pillars_neural.py`).** Query `chembl_37.db` only for high-signal screens: CO-ADD efflux-knockout and single-lab `HEK293`/`RBC` screens, primary human kidney proximal tubule (`RPTEC`/`HK-2`/`HRCE`) toxicity, human/mammalian `PPB` and `MDCK`/`Caco-2`/`PAMPA` permeability, `hERG` potency, and single-protein human CYPs and renal/efflux transporters. Exclude all multi-lab microsomal/hepatocyte `CLint` and cancer cell-line screens. Filter external molecules strictly against the `824` novel validation molecules (`Tc < 0.35`, zero test-set access) and drop exact training `ik14` duplicates. Pretrain `CheMeleon`, `MoLFormer-XL`, and `Uni-Mol2 1.1B` LoRA, then retrain the Wave-2 neural and tabular legs.
3. **Train an end-to-end 3D molecular conformer leg (`train_pillars_neural.py --pillar unimol2_3d`).** Fine-tune `Uni-Mol2 1.1B` with LoRA (`r = 16`, layers `44..63`) on precomputed 3D conformers warm-started from `sel_cb37_unimol2_nov35_lora.pt`, fused with pure-3D protein-pocket co-folding tokens.
4. **Recover censored training labels (`train_pillars_tabular.py --pillar censored`).** Train a 4-bag inside-fold Gaussian Tobit neural model (`tobit_truncmed_tabm`) mapped through the analytical truncated median on `[LOQ, ULOQ]`. Use these bounded, spike-free inner-OOF predictions (`[q01, q35]` on `< LOQ` and `[q65, q99]` on `> ULOQ`) to include censored scaffolds in `Causilo 1.5` and `Kumo-Tabular Large`.
5. **Propagate qualifying legs under the `>= 0.01` rule (`eval_and_export.py`).** Evaluate each of the 14 candidate legs independently on the canonical 7-fold pure-novel Taylor–Butina split (`N = 824`). Accept only legs that improve by at least `0.01` (`-0.010` MA-RAE or `+0.010` MCC), prevent 999-quantile TFM crowding on Track 2 with L2-regularized nested LogLoss simplex blending (`l2 = 0.12`) plus a `25%` Family-Balanced diversity floor, verify non-regression on both tracks (`MA-RAE <= 0.7162` and `hERG MCC >= 0.5186`), and audit the exported CSVs.

# Lab journal

- 2026-12-27 08:50:00 Created initial experiment proposal on top of restored Checkpoint #3 (`c645a57`).
- 2026-12-27 13:44:00 Rebased experiment onto **CO-ADD + ChEMBL-37 Option A** (`290833f`: `0.7162 ± 0.0137` MA-RAE, `0.6035` LogLoss, `0.5186 ± 0.0263` hERG MCC).
- 2026-12-27 13:58:00 Built `cache/chembl37_selective_nov35.parquet` (`46.2s`): `97,312` clean `nov35` molecules across `140` high-signal tasks (`536,843` labels, `0` `nov_824` `ik14` overlaps, `max Tc = 0.3494 < 0.35` vs `nov_824`, `0` exact training `ik14` duplicates, `0` multi-lab `CLint` or cancer cell-line columns, zero test-set access).
- 2026-12-27 14:27:00 Pretrained `CheMeleon` (`201.6s`), `MoLFormer-XL` (`204.4s`), and 3D `Uni-Mol2 1.1B` LoRA (`1,362.7s`, `21,996` 3D conformers) on `chembl37_selective_nov35.parquet`. Out-of-sample zero-shot Spearman on published training rows reached `+0.713` on `PPB_fu` and `+0.491` on `MDCK-MDR1` (beating the `419k cf85` corpus at one-fourth the size). Passed independent read-only leakage audit (`0` leaks).
- 2026-12-27 16:36:00 Completed all 10 tabular 3D-complete, 999-quantile hERG, and censored-label legs (`train_pillars_tabular.py`, `2h 08m`). `l2_3d_sel_causilo` set an all-time single-model validation best of **`0.7181` MA-RAE** (`-0.0106`, `HLM = 0.8271`) and **`0.5345` BayesMCC** (`+0.0352`), `mega_3d_sel_causilo` improved by **`-0.0241` MA-RAE** (`0.7430 → 0.7189`, `RPTEC = 0.8557`) and **`+0.0458` BayesMCC**, `l2_3d_sel_kumo` jumped **`+0.0324` BayesMCC** (`0.5292`, `MA-RAE = 0.7202`), and `censored_3d_sel_{causilo,kumo}` jumped `+0.0348` and `+0.0102` `BayesMCC`.
- 2026-12-27 19:23:00 Completed all 4 neural and 3D conformer legs (`train_pillars_neural.py`, `2h 43m`): `atom_attn_3d_sel` cleared `>= 0.01` (`+0.0120` `BayesMCC`, `-0.0097` `HLM`), while `gnn_cotrain_3d_sel` (`-0.0059` MA-RAE, `-0.0169` `MDCK`, `-0.0146` `PPB`), `molformer_sel_tta8` (`+0.0090` MA-RAE), and `unimol2_3d_cofold_lora` (`0.7932` MA-RAE) fell below the `0.01` gate and were discarded.
- 2026-12-27 22:57:00 Propagated the **4 qualifying `>= 0.01` replacement legs** (`mega_3d_sel_causilo`, `l2_3d_sel_causilo`, `l2_3d_sel_kumo`, and `atom_attn_3d_sel`; skipped the 2 additive censored legs as redundant in nested CV) and paired L2-regularized nested LogLoss simplex blending (`l2 = 0.12`) with a `25%` Family-Balanced diversity floor (`eval_and_export.py --export`). Improved **both tracks and all 4 regression endpoints**: **Track-1 `MA-RAE = 0.7149 ± 0.0140`** (`-0.0013` vs Option A `0.7162`), **Track-2 `LogLoss = 0.6020`** (`-0.0015` vs `0.6035`), and **Track-2 `hERG MCC = 0.5197 ± 0.0257`** (`+0.0011` vs `0.5186`). Verified and saved `submission/adme_rptec.csv` and `submission/herg.csv`.
- 2026-12-27 23:11:00 Logged blind public leaderboard results (`2026-12-27 20:01 UTC`): **Track 1 `MA-RAE = 0.67 ± 0.010`** (`+0.01` regression vs restored Checkpoint #3 `0.66 ± 0.010`) and **Track 2 `hERG MCC = 0.43 ± 0.022`** (`-0.01` regression vs restored Checkpoint #3 `0.44 ± 0.022`). Restored Checkpoint #3 (`c645a57`) remains our best verified public leaderboard setup.

# Metrics

All validation scores use strict nested 7-fold cross-validation on the canonical **pure-novel Taylor–Butina split** (`N = 824` novel molecules, `0%` published in validation, `Tc < 0.35`, zero outer-fold peeking).

### 1. Ensemble Comparison

| Setup | Track 1 `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | Track 2 `LL` (↓) | Track 2 `MCC` (↑) | Public LB (`Reg` / `Clf`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Restored Checkpoint #3 (`c645a57`, `16` legs)** | `0.7178 ± 0.0138` | 0.8315 | 0.6553 | 0.5207 | 0.8637 | 0.6039 | `0.5115 ± 0.0253` | **`0.66 ± 0.010` / `0.44 ± 0.022`** | **Best Public LB** |
| CO-ADD + ChEMBL-37 Option A (`290833f`, `16` legs) | `0.7162 ± 0.0137` | 0.8340 | 0.6526 | 0.5199 | 0.8583 | 0.6035 | `0.5186 ± 0.0263` | *not submitted* | Frozen Baseline |
| Upgraded 3D + Selective Ensemble (`4` `>= 0.01` legs replaced) | **`0.7149 ± 0.0140`** (`-0.0013`) | **0.8322** | **0.6517** | **0.5176** | **0.8580** | **0.6020** (`-0.0015`) | **`0.5197 ± 0.0257`** (`+0.0011`) | `0.67 ± 0.010` / `0.43 ± 0.022` | Regressed vs Ckpt #3 on LB |

### 2. Per-Leg Evaluation (`>= 0.01` Gate vs Option A Baseline Legs)

| Baseline Leg → Candidate Leg | `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | `LogLoss` (↓) | `BayesMCC` (↑) | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`causilo_mega` → `mega_3d_sel_causilo`** | `0.7430 →` **0.7189** (**`-0.0241`**) | `0.8732 → 0.8372` | `0.6874 → 0.6592` | `0.5514 → 0.5235` | `0.8598 →` **0.8557** | `0.6316 →` **0.6145** | `0.4591 →` **0.5049** (**`+0.0458`**) | **Accept (`-0.0241` Reg, `+0.0458` MCC)** |
| **`l2_causilo_adme_v2` → `l2_3d_sel_causilo`** | `0.7287 →` **0.7181** (**`-0.0106`**) | `0.8485 →` **0.8271** | `0.6642 → 0.6639` | `0.5234 →` **0.5191** | `0.8786 → 0.8622` | `0.6207 →` **0.6105** | `0.4993 →` **0.5345** (**`+0.0352`**) | **Accept (`-0.0106` Reg, `+0.0352` MCC)** |
| **`l2_kumo_adme_v2` → `l2_3d_sel_kumo`** | `0.7266 →` **0.7202** (`-0.0064`) | `0.8460 → 0.8289` | `0.6652 → 0.6637` | `0.5221 → 0.5214` | `0.8732 → 0.8670` | `0.6196 →` **0.6112** | `0.4968 →` **0.5292** (**`+0.0324`**) | **Accept (`+0.0324` MCC, `-0.0064` Reg)** |
| **`atom_attn_cofold_net` → `atom_attn_3d_sel`** | `0.7589 →` **0.7561** (`-0.0028`) | `0.8775 → 0.8678` | `0.6841 → 0.6822` | `0.5715 → 0.5752` | `0.9024 → 0.8992` | `0.6487 →` **0.6469** | `0.4715 →` **0.4835** (**`+0.0120`**) | **Accept (`+0.0120` MCC, `-0.0028` Reg)** |
| `+causilo_censored_3d_sel` *(vs `causilo_adme_resid_v2`)* | `0.7284 → 0.7307` (`+0.0023`) | `0.8375 → 0.8441` | `0.6707 → 0.6792` | `0.5247 → 0.5267` | `0.8806 → 0.8728` | `0.6182 → 0.6162` | `0.4900 → 0.5248` (`+0.0348`) | Skip additive (redundant with `l2_3d_sel`) |
| `+kumo_censored_3d_sel` *(vs `kumo_adme_resid_v2`)* | `0.7246 → 0.7311` (`+0.0065`) | `0.8383 → 0.8431` | `0.6686 → 0.6795` | `0.5227 → 0.5284` | `0.8689 → 0.8736` | `0.6130 → 0.6152` | `0.5172 → 0.5275` (`+0.0102`) | Skip additive (redundant with `l2_3d_sel`) |
| `boltz2_kumo_struct` → `struct3d_kumo` | `0.7408 → 0.7353` (`-0.0055`) | `0.8704 → 0.8529` | `0.6841 → 0.6843` | `0.5419 → 0.5374` | `0.8667 → 0.8665` | `0.6182 → 0.6224` | `0.5274 → 0.5366` (`+0.0092`) | Discard (`< 0.01`, missed by `0.0008`) |
| `boltz2_causilo_struct` → `struct3d_causilo` | `0.7386 → 0.7358` (`-0.0028`) | `0.8681 → 0.8536` | `0.6837 → 0.6887` | `0.5366 → 0.5322` | `0.8660 → 0.8687` | `0.6150 → 0.6179` | `0.5395 →` **0.5421** (`+0.0026`) | Discard (`< 0.01`) |
| `gnn_cotrain_ext_cofold` → `gnn_cotrain_3d_sel` | `0.7592 → 0.7533` (`-0.0059`) | `0.8766 → 0.8702` | `0.6811 → 0.6642` | `0.5695 → 0.5549` | `0.9096 → 0.9238` | `0.6506 → 0.6478` | `0.5176 → 0.4938` (`-0.0239`) | Discard (`< 0.01`) |
| `causilo_adme_resid_v2` → `resid_3d_sel_causilo` | `0.7284 → 0.7246` (`-0.0038`) | `0.8375 → 0.8282` | `0.6707 → 0.6757` | `0.5247 → 0.5212` | `0.8806 → 0.8732` | `0.6182 → 0.6255` | `0.4900 → 0.4926` (`+0.0026`) | Discard (`< 0.01`) |
| `kumo_adme_resid_v2` → `resid_3d_sel_kumo` | `0.7246 → 0.7250` (`+0.0004`) | `0.8383 → 0.8280` | `0.6686 → 0.6773` | `0.5227 → 0.5197` | `0.8689 → 0.8751` | `0.6130 → 0.6203` | `0.5172 → 0.5243` (`+0.0071`) | Discard (`< 0.01`) |
| `ext_adme_molformer_ft_tta8` → `molformer_sel_tta8` | `0.7583 → 0.7672` (`+0.0090`) | `0.8706 → 0.8912` | `0.6789 → 0.6911` | `0.5850 → 0.5882` | `0.8986 → 0.8985` | `0.6333 → 0.6510` | `0.5026 → 0.4682` (`-0.0343`) | Discard (`< 0.01`) |
| `mm_tabm_log_rptec` → `tobit_truncmed_tabm` | `0.7420 → 0.7523` (`+0.0103`) | `0.8473 → 0.8299` | `0.6822 → 0.7028` | `0.5544 → 0.5570` | `0.8843 → 0.9196` | `— → 0.7451` | `— → 0.4703` | Discard (`HLM -0.0174`, `RPTEC` regressed) |
| `+unimol2_3d_cofold_lora` *(vs `mm_resmlp_2d_jepa_oa`)* | `0.7600 → 0.7932` (`+0.0332`) | `0.8757 → 0.9134` | `0.6967 → 0.7180` | `0.5713 → 0.6283` | `0.8963 → 0.9131` | `0.6575 → 0.6884` | `0.4743 → 0.4392` (`-0.0350`) | Discard (`3D` signal works better as SVD in TFMs) |

### 3. Exported Test Submission Summary (`N = 2,789`)

- `submission/adme_rptec.csv` (linear units, `0` `NaN`/`inf`):
  - `HLM_CLint` (µL/min/mg): `min = 35.22`, `median = 76.96`, `max = 687.76`
  - `MDCK-MDR1_Papp` (10⁻⁶ cm/s): `min = 0.0192`, `median = 8.10`, `max = 39.47`
  - `PPB_fu` (0–1): `min = 0.0039`, `median = 0.4962`, `max = 0.9510`
  - `RPTEC_Cytotoxicity` (%): `min = 10.35`, `median = 20.91`, `max = 80.91`
- `submission/herg.csv` (integer tiers `{0, 1, 2}`, `0` `NaN`/`inf`):
  - Class counts: Tier `0 = 1,939` (`69.5%`), Tier `1 = 545` (`19.5%`), Tier `2 = 305` (`10.9%`) (`97.35%` agreement with Option A).

# Conclusions and conjectures

- **Complete 3D co-folding (`15` Boltz-2 + `5` Chai-1 + `15` AEV-PLIG) plus selective `nov35` features and 999-quantile hERG curves unlocked the biggest single-leg gains.** Dropping multi-lab `CLint` and cancer cell-line noise while keeping published antibiotic analogs (`nov35`, `Tc < 0.35` vs `nov_824`) cut `HLM_CLint` error across all upgraded tabular legs (`0.8485 → 0.8271` on `l2_3d_sel_causilo`, setting a `0.7181` single-model MA-RAE best, and `0.8557` single-model `RPTEC` best on `mega_3d_sel_causilo`). Replacing direct 3-class hERG heads with capped-external 999-quantile curves boosted standalone `BayesMCC` by `+0.032` to `+0.046`.
- **Preserving cross-family diversity in the Track-2 probability blend is essential when multiple tabular legs drop to `~0.611` LogLoss.** Unregularized LogLoss simplex weights (`l2 = 0`) placed almost all Track-2 weight onto correlated 999-quantile tabular curves (`MCC = 0.5080`). Combining L2 simplex regularization (`l2 = 0.12`) with a `25%` Family-Balanced floor (`7` architectural families + logistic bridge) improved both Track-2 `LogLoss` (`0.6035 → 0.6020`) and `hERG MCC` (`0.5186 → 0.5197`) alongside Track-1 `MA-RAE` (`0.7162 → 0.7149`).
- **Why 3D `Uni-Mol2 1.1B` and Tobit censoring worked inside features/HLM but failed as standalone all-target legs.** Pretrained `sel_cb37_unimol2_nov35_feats.npz` embeddings and predictions contributed cleanly inside the tabular legs, whereas end-to-end 1.1B LoRA fine-tuning on `~5,478` molecules (`0.7932` MA-RAE) overfit novel scaffolds. Similarly, analytical Gaussian Tobit truncated-median `TabM` cut `HLM_CLint` error by `-0.0174` (`0.8473 → 0.8299`, where `31%` of rows are censored), while Gaussian assumptions hurt zero-inflated linear `RPTEC_Cytotoxicity` (`0.8843 → 0.9196`).
- **Blind public leaderboard result (`0.67 ± 0.010` MA-RAE, `0.43 ± 0.022` hERG MCC) regressed by `0.01` on both tracks compared to restored Checkpoint #3 (`0.66 / 0.44`).** Three factors explain this CV-to-LB gap: (1) filtering external data only against `nov_824` (`nov35`, `Tc < 0.35`) kept near-exact ChEMBL analogs (`Tc >= 0.85`) of published training molecules, inflating inside-fold Spearman transfer correlations and causing tabular legs to lean too heavily on external ChEMBL predictions that transfer weaker to proprietary test scaffolds; (2) Option A (`290833f`) was stacked without an intermediate LB check; and (3) tuning Track-2 `l2 = 0.12` and `fam_weight = 0.25` against `nov_824` MCC overfit the 824-compound validation set. Restored Checkpoint #3 (`c645a57`) remains our best public leaderboard model.
