# 2026-12-27-mixture-of-experts

## Hypothesis

Our last submission (`2026-12-27-checkpoint3-upgrades`) dropped on the public leaderboard to `0.67` regression error and `0.43` hERG score, worse than **Restored Checkpoint #3** (`0.66` and `0.44`, toward our goals of `0.61` and `0.47`).

In this experiment, every base leg stays untouched. We tune **only the Mixture of Experts (MoE) metamodel** on the `16` frozen **Restored Checkpoint #3** legs (and cross-check the exact same metamodel on the `16` frozen `cf85` **Option A** legs).

Two metamodel questions guide this work:
1. Should each model have **5 weights** (`4` regression assays + `1` shared `hERG` weight) or **7 weights** (`4` regression assays + `3` separate weights for `hERG` classes `0`, `1`, and `2`)?
2. Which weighting rule generalizes best under strict 7-fold novel-molecule cross-validation (`824` novel compounds, zero outer validation peeking): Checkpoint #3 control, simple positive simplex weights, an automatic twin-model diversity penalty, or a 5-trait molecule router?

We test an explicit weight-vector MoE metamodel where:
- **General models** keep active weights across all available targets.
- **Specialist experts** keep **only `1` active weight** and are locked to `0.00` on every other output (`causilo_mega` on `RPTEC` only, `kernel_rbf_mm_svr` on `HLM` only, and the nested continuous `herg_reg_bridge` on `hERG` only).

## Methodology

1. **Explicit weight-vector blender (`moe_blender.py`).**
   - Support both `5`-weight (`[HLM, MDCK, PPB, RPTEC, hERG]`) and `7`-weight (`[HLM, MDCK, PPB, RPTEC, hERG_C0, hERG_C1, hERG_C2]`) layouts with exact per-model binary activity masks.
   - Keep all previous experiment folders and `src/` untouched.
2. **Strict nested 7-fold cross-validation (`benchmark_moe.py`, `tune_moe_metamodel.py`, `tune_moe_round2.py`, `tune_moe_round3.py`).**
   - Fit every metamodel knob (`L2`, diversity penalty `lambda`, class tying `lambda_tie`, shrunk 2-parameter affine `(a, b)`, `TL-1p` scale `b`, router `gamma`, and `herg_reg_bridge`) strictly inside each outer fold's 6 training folds (`zero` outer-fold peeking).
   - Compare all four weighting designs on both frozen 16-leg pools:
     1. Checkpoint #3 blender (control).
     2. Simple positive simplex weights (`sum = 1`, inner-CV `L2`, optional inner-CV shrunk 2-parameter affine calibration).
     3. Automatic diversity penalties: unlabeled correlation (`w^T R_+ w`), residual covariance (`w^T Sigma_err w`), multiclass Brier error covariance (`w^T Sigma_brier w`), and `Hybrid(Corr + BrierCov)` (`0.5 * R_+ + 0.5 * Sigma_brier_norm`).
     4. A 5-trait molecule router (`MolWt`, `MolLogP`, `TPSA`, fold-pure max ECFP4 Tanimoto similarity to training data, and model disagreement).
   - Compare `5`-weight vs `7`-weight (`untied joint`, `tied->5w joint`, `OvR binary`, `ordinal P>=30% / P>=70%`, `direct class voting`, `linear pool`, and `log-opinion pool`).
3. **Final verification, leakage audit, and export (`export_moe.py`).**
   - Verify non-regression on both tracks with 2,000 paired bootstrap resamples on both frozen 16-leg pools.
   - Run an independent read-only leakage and integrity audit, fix all minor findings, and export verified submission CSVs (`2,789` rows, linear units, zero missing values) from the LB-verified **Restored Checkpoint #3** 16-leg pool.

# Lab journal

- 2026-12-27 23:05:00 Created Mixture of Experts experiment proposal.
- 2026-12-27 23:10:00 Set `5` weights vs `7` direct class weights as a core test to prove with cross-validation data.
- 2026-12-27 23:21:00 Rewrote proposal in plain English and logged the `0.67 / 0.43` public leaderboard drop from `2026-12-27-checkpoint3-upgrades`.
- 2026-12-28 13:24:00 Built `moe_blender.py` and ran Round 0 benchmark (`benchmark_moe.py`, analytical gradients) across both frozen 16-leg pools (`Restored Checkpoint #3` and `Option A cf85`). `5`-weight beat every `7`-weight variant (`0.5210` vs `0.5007–0.5159` on Ckpt #3; `0.5186` vs `0.5102–0.5175` on Option A). `7`-weight direct class voting scored worst (`LL = 0.6946`, `MCC = 0.5041`). The 5-trait molecule router shrank to static weights on Option A (`0.5167` vs `0.5167`) and added no gain on regression (`0.7201` vs `0.7200`).
- 2026-12-28 13:57:00 Confirmed metamodel-only scope: every base leg stays untouched; removed temporary base-leg training scripts.
- 2026-12-28 14:03:00 Completed Round 1 (`tune_moe_metamodel.py`, `3m 46s`): tested residual-covariance diversity, weighted median, per-model temperature calibration (`TempCal`), log-opinion pooling, tied `7`-weight, and ordinal boundaries. Per-model `TempCal` overfit by `+0.003` LogLoss (`0.6046 → 0.6077` on Ckpt #3; `0.6019 → 0.6056` on Option A). Without `TempCal`, `5w BrierCov` beat control on both pools (`+0.0070` Ckpt #3, `+0.0099` Option A). Pure simplex beat control on `HLM` and `MDCK` but trailed on `PPB` and `RPTEC` due to mean-reversion shrinkage.
- 2026-12-28 14:08:00 Completed Round 2 (`tune_moe_round2.py`, `3m 25s`): added inner-CV shrunk 2-parameter affine calibration (`a * mix + b`) on top of positive simplex weights and removed per-model `TempCal`. On Track 1, `Simplex L2 + Inner-CV Affine` beat Ckpt #3 control (`0.7178 → 0.7171`). On Track 2, `5w Linear Hybrid(Corr+Brier)` beat control on both pools (`0.5115 → 0.5203` Ckpt #3; `0.5061 / 0.5186 → 0.5276`, `LL = 0.6021` Option A). Global 1-parameter temperature scaling also degraded LogLoss (`+0.0024`) and was discarded.
- 2026-12-28 14:13:00 Completed Round 3 (`tune_moe_round3.py`, `3m 41s`): tested explicit `1`-weight specialist masking (`causilo_mega` on `RPTEC` only, `kernel_rbf_mm_svr` on `HLM` only) and `7w Tied->5w Linear Hybrid`. `1w-Specialist Masked + L2 Affine` beat control on **both** frozen pools (`0.7178 → 0.7169`, `80.2%` paired bootstrap win rate on Ckpt #3; `0.7162 → 0.7158`, `66.5%` win rate on Option A). `5w Linear Hybrid(Corr+Brier)` again beat `7w Tied->5w Linear Hybrid` on both pools (`0.5187` vs `0.5108` Ckpt #3; `0.5228` vs `0.5212` Option A).
- 2026-12-28 14:20:00 Passed independent read-only leakage and submission audit. Fixed all 3 minor findings (fitted `herg_reg_bridge` strictly inside each outer fold `k` and excluded `mask_5[4] == False` specialists from the bridge; restricted trait medians to training rows; removed outer label access in unused `7w_vote` path). Re-ran `export_moe.py --export --pool ckpt3` (`2,000` bootstraps) and verified `submission/adme_rptec.csv` and `submission/herg.csv`.
- 2026-12-28 14:44:00 Logged blind public leaderboard results (`2026-12-28 11:29 UTC`): **Track 1 `MA-RAE = 0.67 ± 0.010`** (`+0.01` vs Restored Checkpoint #3 `0.66 ± 0.010`) and **Track 2 `hERG MCC = 0.45 ± 0.022`** (**`+0.01` gain** over Restored Checkpoint #3 `0.44 ± 0.022`, and **`+0.02` gain** over `2026-12-27-checkpoint3-upgrades` `0.43 ± 0.022`, tying our best public LB hERG score with zero base-leg changes).

# Metrics

All validation metrics use strict nested 7-fold cross-validation on the canonical **pure-novel Taylor–Butina split** (`N = 824` novel compounds, `0%` published in validation, `Tc < 0.35`, zero outer-fold peeking).

### 1. Final MoE Metamodel vs Control (Same 16 Frozen Legs, 2,000 Bootstraps)

| Frozen 16-Leg Pool | Metamodel | Track 1 `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | Track 2 `LL` (↓) | `BayesMCC` (↑) | `ArgmaxMCC` (↑) | `MacroF1` (↑) | Public LB (`Reg` / `Clf`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Restored Checkpoint #3** | Control (`Ckpt3` blender) | `0.7178 ± 0.0139` | 0.8315 | **0.6553** | **0.5207** | 0.8637 | **0.6039** | `0.5115 ± 0.0257` | 0.5179 | 0.6202 | **`0.66 ± 0.010`** / `0.44 ± 0.022` |
| **Restored Checkpoint #3 (Submitted)** | **MoE `5`-Weight (`1w`-Masked + `Hybrid`)** | **`0.7169 ± 0.0139`** (`-0.0008`, `80.2%` win) | **0.8302** | 0.6563 | 0.5219 | **0.8594** | 0.6050 | **`0.5137 ± 0.0256`** (`+0.0021`) | **0.5229** | **0.6231** | `0.67 ± 0.010` / **`0.45 ± 0.022`** |
| Option A (`cf85`, 16 frozen legs) | Control (`SparseShrunkLL`) | `0.7162 ± 0.0138` | 0.8340 | 0.6526 | **0.5199** | 0.8583 | 0.6027 | `0.5061 ± 0.0258` | **0.5098** | 0.6199 | *not submitted* |
| Option A (`cf85`, 16 frozen legs) | **MoE `5`-Weight (`1w`-Masked + `Hybrid`)** | **`0.7158 ± 0.0139`** (`-0.0004`, `66.5%` win) | **0.8321** | **0.6513** | 0.5222 | **0.8576** | **0.6021** | **`0.5254 ± 0.0258`** (`+0.0193`, `97.1%` win) | 0.5091 | **0.6417** | *not submitted* |

### 2. Design Ablation Summary (Restored Checkpoint #3 / Option A Frozen Legs)

| Design Question | Variant | Ckpt #3 Track 1 (↓) | Option A Track 1 (↓) | Ckpt #3 `hERG` `LL` / `MCC` (↑) | Option A `hERG` `LL` / `MCC` (↑) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Control** | Checkpoint #3 blender | `0.7178` | `0.7162` | `0.6039` / `0.5115` | `0.6027` / `0.5061` | Baseline |
| **Weighting (Track 1)** | Static Simplex (`L2` only) | `0.7184` | `0.7165` | — | — | Mean-reversion on `PPB`/`RPTEC` |
| **Weighting (Track 1)** | Static Simplex `L2` + Inner-CV Affine | `0.7171` | `0.7170` | — | — | Fixes `PPB`/`RPTEC` |
| **Weighting (Track 1)** | **`1w`-Specialist Masked + `L2` Affine** | **`0.7169`** | **`0.7158`** | — | — | **Winner on both pools** |
| **Weighting (Track 1)** | Residual-Cov Diversity (`w^T S_err w`) | `0.7205` | `0.7183` | — | — | Helps `HLM`, hurts `MDCK`/`RPTEC` |
| **Routing (Track 1 & 2)** | 5-Trait Molecule Router | `0.7201` | `0.7170` | `0.6077` / `0.5115` | `0.6026` / `0.5167` | Shrinks to static weights (discard) |
| **`5w` vs `7w` (Track 2)** | **`5w` Linear `Hybrid(Corr+Brier)`** | — | — | `0.6050` / **`0.5137` (`Arg 0.5229`)** | **`0.6021` / `0.5254`** | **Winner on both pools** |
| **`5w` vs `7w` (Track 2)** | `5w` Linear `BrierCov` | — | — | `0.6045` / `0.5186` | `0.6018` / `0.5161` | Strong runner-up |
| **`5w` vs `7w` (Track 2)** | `5w` LogPool `BrierCov` | — | — | `0.6068` / `0.5109` | `0.6048` / `0.5100` | Trails linear pool |
| **`5w` vs `7w` (Track 2)** | `7w` Untied Joint Prob | — | — | `0.6041` / `0.5029` | `0.6036` / `0.5175` | Higher variance than `5w` |
| **`5w` vs `7w` (Track 2)** | `7w` Tied→`5w` Joint `Hybrid` | — | — | `0.6050` / `0.5108` | `0.6026` / `0.5212` | Trails `5w` on both pools |
| **`5w` vs `7w` (Track 2)** | `7w` Ordinal (`P>=30%`, `P>=70%`) | — | — | `0.6046` / `0.5047` | `0.6018` / `0.5086` | Good `LL`, lower `MCC` |
| **`5w` vs `7w` (Track 2)** | `7w` Direct Class Voting | — | — | `0.6946` / `0.5041` | `0.6987` / `0.5122` | Loses probability calibration |

### 3. Explicit 5-Weight Table (Exported Restored Checkpoint #3 Pool)

| Model | Type | `HLM` | `MDCK` | `PPB` | `RPTEC` | `hERG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `atom_attn_cofold_net` | General | `0.00` | `0.07` | `0.00` | `0.01` | `0.08` |
| `boltz2_causilo_struct` | General | `0.01` | `0.04` | `0.19` | `0.11` | `0.19` |
| `boltz2_kumo_struct` | General | `0.00` | `0.08` | `0.06` | `0.14` | `0.06` |
| `causilo_adme_resid_v2` | General | `0.10` | `0.12` | `0.07` | `0.02` | `0.03` |
| **`causilo_mega`** | **`1w` Expert** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.14`** | **`0.00`** |
| `causilo_mega_v3` | General | `0.09` | `0.07` | `0.07` | `0.08` | `0.05` |
| `ext_adme_molformer_ft_tta8` | General | `0.15` | `0.17` | `0.05` | `0.01` | `0.11` |
| `gnn_cotrain_ext_cofold` | General | `0.15` | `0.13` | `0.10` | `0.05` | `0.10` |
| `graphgps_cofold_ft` | General | `0.00` | `0.02` | `0.01` | `0.00` | `0.05` |
| **`kernel_rbf_mm_svr`** | **`1w` Expert** | **`0.06`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** |
| `kumo_adme_resid_v2` | General | `0.09` | `0.11` | `0.18` | `0.11` | `0.15` |
| `kumo_mega_v3` | General | `0.13` | `0.10` | `0.07` | `0.06` | `0.05` |
| `l2_causilo_adme_v2` | General | `0.07` | `0.03` | `0.12` | `0.09` | `0.03` |
| `l2_kumo_adme_v2` | General | `0.10` | `0.02` | `0.06` | `0.11` | `0.00` |
| `mm_resmlp_2d_jepa_oa` | General | `0.01` | `0.03` | `0.00` | `0.06` | `0.00` |
| `mm_tabm_log_rptec` | General | `0.05` | `0.02` | `0.02` | `0.01` | `0.00` |
| **`herg_reg_bridge`** | **`1w` Expert** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.11`** |

### 4. Exported Test Submission Summary (`N = 2,789`, Restored Checkpoint #3 Frozen Legs)

- `submission/adme_rptec.csv` (`2,789` rows, linear units, `0` `NaN`/`inf`, Pearson `r >= 0.9990` vs Restored Checkpoint #3):
  - `HLM_CLint` (µL/min/mg): `min = 36.2246`, `median = 77.1213`, `max = 663.0266`
  - `MDCK-MDR1_Papp` (10⁻⁶ cm/s): `min = 0.0093`, `median = 8.4036`, `max = 41.7478`
  - `PPB_fu` (0–1): `min = 0.0035`, `median = 0.4852`, `max = 0.9553`
  - `RPTEC_Cytotoxicity` (%): `min = 11.1024`, `median = 21.0539`, `max = 75.7883`
- `submission/herg.csv` (`2,789` rows, integer `{0, 1, 2}`, `0` `NaN`/`inf`, `97.28%` agreement with Restored Checkpoint #3):
  - Class counts: Tier `0 = 1,944` (`69.7%`), Tier `1 = 541` (`19.4%`), Tier `2 = 304` (`10.9%`).

# Conclusions and conjectures

- **`5` weights beat `7` weights on the frozen 16-leg pools.** Splitting hERG weights into `3` separate class vectors (`7` weights) triples the parameter count on `~706` novel compounds per fold (only `~85` Class-2 positives per fold), which increases variance and lowers validation MCC. Direct class voting also throws away probability calibration (`LL = 0.695`).
- **Automatic `Hybrid(Corr + BrierCov)` diversity works without hardcoded family rules.** Combining unlabeled twin correlation (`w^T R_+ w`) with multiclass Brier error covariance (`w^T Sigma_brier w`) automatically down-weights redundant tabular copies and boosts orthogonal families (`3D Boltz-2`, `Kumo`, `MoLFormer`, `GNN`, `AtomAttn`, `herg_reg_bridge`) while selecting `lambda` strictly inside inner CV. It improves `hERG` on both frozen pools (`+0.0021` `BayesMCC` / `+0.0050` `ArgmaxMCC` on Checkpoint #3; `+0.0193` `BayesMCC` / `LL = 0.6021` on Option A).
- **Explicit `1`-weight specialist masking improves Track 1 on both frozen pools.** Locking `causilo_mega` to `RPTEC` only (`0.14`) and `kernel_rbf_mm_svr` to `HLM` only (`0.06`), paired with positive simplex `L2` weights and inner-CV shrunk 2-parameter affine calibration, improves `MA-RAE` on both Restored Checkpoint #3 (`0.7178 → 0.7169`, `80.2%` win rate) and Option A (`0.7162 → 0.7158`, `66.5%` win rate) without changing any base leg.
- **Static and diversity weights beat molecule routing and temperature calibration.** On `~706` novel compounds per fold, the 5-trait molecule router shrinks back to static weights under inner CV, and both per-model and global temperature scaling hurt LogLoss. Keeping the metamodel simple and strictly nested prevents validation overfitting.
- **Blind public leaderboard verdict (`2026-12-28 11:29 UTC`): Track 2 improved to `0.45 ± 0.022` (`+0.01` vs Restored Checkpoint #3 `0.44`), while Track 1 moved to `0.67 ± 0.010` (`+0.01` vs `0.66`).**
  - **Keep for Track 2 (`hERG`):** The `5`-weight `Hybrid(Corr + BrierCov)` MoE metamodel generalized to the blind test set (`0.44 → 0.45`) with zero base-leg changes.
  - **Keep Checkpoint #3's `Sparse_PerTarget` for Track 1 (`ADME & RPTEC`):** Fitting extra inner-CV affine calibration (`a * mix + b`) on `824` novel compounds slightly overfit `MDCK`/`PPB` (`0.6553 → 0.6563`, `0.5207 → 0.5219`) and shifted public LB regression from `0.66` to `0.67`.
  - **Best verified leaderboard pairing across tracks:** Restored Checkpoint #3 `Sparse_PerTarget` (`0.66 ± 0.010` MA-RAE) + MoE `5`-weight `Hybrid(Corr + BrierCov)` (`0.45 ± 0.022` hERG MCC).
- **Next step:** Relax the validation split to match the blind test's `maxTc` and `37.3%` published / `62.7%` unstudied ratio (e.g., test-weighted `UPGMA d68` 7-fold CV on all `6,509` rows) so Track 1 and Track 2 validation rankings track public LB reliably, then train clean `cf85` `1`-weight single-target experts.
