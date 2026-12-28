# 2026-12-28-upgma-test-matched-cv

## Hypothesis

Our best verified public leaderboard pairing is **`0.66 ± 0.010` Regression** (Restored Checkpoint #3 `Sparse_PerTarget`) and **`0.45 ± 0.022` hERG MCC** (`2026-12-27-mixture-of-experts` `5`-weight `Hybrid(Corr + BrierCov)` MoE metamodel on the same `16` frozen legs).

Two problems with our current validation split (`butina_tc35_novel_7fold_splits.json`, `N = 824`) now block reliable progress toward our goals (`0.61` Regression and `0.47` hERG MCC):
1. **Mismatch with the blind test distribution:** Current validation has `0%` published molecules and `63.0%` compounds with `maxTc < 0.35` (median `0.333`), whereas the `2,789`-compound blind test set has **`37.3%` published molecules** (`24.1%` ChEMBL-37, `13.2%` PubMed/Patents) and only **`39.9%` with `maxTc < 0.35`** (median `0.373`, `q75 = 0.448`). This creates both a level gap (`0.718` CV vs `0.66` LB; `0.514` CV vs `0.45` LB) and ranking inversions (such as `2026-12-27-checkpoint3-upgrades` gaining on CV while dropping on LB).
2. **High validation noise:** Only `824` validation rows (`486` for `HLM_CLint`) yield wide bootstrap error bars (`±0.014` MA-RAE, `±0.026` hERG MCC), making small model or metamodel changes hard to distinguish from noise.

Switching evaluation to **Option 1 — Existing `UPGMA d68` Full 7-Fold CV (`N = 6,509` OOF) with Test-Matched Provenance Weights** should align CV tightly with public LB on both chemical similarity (`q25 / med / q75 maxTc = 0.322 / 0.376 / 0.438` vs test `0.321 / 0.373 / 0.448`) and provenance (`37.3%` published / `62.7%` unstudied), cut validation standard error by `~2.5×`, and let us reliably select winning `cf85` legs and MoE weights.

## Methodology

1. **Adopt `UPGMA d68` Full 7-Fold CV with Test-Matched Provenance Scoring.**
   - Use the existing cluster-disjoint 7-fold split `data/processed/upgma_d68_full_7fold_splits.json` (`N = 6,509` full OOF, `~5,579` train / `~930` val per fold; `med maxTc = 0.376` vs blind test `0.373`, `37.6% < 0.35` vs test `39.9%`).
   - Build a clean, reusable evaluator (`eval_upgma.py`) that scores full `6,509`-row OOF predictions using **exact 4-group test-matched provenance weights** from `data/processed/compound_novelty_chembl37_web.csv`:
     - `ChEMBL-37` (`24.1%` target share)
     - `PubMed / Patents / DrugBank` (`13.2%` target share)
     - `Vendor catalog only` (`56.5%` target share)
     - `Not in public DB` (`6.2%` target share)
   - Report **three slices** on every run to prevent blind spots:
     1. **Primary:** Test-weighted full `6,509` OOF (`37.3%` published / `62.7%` unstudied).
     2. **Guardrail A:** Unstudied-only slice (`N = 2,369`, `~3×` larger than `nov_824`).
     3. **Guardrail B:** Hard-novel slice (`maxTc < 0.35`, matching the hardest `39.9%` of blind test).
   - Verify the CV-to-LB alignment first by scoring our already-submitted benchmark setups (`Restored Checkpoint #3` `0.66 / 0.44`, `MoE 5-weight` `0.67 / 0.45`, and `Option A cf85`) on `UPGMA d68` before changing any models.

2. **Enforce strict `cf85` external filtering (`zero` published-fold leakage).**
   - Because published compounds now appear in `UPGMA d68` validation folds, every external transfer dataset (ChEMBL-37 + CO-ADD, OneADMET, 3D Uni-Mol2) must keep strict **`cf85` filtering (`Tc < 0.85` and `0` InChIKey-14 overlaps against all `6,509` training rows)**. Never use `nov35` features.
   - Recompute fold-pure `C6a` neighbor features strictly inside each of the 7 `UPGMA d68` folds (`zero` outer-fold peeking).

3. **Retrain our core clean legs and validate Track-1 + Track-2 MoE on `UPGMA d68`.**
   - Retrain the core **Restored Checkpoint #3** legs and clean **`cf85` CO-ADD + ChEMBL-37** upgrades on the 7 `UPGMA d68` folds (with complete `15` Boltz-2 + `5` Chai-1 + `15` AEV-PLIG 3D pockets where each leg clears the `>= 0.01` rule on Test-Weighted OOF without regressing Unstudied or Hard-Novel slices).
   - Re-evaluate the Track-1 blender (`Sparse_PerTarget` vs `1w`-Masked Simplex) and Track-2 `5`-weight `Hybrid(Corr + BrierCov)` MoE metamodel on the much larger `6,509`-row OOF (`~5,579` inner rows per fold instead of `706`), eliminating metamodel overfitting.
   - Audit for data leaks, verify non-regression across all three slices, and export verified `2,789`-row linear-unit CSVs (`submission/adme_rptec.csv` and `submission/herg.csv`).

# Lab journal

- 2026-12-28 14:46:00 Created Option 1 experiment proposal (`UPGMA d68` Full 7-Fold CV + Test-Matched Provenance Weights) following the `0.67 / 0.45` public LB results from `2026-12-27-mixture-of-experts`.

# Metrics

### Split Alignment vs Blind Test (`N = 2,789`)

| Property | Old Split (`butina_tc35_novel_7fold`) | Proposed Split (`upgma_d68_full_7fold` + Test Weights) | Blind Test (`2,789`) |
| :--- | :---: | :---: | :---: |
| Validation rows (`N`) | `824` (`486` HLM) | **`6,509`** (`3,629` HLM) | `2,789` |
| Val → Train `maxTc` (`q25` / **med** / `q75`) | `0.296` / `0.333` / `0.377` | **`0.322` / `0.376` / `0.438`** | **`0.321` / `0.373` / `0.448`** |
| Share with `maxTc < 0.35` | `63.0%` | **`37.6%`** | **`39.9%`** |
| Published / Unstudied mix | `0.0%` / `100.0%` | **`37.3%` / `62.7%`** *(weighted)* | **`37.3%` / `62.7%`** |
| Train rows per fold | `6,391` (`98.2%`) | `5,579` (`85.7%`) | `6,509` (`100%`) |

### Reference Public Leaderboard Anchor

| Setup | Public LB `MA-RAE` (↓) | Public LB `hERG MCC` (↑) | Role |
| :--- | :---: | :---: | :--- |
| Restored Checkpoint #3 (`c645a57`) | **`0.66 ± 0.010`** | `0.44 ± 0.022` | Best LB Regression |
| MoE `5`-Weight Metamodel (`2026-12-27-mixture-of-experts`) | `0.67 ± 0.010` | **`0.45 ± 0.022`** | Best LB hERG |

*(UPGMA d68 validation metrics pending experiment execution.)*

# Conclusions and conjectures

Pending experiment execution.
