# 2026-12-27-checkpoint3-upgrades

## Hypothesis

Our current best model is **CO-ADD + ChEMBL-37 Option A** (`research/2026-12-25-coadd-chembl37/`, commit `290833f`). It builds on restored Checkpoint #3 (`0.66` MA-RAE and `0.44` hERG MCC on the public leaderboard, toward targets of `0.61` and `0.47`). Option A replaced 5 qualifying legs (`graphgps_cofold_ft_cb37`, `kumo_mega_v3_cb37`, `causilo_mega_v3_cb37`, `l2_causilo_adme_v2_cb37`, and `l2_kumo_adme_v2_cb37`) and kept the Linear metamodel, reaching `0.7162 ± 0.0137` validation MA-RAE and `0.5186 ± 0.0263` validation hERG MCC.

Four clear gaps remain in this current 16-leg model:
1. Every leg still uses only `12` Boltz-2 pockets and `0` Chai-1 pockets, leaving cached 3D pockets and binding scores unused.
2. Five other legs (`ext_adme_molformer_ft_tta8`, `gnn_cotrain_ext_cofold`, `atom_attn_cofold_net`, `kumo_adme_resid_v2`, and `causilo_adme_resid_v2`) failed to clear `0.01` in `2026-12-25-coadd-chembl37`, and `HLM_CLint` slipped slightly (`0.8315 → 0.8340`). Broad ChEMBL-37 pretraining mixed noisy multi-lab clearance screens with clean assays and stripped away published antibiotic analogs (`Tc >= 0.85`).
3. The 16-leg pool has tabular, 2D graph, and 1D SMILES models, but no end-to-end 3D molecular conformer encoder.
4. All `Causilo` and `Kumo` tabular legs still drop censored `< LOQ` and `> ULOQ` training rows (`31%` of `HLM_CLint` and `12–16%` of `MDCK`, `PPB`, and `RPTEC`).

Addressing these four gaps one leg at a time on top of frozen Option A should produce individual legs that improve by at least `0.01` and push the Linear metamodel ensemble forward without regression.

## Methodology

1. **Complete 3D protein-pocket coverage and calibrate hERG curves.** Add the already-cached remaining `3` Boltz-2 pockets (`15` total), `5` Chai-1 pockets, and `15` AEV-PLIG 3D binding-affinity scores (zero new co-folding compute). Cap external feature count in the 3D-structural and residual tabular legs so external correlations do not drown out 3D hERG pore features, and use continuous 999-quantile probability curves for hERG tier probabilities.
2. **Build a selective ChEMBL-37 + CO-ADD corpus for the remaining Wave-2 legs.** Query local `chembl_37.db` only for high-signal assays: human `PPB`, `MDCK`/`Caco-2` permeability, CO-ADD efflux-knockout screens, `hERG` potency, and single-protein human CYP and renal/efflux transporter inhibition. Drop noisy multi-lab liver clearance and immortalized cell-line screens. Filter external molecules strictly against the `824` novel validation molecules (`Tc < 0.35`, zero test-set access) to keep validation leak-free while keeping public data for published antibiotic scaffolds. Retrain the unupgraded Wave-2 legs (`ext_adme_molformer_ft_tta8`, `gnn_cotrain_ext_cofold`, `atom_attn_cofold_net`, and `*_adme_resid_v2`) on this clean signal.
3. **Add an end-to-end 3D molecular conformer leg (`Uni-Mol2 1.1B`).** Fine-tune `Uni-Mol2 1.1B` with LoRA on precomputed 3D conformers (warm-started on the selective external corpus). Target kidney toxicity (`RPTEC_Cytotoxicity = 0.8583`) and liver clearance (`HLM_CLint = 0.8340`), our two largest remaining error sources.
4. **Recover censored training labels for tabular legs.** Train a censored-data tabular specialist (`Causilo 1.5` and `Kumo-Tabular Large`) that includes `< LOQ` and `> ULOQ` rows. Replace missing censored values inside each fold with censored-loss neural predictions clamped strictly within assay bounds, avoiding constant-imputation spikes.
5. **Propagate each leg individually with the Linear metamodel.** Freeze the current **16-leg Option A pool** (`5` `*_cb37` legs from `research/2026-12-25-coadd-chembl37/preds/` + `11` base legs from `research/2026-12-22-autoresearch/preds/`) on the canonical 7-fold pure-novel Taylor–Butina split (`N = 824`). Keep the verified **Linear metamodel** (`fit_sparse_pertarget_ensemble` for Track 1; `Full LLBlend + Bridge + BayesMCC` for Track 2). Evaluate and propagate, add, or remove each leg independently: accept a leg only if its own validation score improves by at least `0.01` (`-0.010` MA-RAE or `+0.010` MCC), and verify that the final ensemble does not regress (`MA-RAE <= 0.7162` and `hERG MCC >= 0.5186`). Run an independent read-only leakage and submission audit before exporting CSVs.

# Lab journal

- 2026-12-27 08:50:00 Created initial experiment proposal on top of restored Checkpoint #3 (`c645a57`; `0.7178` validation / `0.66` LB MA-RAE, `0.5115` validation / `0.44` LB hERG MCC).
- 2026-12-27 13:44:00 Updated baseline and plan to build directly on **CO-ADD + ChEMBL-37 Option A** (`290833f`; `16` legs = `5` `>= 0.01` CB37 legs + `11` Checkpoint #3 legs, aggregated by the Linear metamodel at `0.7162 ± 0.0137` MA-RAE and `0.5186 ± 0.0263` hERG MCC). Focused Item 2 on upgrading the 5 Wave-2 legs and `HLM_CLint` (`0.8340`) that broad `cf85` ChEMBL-37 pretraining could not improve by `0.01`.

# Metrics

All validation scores use strict nested 7-fold cross-validation on the canonical **pure-novel Taylor–Butina split** (`N = 824` novel molecules, `0%` published in validation, `Tc < 0.35`, zero outer-fold peeking).

| Setup | Track 1 `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | Track 2 `LL` (↓) | Track 2 `MCC` (↑) | Public LB (`Reg` / `Clf`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Restored Checkpoint #3 (`c645a57`, reference) | `0.7178 ± 0.0138` | **0.8315** | 0.6553 | 0.5207 | 0.8637 | 0.6039 | `0.5115 ± 0.0253` | `0.66 ± 0.010` / `0.44 ± 0.022` |
| **CO-ADD + ChEMBL-37 Option A (`290833f`, Frozen Baseline)** | **`0.7162 ± 0.0137`** | 0.8340 | **0.6526** | **0.5199** | **0.8583** | **0.6035** | **`0.5186 ± 0.0263`** | *pending* |
| **Acceptance Gate (per-leg `>= 0.01` + non-regressing ensemble)** | **`<= 0.7162`** (`-0.010` per leg) | — | — | — | — | `<= 0.6035` | **`>= 0.5186`** (`+0.010` per leg) | *pending* |

# Conclusions and conjectures

Pending experiment execution.
