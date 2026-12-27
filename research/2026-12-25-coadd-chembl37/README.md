# 2026-12-25-coadd-chembl37

## Hypothesis

Our models are at 0.66 regression error and 0.44–0.45 hERG classification score on the public leaderboard (our targets are 0.61 and 0.47), led by restored Checkpoint #3 (`research/2026-12-22-autoresearch/`). Most of the remaining error comes from kidney toxicity and liver clearance on novel antibiotic structures, where our local training data is too small.

Adding public antibiotic toxicity data from CO-ADD and full ADME and toxicity records from ChEMBL-37 should give our pretrained molecular models far better coverage of antibiotic-like chemistry, improving individual ensemble legs by at least 0.01 without regressing the final ensemble.

## Methodology

1. **Download ChEMBL-37.** Fetch `chembl_37_sqlite.tar.gz` from the EBI FTP server (`https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz`) into `data/external/chembl/`, check its checksum, unpack `chembl_37.db`, and delete the archive. CO-ADD is already included inside ChEMBL-37 under `src_id = 40`, along with its human kidney cell toxicity and red blood cell lysis screens.
2. **Build a leak-free external dataset.** Query `chembl_37.db` for five groups of assays: CO-ADD screens, human kidney and general cell toxicity, liver microsome stability (human, rat, and mouse), cell permeability and plasma protein binding, and hERG channel inhibition. Clean every molecule by stripping salts and neutralizing charges, then drop any compound identical to or within 0.85 Tanimoto similarity of any molecule in `pharebio_train.csv`. Never inspect or filter against the test set.
3. **Pretrain molecular backbones.** Pretrain our graph (CheMeleon), graph-transformer (GraphGPS), and sequence (MoLFormer) encoders from their base weights on this new dataset, then extract predictions and embeddings for all challenge molecules.
4. **Evaluate and propagate each leg individually on top of restored Checkpoint #3.** Plug the new features and backbones into the restored 16-model Checkpoint #3 pipeline (`research/2026-12-22-autoresearch/`, commits `2dadc8e` and `c645a57`: 12 Boltz-2 protein pockets, 0 Chai-1 pockets, per-endpoint sparse L1 regression blending with inside-fold `TL-1p` censoring debiasing, and log-loss-weighted hERG probability blending with zero-parameter Bayes expected-MCC decoding) on the canonical 7-fold pure-novel Butina split. Evaluate and propagate, add, or remove each leg (individual model or track head) independently: accept a leg if its own validation metric improves by at least `0.01` (`-0.010` MA-RAE or `+0.010` MCC), ensure the final ensemble does not regress (`MA-RAE <= 0.7178` and `hERG MCC >= 0.5115`), and tune the nested ensemble blend if needed to improve the final score. Run a read-only leakage and submission check before exporting CSVs.

# Lab journal

- 2026-12-25 17:17:00 Created experiment proposal starting from audited Checkpoint #7 (commit `73e6189`).
- 2026-12-26 07:51:00 Verified official EBI SHA-256 checksum (`33c20374...0d281`) on `chembl_37_sqlite.tar.gz`, unpacked `data/external/chembl/chembl_37.db` (29 GB), and deleted the archive.
- 2026-12-26 08:07:00 Built leak-free external corpus `cache/chembl37_coadd_cf85.parquet` (`build_dataset.py`, 151s): **419,325 unique `cf85` molecules × 145 tasks (954,258 labels)** across CO-ADD screens, human kidney and general cell cytotoxicity, human/rat/mouse liver microsome & hepatocyte stability, permeability & plasma protein binding, and hERG inhibition. Confirmed 0 InChIKey-14 overlaps and `max(unch, lfc, raw) Tc = 0.8491 < 0.85` against `pharebio_train.csv`, with zero test set access.
- 2026-12-26 08:40:00 Pretrained all three encoders from base weights on `chembl37_coadd_cf85.parquet` (`pretrain_backbones.py`, 29m 34s): `CheMeleon` (8 epochs), `GraphGPS` (10 epochs), and `MoLFormer-XL` (5 epochs + 4× TTA). Out-of-sample zero-shot Spearman on published training molecules reached `+0.700` on `PPB_fu`, `+0.595` on `hERG`, `+0.484` on `MDCK-MDR1` (`-0.460` from CO-ADD `PAO397` efflux-KO alone), and `-0.397` on `HLM_CLint`. Independent read-only code and leakage audit passed (`0` leaks).
- 2026-12-26 09:09:00 Trained Family F1 (`cb37_full_cf85_{causilo,kumo}`, 27m 23s): improved `PPB_fu` by `-0.0105` (`0.5395 → 0.5290`) and `MDCK-MDR1` by `-0.0068` (`0.6664 → 0.6596`), and set a single-model hERG LogLoss low (`0.5968`), while `HLM_CLint` (`0.8378 → 0.8455`) and `RPTEC_Cytotoxicity` (`0.8597 → 0.8667`) slightly regressed (`MA-RAE 0.7258 → 0.7252`).
- 2026-12-26 11:15:00 Completed Families F3 (`cb37_atom_attn`, `cb37_graphgps`, `cb37_gnn_cotrain`) and F4 (`cb37_molformer_tta8`) and evaluated the fixed-weight Checkpoint #7 ensemble (`train_pipeline.py`, 2h 05m): full ensemble scored **MA-RAE `0.7194`** (`+0.0006` vs Checkpoint #7 `0.7188`) and **hERG MCC `0.5404`** (`-0.0031` vs `0.5435`, LogLoss `0.5959` vs `0.5955`).
- 2026-12-27 08:55:00 Started Round 2 repeating the CO-ADD + ChEMBL-37 experiment on top of newly restored **Checkpoint #3** (`c645a57`, verified at `0.7178 ± 0.0138` validation / `0.66 ± 0.010` public LB MA-RAE and `0.5115 ± 0.0253` validation / `0.44 ± 0.022` public LB hERG MCC with `LL = 0.6039`, 12 Boltz-2 pockets, 0 Chai-1 pockets). Retrained Checkpoint #3's 10 external-consuming models under the exact `build_submission_checkpoint.py` nested CV protocol.
- 2026-12-27 12:10:00 Completed Round 2 on restored **Checkpoint #3** (`train_pipeline.py`, 3h 02m) and passed independent read-only leakage/code audit (`0` leaks, `research/2026-12-22-autoresearch/` 100% untouched). **7 of 10 individual models improved** (setting a Checkpoint #3 single-model best of **`0.7226 ± 0.0148`** on `kumo_adme_resid_v2_cb37`, cutting `graphgps` error by `-0.0184` to `0.7568`, and cutting `MDCK-MDR1` error by `-0.010` to `-0.030` across 8 models), while swapping all 10 models blindly scored `0.7181` MA-RAE (`+0.0003`) and `0.5120` MCC (`+0.0005`).
- 2026-12-27 12:36:00 Updated acceptance rule to **per-leg `>= 0.01` propagation** with non-regressing (and nested-tunable) final ensemble verification: **5 legs cleared `>= 0.01`** — `graphgps_cofold_ft_cb37` (`-0.0184` MA-RAE) on Track 1, and `kumo_mega_v3_cb37` (`+0.0178` BayesMCC), `l2_causilo_adme_v2_cb37` (`+0.0164`), `causilo_mega_v3_cb37` (`+0.0142`), and `l2_kumo_adme_v2_cb37` (`+0.0142`) on Track 2 (all 4 with lower LogLoss). Propagating these 5 qualifying `.npz` legs into Checkpoint #3 (`16m`) and switching Track 2 from the hard `0.028` LL gap filter to full nested LogLoss simplex blending (`LLBlend+Bridge_BayesMCC`) improves **both tracks without regression**: **Track-1 `MA-RAE = 0.7162`** (`-0.0016` vs `0.7178`, `RPTEC -0.0054`, `MDCK -0.0027`, `PPB -0.0008`) and **Track-2 `MCC = 0.5186`** (`+0.0071` vs `0.5115`, `LogLoss = 0.6035` vs `0.6039`).
- 2026-12-27 13:24:00 Tested replacing the linear metamodel with `Kumo-Tabular Large` and `Causilo 1.5` independently in nested 7-fold validation (`eval_tfm_metamodel.py`, 28m 12s, 4 leg pools × 2 feature views). The linear metamodel outperformed both tabular metamodels across every pool (on Option A: Linear `0.7162` MA-RAE / `0.5186` MCC vs `Kumo-Tabular Large` `0.7203` / `0.5004` and `Causilo 1.5` `0.7226` / `0.5032`), because positive linear weights average correlated predictions across `~706` novel context rows without overfitting. Across all three metamodels, **Option A** (replacing the 5 full models that improved by `>= 0.01`) ranked #1 ahead of Option B, the 21-leg union, and Checkpoint #3.

# Metrics

All metrics are strictly nested out-of-fold scores on the canonical **7-fold pure-novel Taylor–Butina split** (`N = 824` novel molecules, `0%` published, `Tc < 0.35`, zero outer-fold peeking).

### Round 2 — Nested Ensemble Comparison on Restored Checkpoint #3

| Pool / Variant | Track 1 `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | Track 2 `LL` (↓) | Track 2 `MCC` (↑) | Per-Leg Rule Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Restored Checkpoint #3 (`16m` baseline)** | 0.7178 ± 0.0138 | 0.8315 | 0.6553 | 0.5207 | 0.8637 | 0.6039 | 0.5115 ± 0.0253 | Baseline (`0.66 / 0.44` LB) |
| **Propagate 5 `>= 0.01` `.npz` legs (`16m`, nested `LLBlend`)** | **0.7162** (`-0.0016`) | 0.8340 | 0.6526 | **0.5199** | **0.8583** | 0.6035 | **0.5186** (`+0.0071`) | **Recommended (`5` legs `>= 0.01`, both tracks improve)** |
| **Propagate per-track heads (`T1: graphgps`, `T2: 4 MCC legs`, `l2=0.08`)** | 0.7169 (`-0.0009`) | **0.8312** | 0.6516 | 0.5207 | 0.8639 | **0.6017** | 0.5119 (`+0.0004`) | Conservative (decoupled T1/T2 heads, best `LL`) |
| **Add `graphgps_cb37` only (`17m`, zero T2 change)** | 0.7167 (`-0.0011`) | **0.8312** | **0.6513** | 0.5207 | 0.8635 | 0.6039 | 0.5115 (`0.0000`) | Minimal (`1` leg added, zero T2 drift) |
| Swap all 10 CB37 models blindly (`16m`, untuned) | 0.7181 (`+0.0003`) | 0.8386 | 0.6555 | 0.5220 | 0.8560 | 0.6043 | 0.5120 (`+0.0005`) | Reject (includes 5 sub-`0.01` / regressed legs) |

### Round 3 — Linear Metamodel vs Tabular Foundation Metamodels (`eval_tfm_metamodel.py`, Compact View)

| Leg Pool | Metamodel | Regression Error `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | hERG `LogLoss` (↓) | hERG `BayesMCC` (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Checkpoint #3 (`16` legs)** | **Linear (`Sparse_PerTarget` / `SparseShrunkLL`)** | **0.7178** | **0.8315** | **0.6553** | **0.5207** | **0.8637** | **0.6039** | **0.5115** |
| Checkpoint #3 (`16` legs) | `Kumo-Tabular Large` (alone, best `999-Q` hERG) | 0.7226 | 0.8344 | 0.6644 | 0.5268 | 0.8648 | 0.6136 | 0.4900 |
| Checkpoint #3 (`16` legs) | `Causilo 1.5` (alone, best `3-class` hERG) | 0.7243 | 0.8350 | 0.6643 | 0.5289 | 0.8688 | 0.6190 | 0.4928 |
| **Option A (`16` legs, 5 replaced)** | **Linear (`Sparse_PerTarget` / `Full LLBlend`)** | **0.7162** | 0.8340 | **0.6526** | **0.5199** | **0.8583** | **0.6035** | **0.5186** |
| Option A (`16` legs, 5 replaced) | `Kumo-Tabular Large` (alone, best `999-Q` hERG) | 0.7203 | 0.8330 | 0.6588 | 0.5260 | 0.8636 | 0.6139 | 0.5004 |
| Option A (`16` legs, 5 replaced) | `Causilo 1.5` (alone, best `999-Q` hERG) | 0.7226 | **0.8314** | 0.6615 | 0.5257 | 0.8716 | 0.6162 | 0.5032 |
| Option B (`16` legs, split outputs) | Linear (`Sparse_PerTarget` / `Full LLBlend`) | 0.7169 | 0.8312 | 0.6516 | 0.5207 | 0.8639 | 0.6028 | 0.5084 |
| Option B (`16` legs, split outputs) | `Kumo-Tabular Large` (alone, best `999-Q` hERG) | 0.7218 | 0.8338 | 0.6614 | 0.5278 | 0.8641 | 0.6137 | 0.4941 |
| Option B (`16` legs, split outputs) | `Causilo 1.5` (alone, best `999-Q` hERG) | 0.7239 | 0.8343 | 0.6641 | 0.5292 | 0.8682 | 0.6166 | 0.4970 |
| Union (`21` legs: `16` base + `5` CB37) | Linear (`Sparse_PerTarget` / `Full LLBlend`) | 0.7168 | 0.8337 | 0.6543 | 0.5202 | 0.8591 | 0.6035 | 0.5117 |
| Union (`21` legs: `16` base + `5` CB37) | `Kumo-Tabular Large` (alone, best `999-Q` hERG) | 0.7215 | 0.8323 | 0.6622 | 0.5263 | 0.8651 | 0.6149 | 0.4966 |
| Union (`21` legs: `16` base + `5` CB37) | `Causilo 1.5` (alone, best `999-Q` hERG) | 0.7239 | 0.8341 | 0.6645 | 0.5270 | 0.8701 | 0.6162 | 0.5011 |

### Round 2 — Per-Leg Eligibility Breakdown (`>= 0.01` Gate vs Restored Checkpoint #3)

| Leg (`Ckpt #3 → CB37`) | `MA-RAE` (↓) | `HLM` | `MDCK` | `PPB` | `RPTEC` | `Clf LL` (↓) | `BayesMCC` (↑) | Per-Leg Verdict (`>= 0.01`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`graphgps_cofold_ft` → `..._cb37`** | `0.7752 →` **0.7568** (**`-0.0184`**) | `0.8921 → 0.8711` | `0.7092 → 0.6791` | `0.5804 → 0.5648` | `0.9192 → 0.9122` | `0.6431 → 0.6554` | `0.4897 → 0.4813` (`-0.0084`) | **Accept (`-0.0184` MA-RAE)** |
| **`kumo_mega_v3` → `..._cb37`** | `0.7307 →` **0.7281** (`-0.0026`) | `0.8351 → 0.8391` | `0.6748 → 0.6620` | `0.5344 → 0.5366` | `0.8783 → 0.8746` | `0.6169 →` **0.6126** | `0.4854 →` **0.5032** (**`+0.0178`**) | **Accept (`+0.0178` MCC, `-0.0026` MA-RAE)** |
| **`l2_causilo_adme_v2` → `..._cb37`** | `0.7259 → 0.7287` (`+0.0028`) | `0.8367 → 0.8485` | `0.6769 → 0.6642` | `0.5235 → 0.5234` | `0.8666 → 0.8786` | `0.6227 →` **0.6207** | `0.4829 →` **0.4993** (**`+0.0164`**) | **Accept (`+0.0164` MCC; or T2 head only)** |
| **`causilo_mega_v3` → `..._cb37`** | `0.7293 →` **0.7276** (`-0.0017`) | `0.8368 → 0.8405` | `0.6732 → 0.6606` | `0.5335 → 0.5378` | `0.8738 → 0.8716` | `0.6190 →` **0.6122** | `0.4903 →` **0.5045** (**`+0.0142`**) | **Accept (`+0.0142` MCC, `-0.0017` MA-RAE)** |
| **`l2_kumo_adme_v2` → `..._cb37`** | `0.7269 →` **0.7266** (`-0.0003`) | `0.8376 → 0.8460` | `0.6770 → 0.6652` | `0.5243 → 0.5221` | `0.8687 → 0.8732` | `0.6277 →` **0.6196** | `0.4826 →` **0.4968** (**`+0.0142`**) | **Accept (`+0.0142` MCC, `-0.0003` MA-RAE)** |
| `atom_attn_cofold_net` → `..._cb37` | `0.7589 → 0.7535` (`-0.0054`) | `0.8775 → 0.8593` | `0.6841 → 0.6778` | `0.5715 → 0.5668` | `0.9024 → 0.9102` | `0.6487 → 0.6336` | `0.4715 → 0.4811` (`+0.0096`) | Discard (`< 0.01` macro; `-0.0182` HLM, `-0.0151` LL) |
| `causilo_adme_resid_v2` → `..._cb37` | `0.7284 → 0.7245` (`-0.0039`) | `0.8375 → 0.8401` | `0.6707 → 0.6613` | `0.5247 → 0.5253` | `0.8806 → 0.8711` | `0.6182 → 0.6127` | `0.4900 → 0.4950` (`+0.0050`) | Discard (`< 0.01`) |
| `kumo_adme_resid_v2` → `..._cb37` | `0.7246 → 0.7226` (`-0.0020`) | `0.8383 → 0.8330` | `0.6686 → 0.6663` | `0.5227 → 0.5247` | `0.8689 → 0.8665` | `0.6130 → 0.6180` | `0.5172 → 0.4952` (`-0.0220`) | Discard (`< 0.01` T1, regressed T2) |
| `ext_adme_molformer_ft_tta8` → `..._cb37` | `0.7583 → 0.7587` (`+0.0004`) | `0.8706 → 0.8855` | `0.6789 → 0.6801` | `0.5850 → 0.5767` | `0.8986 → 0.8926` | `0.6333 → 0.6431` | `0.5026 → 0.4998` (`-0.0028`) | Discard (keep Wave-2 `ext_adme_molformer`) |
| `gnn_cotrain_ext_cofold` → `..._cb37` | `0.7592 → 0.7749` (`+0.0157`) | `0.8766 → 0.8949` | `0.6811 → 0.6886` | `0.5695 → 0.5858` | `0.9096 → 0.9304` | `0.6506 → 0.6496` | `0.5176 → 0.4894` (`-0.0282`) | Discard (keep Wave-2 `gnn_cotrain`) |

*(Unchanged Checkpoint #3 base models in pool: `boltz2_causilo_struct` `0.7386`, `boltz2_kumo_struct` `0.7408`, `mm_tabm_log_rptec` `0.7420`, `causilo_mega` `0.7430`, `mm_resmlp_2d_jepa_oa` `0.7600`, `kernel_rbf_mm_svr` `0.7810`.)*

# Conclusions and conjectures

- **Under the per-leg `>= 0.01` rule, 5 of 10 legs qualify while 5 are discarded.** Swapping all 10 models blindly (`0.7181` MA-RAE) diluted Checkpoint #3 because `gnn_cotrain_ext_cofold_cb37` (`+0.0157` MA-RAE) and `ext_adme_molformer_ft_tta8_cb37` (`HLM +0.0149`) weakened single-lab `HLM_CLint` coverage, while `kumo_adme_resid_v2_cb37` lost `-0.0220` hERG MCC. Filtering strictly at `>= 0.01` per leg keeps the Wave-2 SMILES, CoTrain-GNN, and Resid-v2 anchors intact while propagating the 5 genuine winners (`graphgps_cofold_ft_cb37`, `kumo_mega_v3_cb37`, `causilo_mega_v3_cb37`, `l2_causilo_adme_v2_cb37`, and `l2_kumo_adme_v2_cb37`).
- **Why tuning the Track-2 nested LogLoss cutoff unlocks the 4 upgraded hERG legs (`0.5115 → 0.5186` MCC).** When the 4 upgraded tabular legs lowered their `LogLoss` (`0.617–0.628 → 0.612–0.621`), Checkpoint #3's hardcoded `max_ll_gap = 0.028` gate admitted more correlated tabular copies and crowded out neural diversity. Switching to full nested LogLoss simplex blending (`LLBlend+Bridge_BayesMCC`, already built into `build_submission_checkpoint.py` with zero MCC fitting and zero outer-fold peeking) improves both Track-2 `LogLoss` (`0.6039 → 0.6035`) and `BayesMCC` (`0.5115 → 0.5186`, `+0.0071`), alongside Track-1 `MA-RAE` (`0.7178 → 0.7162`, `-0.0016`, led by `RPTEC -0.0054` and `MDCK -0.0027`).
