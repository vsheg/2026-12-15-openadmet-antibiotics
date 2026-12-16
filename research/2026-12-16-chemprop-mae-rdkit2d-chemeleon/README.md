# 2026-12-16-chemprop-mae-rdkit2d-chemeleon

## Hypothesis

Switching Chemprop v2 from MSE to L1 (`--loss-function mae`), augmenting message passing with CDF-normalized RDKit 2D molecular descriptors (`v1_rdkit_2d_normalized`), and initializing from the pretrained CheMeleon foundation encoder (`--from-foundation CheMeleon`) will reduce Track 1 `MA-RAE` and improve Track 2 `hERG_Tier` `MCC` over the vanilla D-MPNN baseline—especially on lower-N endpoints (`HLM_CLint`, `MDCK-MDR1_Papp`) and when paired with properly calibrated FFN fine-tuning and leak-free descriptor preprocessing.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold Murcko scaffold CV (`--splits-file data/processed/scaffold_5fold_splits.json`) covering all `6,509` training molecules (`4,556` train / `651` val / `1,302` test per fold; zero scaffold leakage).
- **Clean Descriptor Caching (`descriptors.py`):** Chemprop's built-in `v1_rdkit_2d_normalized` produces occasional `NaN`s (Gasteiger partial-charge descriptors on hypervalent/metal-containing compounds) that are not imputed internally. We precompute `v1_rdkit_2d_normalized` (200 CDF-normalized descriptors in `[0, 1]`, `NaN → 0.5` prior median) and `morgan_count` (2,048 dims) into `.npz` arrays passed via `--descriptors-path`.
- **Ablations & Adaptive HPO (10 total rounds on identical 5-fold splits):**
  - Rounds `t01–t04`: 4 core ablations isolating L1 loss (`mae`), `v1_rdkit_2d_normalized`, and `CheMeleon` (`d_h=2048`, `depth=6`, `mean` aggregation, offline local weights at `models/foundation/.chemprop/chemeleon_mp.pt`).
  - Rounds `t05–t10`: Targeted HPO over `ffn_hidden_dim` (`300`, `512`, `1024`), `ffn_num_layers` (`1`, `2`), `dropout` (`0.0–0.3`), `batch_norm` (`False`/`True`), `max_lr` (`3e-4–1e-3`), `batch_size` (`32`, `64`, `128`), `warmup_epochs` (`2–4`), descriptor sets (`none`, `v1_rdkit_2d_normalized`, `v1_rdkit_2d_normalized + morgan_count`), and `--no-descriptor-scaling`.
- **Track 2 (`hERG_Tier`) Calibration:** Evaluated fixed `(30, 70)` cutoffs vs leak-free nested 5-fold CV MCC threshold optimization (grid-searching `(t1, t2)` on the 4 training folds and evaluating on the held-out outer fold).
- **Checkpoints & Inference:** Retained only the winning 5-fold `best.pt` checkpoints in `models/chemprop_mae_rdkit2d_chemeleon/best/` (deleting intermediate trial checkpoints after scoring). Generated and strictly verified 2,789-row `submission/adme_rptec.csv` and `submission/herg.csv` via `predict.py` and `src.submission.save_and_verify_submissions`.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and ablation runs.
- 2026-12-16 12:11:51 [Prep] Precomputed NaN-free descriptor caches (`v1_rdkit_2d_normalized`, `morgan_count`, `rdkit_2d`, combined) for 6,509 train + 2,789 test mols in 75s (imputing Gasteiger `NaN`s in `[0,1]` CDF descriptors to `0.5`).
- 2026-12-16 12:17:54 [Ablation t01] D-MPNN + MAE, no desc, ffn=300x1, drop=0.0, lr=1e-3, bs=64 → OOF MA-RAE 0.7464 (new best) | HLM 0.8728, MDCK 0.7205, PPB 0.5489, RPTEC 0.8432 | hERG MCC 0.4865 (nested 0.5011).
- 2026-12-16 12:20:53 [Ablation t02] D-MPNN + MAE, rdkit2d (StandardScaled), ffn=300x1, drop=0.0, lr=1e-3, bs=64 → OOF MA-RAE 0.7849 (+0.0385, early overfit ep 4–13) | HLM 0.8918, MDCK 0.7631, PPB 0.6306, RPTEC 0.8540 | hERG MCC 0.4602 (nested 0.5003).
- 2026-12-16 12:28:52 [Ablation t03] CheMeleon + MAE, rdkit2d (StandardScaled), ffn=300x1, drop=0.0, lr=1e-3, bs=64 → OOF MA-RAE 0.7448 (-0.0016, new best) | HLM 0.8437, MDCK 0.7367, PPB 0.5522, RPTEC 0.8464 | hERG MCC 0.5080 (nested 0.5310).
- 2026-12-16 12:34:45 [Ablation t04] CheMeleon + MAE, no desc, ffn=300x1, drop=0.0, lr=1e-3, bs=64 → OOF MA-RAE 0.7485 (+0.0037, peaked ep 3–9) | HLM 0.8550, MDCK 0.7340, PPB 0.5645, RPTEC 0.8405 | hERG MCC 0.4885 (nested 0.5092).
- 2026-12-16 12:41:59 [HPO t05] CheMeleon + rdkit2d (StandardScaled), ffn=512x2, drop=0.2, bn=True, lr=3e-4, bs=64 → OOF MA-RAE 0.7543 (+0.0095) | HLM 0.8600, MDCK 0.7443, PPB 0.5633, RPTEC 0.8495 | hERG MCC 0.5011 (nested 0.5111).
- 2026-12-16 12:53:29 [HPO t06] CheMeleon + rdkit2d (StandardScaled), ffn=1024x2, drop=0.3, bn=True, lr=5e-4, bs=32 → OOF MA-RAE 0.7495 (+0.0047) | HLM 0.8516, MDCK 0.7322, PPB 0.5692, RPTEC 0.8449 | hERG MCC 0.4762 (nested 0.5096).
- 2026-12-16 13:03:23 [HPO t07] CheMeleon + rdkit2d+morgan_count (2248d), ffn=512x2, drop=0.2, bn=True, lr=3e-4, bs=64 → OOF MA-RAE 0.7730 (+0.0283, sparse FP overfit ep 3–8) | HLM 0.8787, MDCK 0.7686, PPB 0.5872, RPTEC 0.8577 | hERG MCC 0.4546 (nested 0.4914).
- 2026-12-16 13:03:50 [Diagnostic] Audited `StandardScaler` on `v1_rdkit_2d_normalized`: rare functional-group columns explode to `67.5σ` on held-out scaffolds (5 columns >`20σ`), while `BatchNorm1d(2048)` distorts CheMeleon's pretrained embeddings. Switched to `--no-descriptor-scaling` + `bn=False`.
- 2026-12-16 13:15:22 [HPO t08] CheMeleon + rdkit2d (no-scale), ffn=512x2, drop=0.1, bn=False, lr=5e-4, bs=64 → OOF MA-RAE 0.7392 (-0.0055, new best) | HLM 0.8410, MDCK 0.7325, PPB 0.5417, RPTEC 0.8417 | hERG MCC 0.5107 (nested 0.4940).
- 2026-12-16 13:26:52 [HPO t09] CheMeleon + rdkit2d (no-scale), ffn=512x1, drop=0.2, bn=False, lr=1e-3, bs=128 → OOF MA-RAE 0.7461 (+0.0069) | HLM 0.8513, MDCK 0.7402, PPB 0.5471, RPTEC 0.8459 | hERG MCC 0.4771 (nested 0.4912).
- 2026-12-16 13:35:23 [HPO t10] CheMeleon + rdkit2d (no-scale), ffn=1024x2, drop=0.2, bn=False, lr=3e-4, warmup=4, bs=32 → OOF MA-RAE 0.7356 (-0.0036, new best) | HLM 0.8358, MDCK 0.7154, PPB 0.5312, RPTEC 0.8600 | hERG MCC 0.5022 (nested 0.5216 @ 35.0/58.0).
- 2026-12-16 13:35:48 [Submission] Exported and verified 5-fold ensemble predictions from `t10` (`submission/adme_rptec.csv` and `submission/herg.csv`, 2,789 rows each, zero NaNs/Infs, all log10 targets >0, hERG tier split 73.4% / 17.1% / 9.5%).

# Metrics

## Core Ablations & HPO Progression (Frozen 5-Fold Scaffold CV, N = 6,509)

| Trial | Backbone | Features (Scale) | FFN / Drop / BN | LR / BS | OOF MA-RAE (↓) | HLM | MDCK | PPB | RPTEC | hERG MCC (30/70) | hERG MCC (Nested) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `t01` | D-MPNN | None | 300×1 / 0.0 / F | 1e-3 / 64 | 0.7464 | 0.8728 | 0.7205 | 0.5489 | 0.8432 | 0.4865 | 0.5011 |
| `t02` | D-MPNN | RDKit2D-norm (Std) | 300×1 / 0.0 / F | 1e-3 / 64 | 0.7849 | 0.8918 | 0.7631 | 0.6306 | 0.8540 | 0.4602 | 0.5003 |
| `t03` | CheMeleon | RDKit2D-norm (Std) | 300×1 / 0.0 / F | 1e-3 / 64 | 0.7448 | 0.8437 | 0.7367 | 0.5522 | 0.8464 | 0.5080 | **0.5310** |
| `t04` | CheMeleon | None | 300×1 / 0.0 / F | 1e-3 / 64 | 0.7485 | 0.8550 | 0.7340 | 0.5645 | **0.8405** | 0.4885 | 0.5092 |
| `t05` | CheMeleon | RDKit2D-norm (Std) | 512×2 / 0.2 / T | 3e-4 / 64 | 0.7543 | 0.8600 | 0.7443 | 0.5633 | 0.8495 | 0.5011 | 0.5111 |
| `t06` | CheMeleon | RDKit2D-norm (Std) | 1024×2 / 0.3 / T | 5e-4 / 32 | 0.7495 | 0.8516 | 0.7322 | 0.5692 | 0.8449 | 0.4762 | 0.5096 |
| `t07` | CheMeleon | RDKit2D + MorganCnt (Std) | 512×2 / 0.2 / T | 3e-4 / 64 | 0.7730 | 0.8787 | 0.7686 | 0.5872 | 0.8577 | 0.4546 | 0.4914 |
| `t08` | CheMeleon | RDKit2D-norm (Raw) | 512×2 / 0.1 / F | 5e-4 / 64 | 0.7392 | 0.8410 | 0.7325 | 0.5417 | 0.8417 | **0.5107** | 0.4940 |
| `t09` | CheMeleon | RDKit2D-norm (Raw) | 512×1 / 0.2 / F | 1e-3 / 128 | 0.7461 | 0.8513 | 0.7402 | 0.5471 | 0.8459 | 0.4771 | 0.4912 |
| **`t10`** | **CheMeleon** | **RDKit2D-norm (Raw)** | **1024×2 / 0.2 / F** | **3e-4 / 32** | **0.7356** | **0.8358** | **0.7154** | **0.5312** | 0.8600 | 0.5022 | 0.5216 |

## Full OOF Metrics — Best Model (`t10_chemeleon_rdkit2d_noscale_drop02_ffn1024x2_lr3e4_bs32`)

| Target | Scale | N | RAE | MAE | RMSE | R² | Spearman ρ | MCC | Acc | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` | log10 | 3,629 | 0.8358 | 0.2922 | 0.3749 | 0.2061 | 0.5032 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 1,961 | 0.7154 | 0.3973 | 0.5940 | 0.3092 | 0.6154 | — | — | — |
| `PPB_fu` | log10 | 4,226 | 0.5312 | 0.2709 | 0.4249 | 0.5709 | 0.7993 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.8600 | 15.6833 | 21.8962 | 0.1544 | 0.4082 | — | — | — |
| `hERG_Inhibition` | linear | 6,479 | 0.5337 | 13.2458 | 20.3810 | 0.5730 | 0.6816 | — | — | — |
| `hERG_Tier` (30/70 fixed) | 3-class | 6,479 | — | — | — | — | — | 0.5022 | 0.7538 | 0.6441 |
| `hERG_Tier` (nested-CV 35/58) | 3-class | 6,479 | — | — | — | — | — | **0.5216** | **0.7731** | 0.6433 |

- **Track 1 (ADME & RPTEC) Full OOF MA-RAE:** **`0.7356`** (fold mean `0.7373 ± 0.0143`; vs `0.7970` MSE baseline on repeated splits and `0.7464` vanilla D-MPNN + MAE on identical frozen splits).
- **Track 2 (`hERG_Tier`) Full OOF MCC:** **`0.5022`** at fixed `(30, 70)` (`0.5025 ± 0.0173`), improving to **`0.5216`** (`+0.0194`) via leak-free nested 5-fold CV threshold tuning (fold thresholds `[34,60]`, `[34,54]`, `[34,60]`, `[34,60]`, `[39,56]`; mean `35.0 / 58.0`).

# Conclusions and conjectures

- **L1 (`mae`) loss is the single largest first-order win:** Switching vanilla D-MPNN from MSE to MAE immediately brought frozen 5-fold OOF MA-RAE to `0.7464` (vs `0.7970` MSE baseline), with huge gains on `PPB_fu` (`0.5489`), `MDCK-MDR1_Papp` (`0.7205`), and `RPTEC_Cytotoxicity` (`0.8432`).
- **Two subtle pitfalls hid CheMeleon + RDKit2D's true gain until diagnosed:**
  1. **Descriptor scaling blowup (`67.5σ`):** Applying Chemprop's default `StandardScaler` on top of already CDF-normalized `[0, 1]` `v1_rdkit_2d_normalized` descriptors inflated rare functional-group columns to `>20–67.5σ` on unseen test scaffolds (crippling `t02` from `0.746 → 0.785` and handicapping `t03/t05/t06`). Passing `--no-descriptor-scaling` immediately unlocked `-0.0055` to `-0.0092` MA-RAE.
  2. **`BatchNorm` hurts pretrained CheMeleon:** Adding `--batch-norm` (`BatchNorm1d(2048)`) after CheMeleon's `mean` pooling distorted the pretrained embedding geometry and hurt scaffold transfer (`t05`: `0.7543`, `t06`: `0.7495` vs `t08`: `0.7392`, `t10`: `0.7356`).
- **Sparse Morgan counts hurt neural FFNs:** Concatenating 2,048 `morgan_count` features (`t07`: `0.7730`) caused immediate scaffold overfitting (peaking at epochs 3–8); sparse fingerprints are far better suited for GBDT/kernel models and late ensembling.
- **Architecture & LR synergy (`t10`):** Combining CheMeleon (`d_h=2048`) + unscaled clean `v1_rdkit_2d_normalized` (`200d`) + a wider 2-layer FFN (`1024×2`, `dropout=0.2`, `batch_norm=False`) + gentler fine-tuning (`max_lr=3e-4`, `warmup=4`, `bs=32`) delivered the best overall MA-RAE (`0.7356`) and best-in-experiment RAEs across all three ADME endpoints (`HLM 0.8358`, `MDCK 0.7154`, `PPB 0.5312`).
- **Target-specific trade-off & ensembling conjecture:** Notably, `RPTEC_Cytotoxicity` was stronger in simpler/unregularized or no-descriptor models (`t04: 0.8405`, `t08: 0.8417`, `t01: 0.8432`) than `t10` (`0.8600`). Ensembling `t10` CheMeleon OOF predictions with GBDT / Tanimoto kernel / censored-MAE models (and optionally per-endpoint weights) should yield further `MA-RAE` reduction on `RPTEC_Cytotoxicity` while preserving `t10`'s standout `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu` accuracy.
- **hERG threshold calibration:** Nested-CV tuning shifted cutoffs inward from `(30, 70)` to `(35, 58)` (`MCC 0.5022 → 0.5216`), directly counteracting regression tail compression and restoring realistic test tier proportions (`73.4% / 17.1% / 9.5%` vs baseline's `61.5% / 34.1% / 4.4%`).
