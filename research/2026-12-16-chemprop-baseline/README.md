# 2026-12-16-chemprop-baseline

## Hypothesis

A default multitask Chemprop v2 D-MPNN trained jointly on all 5 continuous endpoints (`log10`-transformed for `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`; linear for `RPTEC_Cytotoxicity`, `hERG_Inhibition`), with `hERG_Tier` derived via the exact `<30` / `30–70` / `≥70` cutoffs, provides a fast, valid end-to-end baseline that beats the constant-mean predictor (`MA-RAE < 1.0`, `MCC > 0`).

## Methodology

- **Data:** `data/raw/pharebio_train.csv` (6,509 uncensored compounds) prepared into `data/processed/train_multitask.csv` with `np.log10` applied to `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu`.
- **Model:** `chemprop 2.3.1` multitask regression D-MPNN (`depth=3`, `message_hidden_dim=300`, `ffn_hidden_dim=300`, `ffn_num_layers=1`, default MSE loss, `batch_size=64`, `epochs=30`, `patience=10`, NoamLR).
- **Validation:** 5 repeated `SCAFFOLD_BALANCED` 80/10/10 splits (`--num-replicates 5`, seeds 42–46; note: repeated splits with overlap, not non-overlapping 5-fold CV).
- **Inference:** 5-model ensemble via `chemprop predict`, inverse `10 ** y` on log10 targets (`PPB_fu` clipped to `[1e-6, 1.0]`), `hERG_Tier` thresholded at `30` and `70`.
- **Code / Artifacts:** `train.py`, `predict.py`, `metrics.csv`, `submission/adme_rptec.csv`, `submission/herg.csv`, `models/chemprop_baseline/`.

# Lab journal

- 2026-12-16 10:44:33 Downloaded `openadmet/pharebio-challenge-train-test` (`6,509` train, `2,789` test, `6,514` raw) into `data/raw/`. Verified `hERG_Tier` matches `hERG_Inhibition` thresholds at 100%.
- 2026-12-16 10:46:13 Launched 5-replicate multitask Chemprop training on RTX 4090 (`torch 2.15.0+cu132`).
- 2026-12-16 10:47:43 Finished training all 5 replicates in 1m35s.
- 2026-12-16 11:02:08 Computed `RAE`, `MA-RAE`, and `MCC` across replicates; generated and verified both 2,789-row submission CSVs.
- 2026-12-16 11:04:16 Audited `models/chemprop_baseline/splits.json`: 5 test splits contain 3,250 rows across 2,627 unique molecules (623 overlaps) — not full OOF CV.
- 2026-12-16 11:09:00 (08:09 UTC) Submitted baseline CSVs to leaderboard: Track 1 `MA-RAE = 0.81 ± 0.011`, Track 2 `MCC = 0.35 ± 0.022`.

# Metrics

Mean held-out test metrics across 5 repeated `SCAFFOLD_BALANCED` splits:

| Target | Scale | N (avg) | RAE | MAE | RMSE | R² | Spearman ρ | MCC | Acc | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` | log10 | 377.6 | 0.9042 | 0.3169 | 0.3867 | 0.1548 | 0.4047 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 202.8 | 0.7729 | 0.4297 | 0.5973 | 0.3192 | 0.6049 | — | — | — |
| `PPB_fu` | log10 | 439.0 | 0.6282 | 0.3154 | 0.4473 | 0.4998 | 0.7645 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 565.6 | 0.8828 | 16.0141 | 21.0913 | 0.1938 | 0.4002 | — | — | — |
| `hERG_Inhibition` | linear | 645.2 | 0.5711 | 14.2608 | 21.5819 | 0.5387 | 0.6692 | — | — | — |
| `hERG_Tier` | 3-class | 645.2 | — | — | — | — | — | 0.4609 | 0.7098 | 0.6223 |

| Track | Metric | Local Scaffold Split | Public LB (2026-12-16 08:09 UTC) |
|---|---|---:|---:|
| Track 1 (ADME & RPTEC) | MA-RAE (↓) | `0.7970 ± 0.0327` | `0.81 ± 0.011` |
| Track 2 (`hERG_Tier`) | MCC (↑) | `0.4609 ± 0.0106` | `0.35 ± 0.022` |

# Conclusions and conjectures

- End-to-end pipeline works cleanly and beats the mean baseline on every endpoint.
- **CV vs LB calibration:** Track 1 scaffold validation (`0.797`) aligns closely with LB (`0.81`). Track 2 drops sharply from local (`0.461`) to LB (`0.35`), consistent with MSE regression shrinking predictions on harder/shifted test scaffolds toward the mean (`~31%`), causing massive Tier 1 over-prediction (`34.1%` vs `16.3%` train) and Tier 2 starvation (`4.4%` vs `16.4%` train).
- `PPB_fu` (`RAE 0.628`, `ρ 0.765`) and `hERG_Inhibition` (`RAE 0.571`, `ρ 0.669`) show strong signal; `HLM_CLint` (`RAE 0.904`) and `RPTEC_Cytotoxicity` (`RAE 0.883`) are the biggest bottlenecks driving `MA-RAE`.
- Three clear priorities for follow-ups:
  1. **Validation:** Replace overlapping `--num-replicates` with a frozen non-overlapping 5-fold scaffold CV (`splits.json`) shared across all experiments (and check test-vs-train scaffold similarity to see if harder cluster/Butina splits better mirror Track 2 LB).
  2. **Loss & features:** Switch MSE → L1 (`mae`) to directly optimize RAE, and add global physchem descriptors (`rdkit_2d`) + CheMeleon / GBDT models.
  3. **Track 2 (`hERG_Tier`) MCC:** Directly address the `0.461 → 0.35` drop with direct 3-class / ordinal classification and OOF MCC threshold optimization instead of fixed `30`/`70` regression cutoffs.
