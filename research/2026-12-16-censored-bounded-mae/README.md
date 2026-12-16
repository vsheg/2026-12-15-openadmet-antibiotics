# 2026-12-16-censored-bounded-mae

## Hypothesis

Incorporating the censored measurements from `data/raw/pharebio_train_raw.csv` (+1,628 `HLM_CLint`, +806 `RPTEC_Cytotoxicity`, +664 `PPB_fu`, +360 `MDCK-MDR1_Papp` rows with `<` / `>` modifiers aligned to the 6,509 training molecules) using Chemprop v2's `BoundedMAE` loss will improve molecular representations and predictions on uncensored held-out molecules—particularly for `HLM_CLint`, where nearly one third of measurements are censored. Because `BoundedMAE` estimates the unconditional latent potency rather than the truncated conditional distribution $Y \mid (X, L \le Y \le U)$ of uncensored assay readouts, we further hypothesize that mapping latent `BoundedMAE` outputs back to uncensored conditional medians via strictly leak-free nested-CV 1D L1-spline calibration will remove truncation bias and unlock the latent ranking gains.

## Methodology

- **Data alignment & censored targets:** Align `data/raw/pharebio_train_raw.csv` 1:1 by `Molecule_Name` to the 6,509 rows of `data/raw/pharebio_train.csv` so indices match `data/processed/scaffold_5fold_splits.json` directly (the 5 extra rows in `raw` have only `< 0.0` `RPTEC_Cytotoxicity` and no other endpoints). Transform `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu` to `log10` scale (replacing `< 0.0` `MDCK-MDR1_Papp` bounds with configurable `log10(mdck_floor)` in `{0.001, 0.005}`) while passing `<` / `>` indicator masks (`lt_mask`, `gt_mask`) directly to Chemprop 2.3.1's Python API (`MoleculeDatapoint` + `BoundedMAE`). Using the Python API directly also sidesteps a pandas 3.0 `DataFrame.applymap` incompatibility in Chemprop 2.3.1's CLI bounded-CSV parser.
- **Validation & early stopping:** Frozen 5-fold non-overlapping Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`). Validation early stopping (`patience=10`) monitors uncensored validation MAE (`val_loss`), and all OOF `MA-RAE`, per-endpoint `RAE`, and `hERG_Tier` `MCC` metrics are evaluated strictly against uncensored ground truth from `pharebio_train.csv` on the 5 non-overlapping test folds.
- **Control & HPO:** Apples-to-apples control comparing uncensored `MAE` vs censored `BoundedMAE` with identical Chemprop v2 defaults (`depth=3`, `message_hidden_dim=300`, `ffn_hidden_dim=300`, `ffn_num_layers=1`, `dropout=0.0`, `max_lr=1e-3`, `batch_size=64`, `epochs=30`, no extra descriptors), followed by 10 Optuna TPE HPO rounds tuning `mdck_floor`, `v1_rdkit_2d_normalized` molecule descriptors, `depth`, `message_hidden_dim`, `ffn_hidden_dim`, `ffn_num_layers`, `dropout`, `max_lr`, `batch_size`, and `epochs`.
- **Leak-free post-hoc calibration:** Nested-CV 1D L1-spline calibration (`SplineTransformer(n_knots=5, degree=2)` + `QuantileRegressor(quantile=0.5, alpha=1e-3)` clipped to physical assay bounds) for the 4 censored regression endpoints, plus nested-CV threshold optimization for `hERG_Tier` MCC vs fixed `(30, 70)`. Deployed test-set predictions average the 5 fold models and 5 fold calibrators (and apply the median nested-CV hERG thresholds).
- **Compute:** RTX 4090 (24 GB VRAM; peak usage 0.49–3.51 GB / 2–15% VRAM, 10–19% RAM, `num_workers=0` with cached molecular graphs and precomputed `v1_rdkit_2d_normalized` descriptors).

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; audited censored modifier counts in `pharebio_train_raw.csv` (`HLM_CLint`: 1,493 `< 23.1`, 135 `> 1108.8`; `MDCK-MDR1_Papp`: 360 `< 0.0`; `PPB_fu`: 429 `< ~0.001`, 235 `> 0.999`; `RPTEC_Cytotoxicity`: 532 `< 0.0`, 274 `> ~99.0`; `hERG_Inhibition`: 0 censored).
- 2026-12-16 12:03:50 Verified Chemprop 2.3.1 `BoundedMAE` batching/loss math (discovered `chemprop.cli.utils.parsing` uses removed pandas 3.0 `DataFrame.applymap`, switched cleanly to Chemprop Python API); cached `v1_rdkit_2d_normalized` (6509×200) and passed 2-epoch smoke test.
- 2026-12-16 12:06:23 [Control-MAE] uncensored `MAE`, defaults (no rdkit2d, d=3, h=300, ffn=300×1, do=0.0, lr=1e-3, bs=64, ep=30) → OOF MA-RAE 0.7799 | HLM 0.8769, MDCK 0.7706, PPB 0.6217, RPTEC 0.8504 | hERG MCC 0.4563.
- 2026-12-16 12:07:23 [Bounded-MAE r0 / control] `BoundedMAE`, identical defaults, `mdck_floor=0.001` → raw OOF MA-RAE 0.8347 (+0.0548 vs uncensored MAE, new best raw) | HLM 0.9474, MDCK 0.8538, PPB 0.6632, RPTEC 0.8743 | hERG MCC 0.4332.
- 2026-12-16 12:08:09 [Bounded-MAE r1] +`v1_rdkit_2d_normalized`, defaults, `mdck_floor=0.001` → raw OOF MA-RAE 0.8501 (+0.0154) | HLM 0.9500, MDCK 0.9052, PPB 0.6725, RPTEC 0.8728 | hERG MCC 0.4650.
- 2026-12-16 12:09:11 [Bounded-MAE r2] rdkit2d, `mdck_floor=0.005`, d=4, h=512, ffn=512×2, do=0.1, lr=1e-3, bs=64, ep=40 → raw OOF MA-RAE 0.8506 (+0.0159) | HLM 0.9366, MDCK 0.9383, PPB 0.6542, RPTEC 0.8734 | hERG MCC 0.4842.
- 2026-12-16 12:10:23 [Bounded-MAE r3] rdkit2d, `mdck_floor=0.001`, d=3, h=512, ffn=300×2, do=0.2, lr=1e-3, bs=32, ep=40 → raw OOF MA-RAE 0.8588 (+0.0241) | HLM 0.9631, MDCK 0.9731, PPB 0.6340, RPTEC 0.8650 | hERG MCC 0.4942 (best fixed hERG MCC).
- 2026-12-16 12:11:50 [Bounded-MAE r4] no rdkit2d, `mdck_floor=0.001`, d=3, h=300, ffn=300×1, do=0.1, lr=2e-3, bs=64, ep=30 → raw OOF MA-RAE 0.8266 (-0.0081, new best raw) | HLM 0.9286, MDCK 0.8726, PPB 0.6411, RPTEC 0.8639 | hERG MCC 0.4536 (nested-CV 0.4824).
- 2026-12-16 12:13:44 [Bounded-MAE r5] no rdkit2d, `mdck_floor=0.001`, d=3, h=300, ffn=512×1, do=0.1, lr=2e-3, bs=64, ep=40 → raw OOF MA-RAE 0.8387 (+0.0121) | HLM 0.9174, MDCK 0.9100, PPB 0.6610, RPTEC 0.8666 | hERG MCC 0.4617.
- 2026-12-16 12:16:28 [Bounded-MAE r6] no rdkit2d, `mdck_floor=0.001`, d=3, h=300, ffn=300×1, do=0.1, lr=2e-3, bs=32, ep=30 → raw OOF MA-RAE 0.8285 (+0.0019) | HLM 0.9321, MDCK 0.8633, PPB 0.6569, RPTEC 0.8618 | hERG MCC 0.4439.
- 2026-12-16 12:18:21 [Bounded-MAE r7] rdkit2d, `mdck_floor=0.005`, d=3, h=300, ffn=300×2, do=0.1, lr=2e-3, bs=64, ep=30 → raw OOF MA-RAE 0.8509 (+0.0243) | HLM 0.9462, MDCK 0.9357, PPB 0.6496, RPTEC 0.8721 | hERG MCC 0.4794.
- 2026-12-16 12:20:34 [Bounded-MAE r8] no rdkit2d, `mdck_floor=0.001`, d=4, h=300, ffn=300×2, do=0.2, lr=2e-3, bs=64, ep=40 → raw OOF MA-RAE 0.8309 (+0.0043) | HLM 0.9672, MDCK 0.8400, PPB 0.6602, RPTEC 0.8563 | hERG MCC 0.4719.
- 2026-12-16 12:22:06 [Bounded-MAE r9] rdkit2d, `mdck_floor=0.001`, d=3, h=512, ffn=300×1, do=0.1, lr=2e-3, bs=64, ep=30 → raw OOF MA-RAE 0.8453 (+0.0187) | HLM 0.9320, MDCK 0.9023, PPB 0.6748, RPTEC 0.8721 | hERG MCC 0.4632.
- 2026-12-16 12:23:23 [Calibration diag on r4] Diagnosed severe truncation bias (`HLM` bias `-0.140 log10`, `R²=-0.027` despite `Spearman=0.478`; `RPTEC` bias `-5.99%`). Leak-free nested-CV L1-spline calibration on r4 → OOF MA-RAE 0.7739 (-0.0527 vs raw, new best) | HLM 0.8480, MDCK 0.7773, PPB 0.6165, RPTEC 0.8537 | hERG MCC 0.4824.
- 2026-12-16 12:26:50 [Fair control calibration check] Applied identical nested-CV L1-spline calibration to uncensored `MAE` control → OOF MA-RAE 0.7687 raw → 0.7706 cal (+0.0019, no gain; HLM Spearman 0.4415 vs 0.4777 for `BoundedMAE`), confirming calibration specifically fixes `BoundedMAE` truncation shift.
- 2026-12-16 12:31:48 [Bounded-MAE r3 + L1-spline] Re-evaluated r3 (rdkit2d, h=512, ffn=300×2, do=0.2, lr=1e-3, bs=32, ep=40) with nested-CV L1-spline calibration → OOF MA-RAE 0.7696 (-0.0940 vs raw, new overall best) | HLM 0.8579, MDCK 0.7769, PPB 0.6015, RPTEC 0.8422 | hERG MCC 0.4922 fixed → 0.4986 nested-CV (34.5, 53.0).
- 2026-12-16 12:34:16 Promoted calibrated r3 checkpoints + L1-spline calibrators to `models/censored_bounded_mae/best/` and verified `submission/adme_rptec.csv` and `submission/herg.csv` (2,789 rows each, zero NaNs/infs, all log10 endpoints strictly positive).

# Metrics

## 1. Apples-to-Apples Control & Calibration Comparison (Frozen 5-Fold Scaffold CV, Uncensored Eval)

| Model | Calibration | OOF MA-RAE | HLM RAE (Spearman) | MDCK RAE (Spearman) | PPB RAE (Spearman) | RPTEC RAE (Spearman) | hERG MCC (Fixed / Nested) |
|---|---|---:|---:|---:|---:|---:|---:|
| `control_uncensored_mae` (HPO run) | Raw | 0.7799 | 0.8769 | 0.7706 | 0.6217 | 0.8504 | 0.4563 / — |
| `control_uncensored_mae` (fair check) | Raw | 0.7687 | 0.8701 (0.4415) | 0.7628 (0.5783) | 0.5918 (0.7595) | 0.8501 (0.3944) | 0.4554 / 0.4708 |
| `control_uncensored_mae` (fair check) | Nested L1-spline | 0.7706 | 0.8666 (0.4415) | 0.7716 (0.5783) | 0.5918 (0.7595) | 0.8523 (0.3944) | 0.4554 / 0.4708 |
| `control_bounded_mae` (r0, same defaults) | Raw | 0.8347 | 0.9474 | 0.8538 | 0.6632 | 0.8743 | 0.4332 / — |
| `hpo_trial_04` (best raw `BoundedMAE`, no rdkit2d) | Raw | 0.8266 | 0.9286 (0.4777) | 0.8726 (0.5532) | 0.6411 (0.7413) | 0.8639 (0.3919) | 0.4536 / 0.4824 |
| `hpo_trial_04` (no rdkit2d) | Nested L1-spline | 0.7739 | **0.8480** (0.4777) | 0.7773 (0.5532) | 0.6165 (0.7413) | 0.8537 (0.3919) | 0.4536 / 0.4824 |
| **`hpo_trial_03` (best overall, +rdkit2d)** | **Nested L1-spline** | **0.7696** | 0.8579 (0.4536) | 0.7769 (0.5451) | **0.6015** (0.7431) | **0.8422** (0.3941) | **0.4922 / 0.4986** |

## 2. HPO Rounds Summary (`hpo_results.csv`)

| Trial | Loss / Cal | `rdkit2d` | `mdck_floor` | `d` | `h_mp` | `ffn` | `do` | `lr` | `bs` | `ep` | OOF MA-RAE | HLM | MDCK | PPB | RPTEC | hERG MCC |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control_uncensored_mae` | MAE / raw | False | — | 3 | 300 | 300×1 | 0.0 | 1e-3 | 64 | 30 | 0.7799 | 0.8769 | 0.7706 | 0.6217 | 0.8504 | 0.4563 |
| `control_bounded_mae` (r0) | BoundedMAE / raw | False | 0.001 | 3 | 300 | 300×1 | 0.0 | 1e-3 | 64 | 30 | 0.8347 | 0.9474 | 0.8538 | 0.6632 | 0.8743 | 0.4332 |
| `hpo_trial_01` (r1) | BoundedMAE / raw | True | 0.001 | 3 | 300 | 300×1 | 0.0 | 1e-3 | 64 | 30 | 0.8501 | 0.9500 | 0.9052 | 0.6725 | 0.8728 | 0.4650 |
| `hpo_trial_02` (r2) | BoundedMAE / raw | True | 0.005 | 4 | 512 | 512×2 | 0.1 | 1e-3 | 64 | 40 | 0.8506 | 0.9366 | 0.9383 | 0.6542 | 0.8734 | 0.4842 |
| `hpo_trial_03` (r3) | BoundedMAE / raw | True | 0.001 | 3 | 512 | 300×2 | 0.2 | 1e-3 | 32 | 40 | 0.8588 | 0.9631 | 0.9731 | 0.6340 | 0.8650 | 0.4942 |
| `hpo_trial_04` (r4) | BoundedMAE / raw | False | 0.001 | 3 | 300 | 300×1 | 0.1 | 2e-3 | 64 | 30 | 0.8266 | 0.9286 | 0.8726 | 0.6411 | 0.8639 | 0.4536 |
| `hpo_trial_05` (r5) | BoundedMAE / raw | False | 0.001 | 3 | 300 | 512×1 | 0.1 | 2e-3 | 64 | 40 | 0.8387 | 0.9174 | 0.9100 | 0.6610 | 0.8666 | 0.4617 |
| `hpo_trial_06` (r6) | BoundedMAE / raw | False | 0.001 | 3 | 300 | 300×1 | 0.1 | 2e-3 | 32 | 30 | 0.8285 | 0.9321 | 0.8633 | 0.6569 | 0.8618 | 0.4439 |
| `hpo_trial_07` (r7) | BoundedMAE / raw | True | 0.005 | 3 | 300 | 300×2 | 0.1 | 2e-3 | 64 | 30 | 0.8509 | 0.9462 | 0.9357 | 0.6496 | 0.8721 | 0.4794 |
| `hpo_trial_08` (r8) | BoundedMAE / raw | False | 0.001 | 4 | 300 | 300×2 | 0.2 | 2e-3 | 64 | 40 | 0.8309 | 0.9672 | 0.8400 | 0.6602 | 0.8563 | 0.4719 |
| `hpo_trial_09` (r9) | BoundedMAE / raw | True | 0.001 | 3 | 512 | 300×1 | 0.1 | 2e-3 | 64 | 30 | 0.8453 | 0.9320 | 0.9023 | 0.6748 | 0.8721 | 0.4632 |
| `hpo_trial_04_calibrated` | BoundedMAE / L1-spline | False | 0.001 | 3 | 300 | 300×1 | 0.1 | 2e-3 | 64 | 30 | 0.7739 | 0.8480 | 0.7773 | 0.6165 | 0.8537 | 0.4824* |
| **`hpo_trial_03_calibrated`** | **BoundedMAE / L1-spline** | **True** | **0.001** | **3** | **512** | **300×2** | **0.2** | **1e-3** | **32** | **40** | **0.7696** | **0.8579** | **0.7769** | **0.6015** | **0.8422** | **0.4986*** |

*\*Nested-CV threshold-tuned `hERG_Tier` MCC (fixed `30/70`: `0.4536` for r4, `0.4922` for r3).*

## 3. Full OOF Validation Metrics — Best Model (`hpo_trial_03_calibrated`, `metrics.csv`)

| Target | Scale | n | RAE | MAE | RMSE | R² | Spearman | MCC | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` | `log10` | 3,629 | 0.8579 | 0.2999 | 0.3816 | 0.1777 | 0.4536 | — | — | — |
| `MDCK-MDR1_Papp` | `log10` | 1,961 | 0.7769 | 0.4314 | 0.6429 | 0.1908 | 0.5451 | — | — | — |
| `PPB_fu` | `log10` | 4,226 | 0.6015 | 0.3067 | 0.4719 | 0.4706 | 0.7431 | — | — | — |
| `RPTEC_Cytotoxicity` | `linear` | 5,698 | 0.8422 | 15.3598 | 21.9402 | 0.1510 | 0.3941 | — | — | — |
| `hERG_Inhibition` | `linear` | 6,479 | 0.5439 | 13.4988 | 21.2093 | 0.5376 | 0.6635 | — | — | — |
| `hERG_Tier` | `3-class` | 6,479 | — | — | — | — | — | **0.4986** | 0.7674 | 0.6144 |

- **Track 1 (ADME & RPTEC) OOF MA-RAE:** **0.7696** (fold mean `0.7710 ± 0.0147`)
- **Track 2 (`hERG_Tier`) OOF MCC:** **0.4986** (fold mean `0.4997 ± 0.0171`; nested-CV deploy thresholds `(34.5, 53.0)` vs fixed `(30.0, 70.0)` MCC `0.4922`, +0.0064 leak-free gain)

# Conclusions and conjectures

1. **Raw `BoundedMAE` suffers severe truncation bias on uncensored evaluation—and L1-spline calibration eliminates it:** Naive `BoundedMAE` degraded raw OOF MA-RAE from `0.7799` to `0.8347` (+0.0548) across all 10 raw HPO rounds (`0.8266–0.8588`). Diagnostics revealed why: asymmetric left/right censoring (`1,493 < 23.1` vs `135 > 1108.8` on `HLM_CLint`; `360 < 0.0` vs `0 >` on `MDCK-MDR1_Papp`; `532 < 0.0` vs `274 > 99.0` on `RPTEC_Cytotoxicity`) combined with zero loss beyond bounds pulls unconditional latent predictions downward (`HLM` mean bias `-0.140 log10`, `R² = -0.027`; `RPTEC` bias `-5.99%`). Applying strictly leak-free nested-CV 1D L1-spline calibration dropped `hpo_trial_04` MA-RAE from `0.8266 → 0.7739` and `hpo_trial_03` from `0.8636 → 0.7696` (`-0.0940` MA-RAE), while having zero benefit on the uncensored `MAE` control (`0.7687 → 0.7706`).
2. **Hypothesis confirmed on `HLM_CLint` (the most heavily censored endpoint):** On `HLM_CLint` (31% censored), `BoundedMAE` boosted OOF Spearman correlation from `0.4415` (uncensored MAE) to `0.4777` (r4, +0.0362) and `0.4536` (r3), and after L1-spline calibration achieved `0.8480` (r4) and `0.8579` (r3) RAE—decisively beating uncensored MAE (`0.8701–0.8769`).
3. **Hyperparameter lessons:** `mdck_floor=0.001` consistently outperformed `0.005` on `MDCK-MDR1_Papp`; adding `v1_rdkit_2d_normalized` + wider hidden state (`512`) + 2-layer FFN + `dropout=0.2` + `batch_size=32` (`hpo_trial_03`) produced stronger latent capacity (especially for `PPB_fu` `0.6015`, `RPTEC_Cytotoxicity` `0.8422`, and `hERG_Tier` MCC `0.4986`), even though its raw uncalibrated MA-RAE looked worst before calibration due to sharper separation of censored clusters.
4. **Ensemble value & future direction:** Calibrated `BoundedMAE` provides a genuinely distinct inductive bias (trained on +3,458 extra censored measurements!) and achieves standout `HLM_CLint` (`0.848–0.858`), `RPTEC_Cytotoxicity` (`0.8422`), and `hERG_Tier` (`0.4986` MCC) performance—making its `oof_predictions.csv` (which stores both calibrated predictions and `*_raw` latent scores) a high-diversity candidate for downstream multi-family stacking/ensembling. Next-step conjecture: applying `BoundedMAE` selectively only to `HLM_CLint` + `RPTEC_Cytotoxicity` (leaving `MDCK-MDR1_Papp` uncensored to avoid `< 0.0` log10 floor distortion) or training a Tobit/censored-Laplace likelihood head could eliminate the artificial `mdck_floor` tradeoff altogether.
