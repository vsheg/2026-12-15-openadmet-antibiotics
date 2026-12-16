# 2026-12-16-pretrained-mol-embeddings

## Hypothesis

Frozen molecular embeddings from pretrained chemical language models (`DeepChem/ChemBERTa-77M-MTR` and `ibm/MoLFormer-XL-both-10pct`) encode broad chemical-space priors learned from tens of millions of unlabeled molecules. Concatenating both encoders with log-compressed RDKit 2D descriptors and training regularized linear, multitask L1 neural, and L1 gradient-boosted tree heads should generalize well under strict 5-fold scaffold CV—especially on sparse endpoints (`MDCK-MDR1_Papp`, `HLM_CLint`)—and provide strong cross-family ensemble diversity.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`, 6,509 train molecules). Every `StandardScaler` and target normalizer is fit strictly inside each fold.
- **Frozen embeddings (`models/pretrained_mol_embeddings/embeddings.npz`):**
  - `DeepChem/ChemBERTa-77M-MTR` (`models/foundation/chemberta-77m-mtr`, 384-d): mean-pooled over non-padding tokens on GPU (`batch_size=128`, `bfloat16`, `max_length=512`).
  - `ibm/MoLFormer-XL-both-10pct` (`models/foundation/molformer-xl`, 768-d): mean-pooled over non-padding tokens on GPU (`batch_size=128`, `bfloat16`, `max_length=512`, `trust_remote_code=True, deterministic_eval=True`). Setting `deterministic_eval=True` with fixed seed `42` fixes MoLFormer's orthogonal random feature map across batches (avoiding batch-to-batch stochastic drift present when `deterministic_eval=False`, reducing single-vs-padded-batch max diff from `2.303` to `4.77e-7` and `bf16` vs `fp32` max diff to `0.018`).
  - **RDKit 2D descriptors:** Cached 211 descriptors (`src/features.py`), transformed via `signed_log1p(x) = sign(x) * log1p(|x|)` prior to per-fold `StandardScaler` + `[-10, 10]` clipping (linear/MLP) to stabilize heavy-tailed descriptors (e.g., `Ipc`).
- **Targets:** `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu` trained/evaluated in `log10` space (inverted via `10**y` on export); `RPTEC_Cytotoxicity` and `hERG_Inhibition` in linear space; `hERG_Tier` evaluated via both regression thresholds and direct 3-class classification.
- **Downstream heads (10 Optuna TPE rounds per family):**
  - **Linear (`linear`):** Ridge / Huber (`StandardScaler` fit on fold `train+val`).
  - **Multitask GPU MLP (`mlp`):** Residual LayerNorm-SiLU MLP predicting all 5 regression targets jointly with masked per-target MAD-normalized L1 loss (directly aligned with `MA-RAE`), early stopping on fold `val` `MA-RAE`; best config refit with a 3-seed bag (`{42, 43, 44}`) per fold.
  - **LightGBM (`lgbm`):** `LGBMRegressor(objective="regression_l1", n_jobs=4)` on embeddings + RDKit 2D with early stopping on fold `val`.
  - **Direct Multiclass `hERG_Tier` (`herg_logreg`, `herg_mlp`, `herg_lgbm`):** 3-class probabilities evaluated with raw `argmax` and nested-CV probability multipliers.
- **Zero-leakage blending & threshold tuning:** All Track 1 simplex blend weights, Track 2 regression thresholds `(t1, t2)`, multiclass probability multipliers, and hybrid meta-weights are optimized strictly inside outer nested CV (fit on the other 4 folds, evaluated on the held-out fold).

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and embedding extraction.
- 2026-12-16 12:08:40 [Check] Verified `ChemBERTa-77M-MTR` (384d) and `MoLFormer-XL` (768d) locally under `transformers 5.27.1`; caught `MoLFormer-XL` default `deterministic_eval=False` causing `2.303` batch-padding drift and `5.11` `bf16` drift—enabling `deterministic_eval=True` fixed both (`4.77e-7` padding invariance, `0.018` `bf16` diff).
- 2026-12-16 12:13:16 [Emb] Extracted `ChemBERTa-77M-MTR` `(9298, 384)` on GPU in `2.7s` (all finite).
- 2026-12-16 12:13:20 [Emb] Extracted `MoLFormer-XL` `(9298, 768)` (`deterministic_eval=True`) on GPU in `4.1s` (all finite); cached to `models/pretrained_mol_embeddings/embeddings.npz`.
- 2026-12-16 12:13:30 [Ablation] Fixed Ridge (`α=100`): ChemBERTa+2D `0.8367` beat ChemBERTa `0.8572`, MoLFormer+2D `0.8626`, Both+2D `0.8719` (unregularized 1363-d needs higher `α`), and MoLFormer `0.8787`.
- 2026-12-16 12:14:32 [Linear r0] Huber, Both+2D, α=100, ε=1.35 → OOF MA-RAE 0.8769 (baseline) | HLM 0.9767, MDCK 0.9570, PPB 0.7147, RPTEC 0.8591
- 2026-12-16 12:14:33 [Linear r1] Ridge, Both+2D, α=300 → OOF MA-RAE 0.8388 (-0.0381, new best) | HLM 0.8981, MDCK 0.8502, PPB 0.7005, RPTEC 0.9064
- 2026-12-16 12:14:35 [Linear r2] Huber, ChemBERTa, α=2915, ε=1.64 → OOF MA-RAE 0.8511 (+0.0122) | HLM 0.9200, MDCK 0.8197, PPB 0.7449, RPTEC 0.9196
- 2026-12-16 12:14:36 [Linear r3] Ridge, ChemBERTa+2D, α=16.5 → OOF MA-RAE 0.8559 (+0.0171) | HLM 0.9087, MDCK 0.8758, PPB 0.7152, RPTEC 0.9242
- 2026-12-16 12:14:36 [Linear r4] Ridge, MoLFormer+2D, α=66.7 → OOF MA-RAE 0.8755 (+0.0367) | HLM 0.9248, MDCK 0.9129, PPB 0.7323, RPTEC 0.9318
- 2026-12-16 12:14:37 [Linear r5] Ridge, MoLFormer, α=1.82 → OOF MA-RAE 0.9811 (+0.1423) | HLM 1.0040, MDCK 1.1320, PPB 0.8220, RPTEC 0.9666
- 2026-12-16 12:14:55 [Linear r6] Huber, ChemBERTa, α=3.08, ε=1.55 → OOF MA-RAE 0.8522 (+0.0134) | HLM 0.9330, MDCK 0.8588, PPB 0.7282, RPTEC 0.8889
- 2026-12-16 12:15:49 [Linear r7] Huber, MoLFormer+2D, α=5.49, ε=1.97 → OOF MA-RAE 0.9680 (+0.1292) | HLM 1.0201, MDCK 1.1632, PPB 0.7772, RPTEC 0.9116
- 2026-12-16 12:17:51 [Linear r8] Huber, Both+2D, α=1.52, ε=1.39 → OOF MA-RAE 1.0837 (+0.2448) | HLM 1.1728, MDCK 1.4118, PPB 0.8070, RPTEC 0.9430
- 2026-12-16 12:17:52 [Linear r9] Ridge, ChemBERTa, α=1617 → OOF MA-RAE 0.8681 (+0.0292) | HLM 0.9270, MDCK 0.8615, PPB 0.7737, RPTEC 0.9101
- 2026-12-16 12:18:07 [MLP r0] Both+2D, h=512x3, drop=0.30, lr=1.0e-3, wd=1.0e-3 → OOF MA-RAE 0.7820 (baseline) | HLM 0.9033, MDCK 0.7588, PPB 0.6172, RPTEC 0.8485
- 2026-12-16 12:18:16 [MLP r1] Both, h=512x2, drop=0.35, lr=1.0e-3, wd=5.0e-4 → OOF MA-RAE 0.7926 (+0.0107) | HLM 0.8911, MDCK 0.7744, PPB 0.6487, RPTEC 0.8563
- 2026-12-16 12:18:28 [MLP r2] MoLFormer, h=512x4, drop=0.11, lr=2.8e-3, wd=3.1e-3 → OOF MA-RAE 0.8090 (+0.0270) | HLM 0.9181, MDCK 0.7806, PPB 0.6671, RPTEC 0.8703
- 2026-12-16 12:18:43 [MLP r3] ChemBERTa+2D, h=512x2, drop=0.25, lr=8.6e-4, wd=2.3e-3 → OOF MA-RAE 0.7815 (-0.0005, new best) | HLM 0.8915, MDCK 0.7745, PPB 0.6105, RPTEC 0.8493
- 2026-12-16 12:19:01 [MLP r4] Both+2D, h=768x4, drop=0.22, lr=3.8e-4, wd=1.1e-3 → OOF MA-RAE 0.7898 (+0.0083) | HLM 0.9125, MDCK 0.7701, PPB 0.6182, RPTEC 0.8582
- 2026-12-16 12:19:11 [MLP r5] Both+2D, h=384x3, drop=0.17, lr=2.8e-3, wd=2.1e-3 → OOF MA-RAE 0.7828 (+0.0013) | HLM 0.9096, MDCK 0.7474, PPB 0.6217, RPTEC 0.8524
- 2026-12-16 12:19:26 [MLP r6] ChemBERTa, h=768x2, drop=0.43, lr=6.8e-4, wd=7.0e-5 → OOF MA-RAE 0.7944 (+0.0130) | HLM 0.8944, MDCK 0.7957, PPB 0.6429, RPTEC 0.8447
- 2026-12-16 12:19:43 [MLP r7] Both+2D, h=768x4, drop=0.39, lr=1.8e-3, wd=1.7e-5 → OOF MA-RAE 0.7751 (-0.0064, new best) | HLM 0.8913, MDCK 0.7564, PPB 0.6046, RPTEC 0.8480
- 2026-12-16 12:19:57 [MLP r8] Both, h=768x3, drop=0.45, lr=8.9e-4, wd=2.3e-5 → OOF MA-RAE 0.7835 (+0.0084) | HLM 0.8890, MDCK 0.7708, PPB 0.6170, RPTEC 0.8570
- 2026-12-16 12:20:10 [MLP r9] MoLFormer, h=256x2, drop=0.35, lr=6.2e-4, wd=3.4e-4 → OOF MA-RAE 0.7887 (+0.0136) | HLM 0.8892, MDCK 0.7671, PPB 0.6487, RPTEC 0.8496
- 2026-12-16 12:20:50 [MLP bag] Refit best r7 across 3 seeds/fold ({42,43,44}) → OOF MA-RAE 0.7568 (-0.0182, new best) | HLM 0.8665, MDCK 0.7334, PPB 0.5941, RPTEC 0.8334
- 2026-12-16 12:22:29 [LGBM r0] Both+2D, leaves=31, min_child=30, lr=0.030, col=0.15, sub=0.80 → OOF MA-RAE 0.7763 (baseline) | HLM 0.8841, MDCK 0.7531, PPB 0.6283, RPTEC 0.8399
- 2026-12-16 12:22:48 [LGBM r1] MoLFormer+2D, leaves=22, min_child=25, lr=0.041, col=0.10, sub=0.91 → OOF MA-RAE 0.7820 (+0.0056) | HLM 0.8828, MDCK 0.7622, PPB 0.6317, RPTEC 0.8512
- 2026-12-16 12:23:20 [LGBM r2] MoLFormer+2D, leaves=23, min_child=27, lr=0.021, col=0.16, sub=0.81 → OOF MA-RAE 0.7787 (+0.0023) | HLM 0.8787, MDCK 0.7567, PPB 0.6278, RPTEC 0.8514
- 2026-12-16 12:23:51 [LGBM r3] Both+2D, leaves=37, min_child=66, lr=0.028, col=0.13, sub=0.80 → OOF MA-RAE 0.7743 (-0.0021, new best) | HLM 0.8810, MDCK 0.7510, PPB 0.6220, RPTEC 0.8429
- 2026-12-16 12:24:08 [LGBM r4] Both+2D, leaves=62, min_child=68, lr=0.073, col=0.16, sub=0.68 → OOF MA-RAE 0.7833 (+0.0090) | HLM 0.8935, MDCK 0.7571, PPB 0.6306, RPTEC 0.8519
- 2026-12-16 12:24:29 [LGBM r5] MoLFormer+2D, leaves=27, min_child=58, lr=0.069, col=0.16, sub=0.81 → OOF MA-RAE 0.7856 (+0.0114) | HLM 0.8874, MDCK 0.7656, PPB 0.6337, RPTEC 0.8558
- 2026-12-16 12:25:05 [LGBM r6] Both+2D, leaves=44, min_child=75, lr=0.067, col=0.10, sub=0.71 → OOF MA-RAE 0.7820 (+0.0077) | HLM 0.8866, MDCK 0.7581, PPB 0.6340, RPTEC 0.8492
- 2026-12-16 12:25:55 [LGBM r7] ChemBERTa+2D, leaves=28, min_child=50, lr=0.027, col=0.12, sub=0.89 → OOF MA-RAE 0.7784 (+0.0042) | HLM 0.8794, MDCK 0.7598, PPB 0.6294, RPTEC 0.8450
- 2026-12-16 12:27:01 [LGBM r8] Both+2D, leaves=49, min_child=63, lr=0.059, col=0.29, sub=0.67 → OOF MA-RAE 0.7775 (+0.0032) | HLM 0.8852, MDCK 0.7636, PPB 0.6170, RPTEC 0.8442
- 2026-12-16 12:28:11 [LGBM r9] Both+2D, leaves=30, min_child=36, lr=0.017, col=0.28, sub=0.84 → OOF MA-RAE 0.7751 (+0.0009) | HLM 0.8779, MDCK 0.7578, PPB 0.6210, RPTEC 0.8438
- 2026-12-16 12:28:51 [hERG-LogReg r0] Both+2D, C=0.050, cw=balanced → OOF MCC 0.4050 (baseline)
- 2026-12-16 12:28:53 [hERG-LogReg r1] Both+2D, C=0.050, cw=none → OOF MCC 0.4345 (+0.0295, new best)
- 2026-12-16 12:28:53 [hERG-LogReg r2] MoLFormer, C=4.2e-3, cw=balanced → OOF MCC 0.4010 (-0.0335)
- 2026-12-16 12:28:54 [hERG-LogReg r3] MoLFormer, C=7.1e-3, cw=balanced → OOF MCC 0.3958 (-0.0386)
- 2026-12-16 12:28:54 [hERG-LogReg r4] MoLFormer+2D, C=3.6e-3, cw=balanced → OOF MCC 0.4332 (-0.0013)
- 2026-12-16 12:28:55 [hERG-LogReg r5] MoLFormer+2D, C=1.5e-3, cw=none → OOF MCC 0.4722 (+0.0377, new best)
- 2026-12-16 12:28:56 [hERG-LogReg r6] Both, C=2.5e-3, cw=none → OOF MCC 0.4577 (-0.0145)
- 2026-12-16 12:28:57 [hERG-LogReg r7] MoLFormer, C=0.45, cw=balanced → OOF MCC 0.3540 (-0.1182)
- 2026-12-16 12:29:05 [hERG-LogReg r8] Both+2D, C=3.80, cw=balanced → OOF MCC 0.3543 (-0.1179)
- 2026-12-16 12:29:06 [hERG-LogReg r9] MoLFormer+2D, C=0.012, cw=none → OOF MCC 0.4551 (-0.0171)
- 2026-12-16 12:29:14 [hERG-MLP r0] Both+2D, h=384x2, drop=0.35, lr=1.0e-3, cw=sqrt_inv → OOF MCC 0.4839 (best)
- 2026-12-16 12:29:22 [hERG-MLP r1] MoLFormer, h=512x3, drop=0.40, lr=3.1e-4, cw=none → OOF MCC 0.4491 (-0.0348)
- 2026-12-16 12:29:29 [hERG-MLP r2] Both, h=256x2, drop=0.31, lr=1.8e-3, cw=sqrt_inv → OOF MCC 0.4659 (-0.0179)
- 2026-12-16 12:29:38 [hERG-MLP r3] ChemBERTa+2D, h=256x3, drop=0.30, lr=4.0e-4, cw=sqrt_inv → OOF MCC 0.4798 (-0.0041)
- 2026-12-16 12:29:47 [hERG-MLP r4] ChemBERTa, h=256x3, drop=0.36, lr=2.5e-3, cw=balanced → OOF MCC 0.4277 (-0.0562)
- 2026-12-16 12:29:55 [hERG-MLP r5] Both, h=512x2, drop=0.50, lr=1.8e-3, cw=sqrt_inv → OOF MCC 0.4684 (-0.0155)
- 2026-12-16 12:30:03 [hERG-MLP r6] MoLFormer, h=256x2, drop=0.26, lr=6.3e-4, cw=sqrt_inv → OOF MCC 0.4470 (-0.0368)
- 2026-12-16 12:30:11 [hERG-MLP r7] Both+2D, h=384x2, drop=0.19, lr=3.2e-4, cw=balanced → OOF MCC 0.4350 (-0.0488)
- 2026-12-16 12:30:19 [hERG-MLP r8] Both, h=512x3, drop=0.37, lr=2.2e-3, cw=sqrt_inv → OOF MCC 0.4636 (-0.0202)
- 2026-12-16 12:30:26 [hERG-MLP r9] MoLFormer+2D, h=512x2, drop=0.33, lr=7.8e-4, cw=balanced → OOF MCC 0.4469 (-0.0370)
- 2026-12-16 12:31:07 [hERG-LGBM r0] Both+2D, leaves=31, min_child=30, lr=0.030, col=0.15, cw=balanced → OOF MCC 0.4817 (baseline)
- 2026-12-16 12:31:18 [hERG-LGBM r1] MoLFormer+2D, leaves=22, min_child=25, lr=0.041, col=0.10, cw=balanced → OOF MCC 0.4726 (-0.0092)
- 2026-12-16 12:31:46 [hERG-LGBM r2] Both+2D, leaves=29, min_child=49, lr=0.020, col=0.20, cw=balanced → OOF MCC 0.4835 (+0.0018, new best)
- 2026-12-16 12:32:03 [hERG-LGBM r3] MoLFormer+2D, leaves=44, min_child=18, lr=0.035, col=0.24, cw=none → OOF MCC 0.4650 (-0.0185)
- 2026-12-16 12:32:11 [hERG-LGBM r4] ChemBERTa+2D, leaves=20, min_child=47, lr=0.031, col=0.09, cw=balanced → OOF MCC 0.4588 (-0.0247)
- 2026-12-16 12:32:19 [hERG-LGBM r5] ChemBERTa+2D, leaves=61, min_child=74, lr=0.055, col=0.24, cw=balanced → OOF MCC 0.4600 (-0.0234)
- 2026-12-16 12:32:27 [hERG-LGBM r6] ChemBERTa+2D, leaves=28, min_child=50, lr=0.027, col=0.12, cw=none → OOF MCC 0.4650 (-0.0184)
- 2026-12-16 12:32:36 [hERG-LGBM r7] MoLFormer+2D, leaves=52, min_child=19, lr=0.051, col=0.18, cw=none → OOF MCC 0.4556 (-0.0279)
- 2026-12-16 12:32:41 [hERG-LGBM r8] ChemBERTa+2D, leaves=58, min_child=46, lr=0.044, col=0.11, cw=none → OOF MCC 0.4468 (-0.0367)
- 2026-12-16 12:33:15 [hERG-LGBM r9] Both+2D, leaves=16, min_child=57, lr=0.018, col=0.16, cw=balanced → OOF MCC 0.4683 (-0.0152)
- 2026-12-16 12:33:42 [Track 1 Blend] Nested-CV simplex blend (`MLP + LGBM + Linear`) → OOF MA-RAE **0.7458** (-0.0110 vs best single head MLP 0.7568) | HLM 0.8567, MDCK 0.7184, PPB 0.5839, RPTEC 0.8243
- 2026-12-16 12:35:55 [Track 2 Select] Multitask MLP regressed `hERG_Inhibition` + nested-CV thresholds (`t1=33.65, t2=53.36`) → OOF MCC **0.5224** (+0.0323 vs default 30/70, +0.0300 vs best direct multiclass `herg_lgbm_nested_mult` 0.4924)
- 2026-12-16 12:36:10 [Submit] Ran `predict.py`; strictly verified & exported `submission/adme_rptec.csv` (2,789 rows, linear units, all strictly positive for log10 targets) and `submission/herg.csv` (2,789 rows, tier counts `{0: 1987, 1: 426, 2: 376}`).

# Metrics

## 1. Embedding Source Ablation (Fixed Ridge, `α=100`)

| Embedding Source | RDKit 2D | Dim | OOF MA-RAE | HLM_CLint RAE | MDCK-MDR1_Papp RAE | PPB_fu RAE | RPTEC RAE | hERG MCC (30/70) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ChemBERTa-77M-MTR | No | 384 | 0.8572 | 0.9161 | 0.8538 | 0.7455 | 0.9135 | 0.3967 |
| ChemBERTa-77M-MTR | Yes | 595 | **0.8367** | **0.8991** | **0.8348** | **0.7055** | **0.9075** | **0.4092** |
| MoLFormer-XL | No | 768 | 0.8787 | 0.9233 | 0.9036 | 0.7632 | 0.9246 | 0.3632 |
| MoLFormer-XL | Yes | 979 | 0.8626 | 0.9141 | 0.8888 | 0.7239 | 0.9237 | 0.3907 |
| Both (CB + MF) | No | 1152 | 0.8780 | 0.9247 | 0.9187 | 0.7386 | 0.9299 | 0.3935 |
| Both (CB + MF) | Yes | 1363 | 0.8719 | 0.9223 | 0.9124 | 0.7197 | 0.9330 | 0.4006 |

*(Note: At higher regularization `α=300` in HPO, `Both+2D` Ridge improved to `0.8388`, and both nonlinear heads—MLP and LightGBM—selected `Both+2D` as optimal.)*

## 2. Track 1 Head & Blend Comparison (5-Fold Scaffold OOF)

| Method | Features (Best HPO) | OOF MA-RAE | HLM_CLint | MDCK-MDR1_Papp | PPB_fu | RPTEC_Cytotoxicity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Linear (Best Ridge, α=300) | Both + 2D | 0.8388 | 0.8981 | 0.8502 | 0.7005 | 0.9064 |
| LightGBM L1 (Best r3) | Both + 2D | 0.7743 | 0.8810 | 0.7510 | 0.6220 | 0.8429 |
| Multitask GPU MLP L1 (3-seed bag, r7) | Both + 2D | 0.7568 | 0.8665 | 0.7334 | 0.5941 | 0.8334 |
| Equal Blend (Linear + MLP + LGBM) | Both + 2D | 0.7596 | 0.8581 | 0.7399 | 0.6042 | 0.8364 |
| **Nested-CV Simplex Blend (Selected)** | **Both + 2D** | **0.7458** | **0.8567** | **0.7184** | **0.5839** | **0.8243** |

Nested-CV mean deployment weights (`linear / mlp / lgbm`):
- `HLM_CLint`: `0.084 / 0.553 / 0.363`
- `MDCK-MDR1_Papp`: `0.000 / 0.604 / 0.396`
- `PPB_fu`: `0.000 / 0.690 / 0.310`
- `RPTEC_Cytotoxicity`: `0.000 / 0.590 / 0.410`
- `hERG_Inhibition`: `0.000 / 0.808 / 0.192`

## 3. Track 2 (`hERG_Tier`) Method Comparison (5-Fold Scaffold OOF)

| Method | Paradigm | OOF MCC | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| `reg_linear_default30_70` | Regression (30/70) | 0.4095 | 0.6663 | 0.5803 |
| `reg_linear_nested_thresh` | Regression + Nested Thresh | 0.4733 | 0.7558 | 0.5637 |
| `reg_lgbm_default30_70` | Regression (30/70) | 0.4326 | 0.7260 | 0.5835 |
| `reg_lgbm_nested_thresh` | Regression + Nested Thresh | 0.4800 | 0.7597 | 0.5311 |
| `reg_mlp_default30_70` | Regression (30/70) | 0.4901 | 0.7493 | 0.6347 |
| **`reg_mlp_nested_thresh` (Selected)** | **Regression + Nested Thresh (`33.65 / 53.36`)** | **0.5224** | **0.7748** | **0.6415** |
| `reg_blend_default30_70` | Regression Blend (30/70) | 0.4887 | 0.7492 | 0.6311 |
| `reg_blend_nested_thresh` | Regression Blend + Nested Thresh | 0.5088 | 0.7705 | 0.6226 |
| `herg_logreg_argmax` | Direct 3-Class (argmax) | 0.4722 | 0.7628 | 0.5669 |
| `herg_logreg_nested_mult` | Direct 3-Class + Nested Mult | 0.4858 | 0.7591 | 0.5460 |
| `herg_mlp_argmax` | Direct 3-Class (argmax) | 0.4814 | 0.7492 | 0.6161 |
| `herg_mlp_nested_mult` | Direct 3-Class + Nested Mult | 0.4897 | 0.7614 | 0.5464 |
| `herg_lgbm_argmax` | Direct 3-Class (argmax) | 0.4835 | 0.7571 | 0.6090 |
| `herg_lgbm_nested_mult` | Direct 3-Class + Nested Mult | 0.4924 | 0.7629 | 0.5690 |
| `mc_blend_argmax` | Direct 3-Class Prob Blend | 0.4916 | 0.7649 | 0.6007 |
| `mc_blend_nested_mult` | Direct 3-Class Blend + Nested Mult | 0.4823 | 0.7622 | 0.5446 |
| `hybrid_reg_plus_mc_nested` | Hybrid (Reg + MC ExpTier) + Nested Thresh | 0.5015 | 0.7676 | 0.6139 |

## 4. Full OOF Validation Summary (Selected Model)

| Target | Scale | N | RAE | MAE | RMSE | R² | Spearman | MCC | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HLM_CLint` | log10 | 3,629 | 0.8567 | 0.2995 | 0.3754 | 0.2042 | 0.4641 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 1,961 | 0.7184 | 0.3989 | 0.6034 | 0.2870 | 0.6136 | — | — | — |
| `PPB_fu` | log10 | 4,226 | 0.5839 | 0.2978 | 0.4577 | 0.5020 | 0.7756 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.8243 | 15.0329 | 21.2346 | 0.2047 | 0.4321 | — | — | — |
| `hERG_Inhibition` | linear | 6,479 | 0.5397 | 13.3964 | 20.6604 | 0.5612 | 0.6650 | — | — | — |
| `hERG_Tier` | 3-class | 6,479 | — | — | — | — | — | **0.5224** | **0.7748** | **0.6415** |

- **Track 1 (ADME & RPTEC) Full OOF `MA-RAE`:** **`0.7458`** (`fold mean 0.7471 ± 0.0090`)
- **Track 2 (`hERG_Tier`) Full OOF `MCC`:** **`0.5224`** (`fold mean 0.5230 ± 0.0247`)

# Conclusions and conjectures

1. **Deterministic MoLFormer-XL extraction was critical:** Default `ibm/MoLFormer-XL-both-10pct` ships with `deterministic_eval=False`, regenerating random orthogonal linear-attention weights on every batch (`2.303` batch-padding drift). Forcing `deterministic_eval=True` with a fixed seed restored exact padding invariance (`4.77e-7`) and made `ChemBERTa-77M-MTR + MoLFormer-XL + RDKit 2D` the top feature set across every nonlinear head (`MLP`, `LightGBM`, `hERG-MLP`, `hERG-LGBM`).
2. **Pretrained embeddings + RDKit 2D + Multitask L1 MLP is a powerhouse:** Combining ChemBERTa-77M-MTR (MTR physicochemical pretraining), MoLFormer-XL (1.1B SMILES rotary transformer), and signed-log1p RDKit 2D descriptors in a 4-layer residual LayerNorm-SiLU MLP trained with RAE-aligned masked MAD-normalized L1 loss reached `0.7568` OOF `MA-RAE` (after 3-seed bagging, `-0.0182` over single seed), dramatically outperforming linear heads (`0.8388`) and standalone LightGBM (`0.7743`).
3. **Cross-family blending helps every Track 1 endpoint:** Nested-CV simplex blending of the Multitask MLP (~60%) and L1 LightGBM (~38%) dropped Track 1 OOF `MA-RAE` to **`0.7458`** (`-0.0110` vs MLP, `-0.0285` vs LightGBM), improving every single endpoint (`HLM` `0.8567`, `MDCK` `0.7184`, `PPB` `0.5839`, `RPTEC` `0.8243`).
4. **Continuous regression + nested-CV thresholds decisively beat direct 3-class classification for `hERG_Tier`:** Multitask MLP `hERG_Inhibition` regression + nested-CV thresholds (`t1=33.65, t2=53.36`) achieved **`0.5224` MCC** (`+0.0323` over fixed `30/70` cutoffs and `+0.0300` over the best direct multiclass head `0.4924`). Lowering `t2` from `70` to `~53.4` directly compensates for regression-to-the-mean shrinkage on high-inhibition compounds, while continuous + multitask supervision preserves ordinal structure lost in 3-class cross-entropy.
5. **Next steps / ensembling conjectures:** Because these predictions derive from frozen SMILES transformer embeddings (no 2D graph message passing or Morgan fingerprints), `oof_predictions.csv` should be highly complementary to GNN (`Chemprop`) and fingerprint-GBDT pipelines in a cross-experiment meta-ensemble. Fine-tuning the top 2 layers of `ChemBERTa-77M-MTR` / `MoLFormer-XL` with LoRA or adding 3D conformer embeddings (Uni-Mol) is a strong candidate follow-up.
