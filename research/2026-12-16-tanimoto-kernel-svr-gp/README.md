# 2026-12-16-tanimoto-kernel-svr-gp

## Hypothesis

Kernel methods combining an exact Tanimoto similarity kernel on molecular fingerprints with an RBF kernel on fold-standardized RDKit 2D descriptors (`SVR` with L1-like epsilon-insensitive loss and `KernelRidge` as an exact Gaussian Process posterior mean) plus L2-normalized regularized linear baselines (`Ridge` / `Huber` / `LogisticRegression`) will resist overfitting on smaller or noisier endpoints (`HLM_CLint`, `MDCK-MDR1_Papp`, `RPTEC_Cytotoxicity`) and provide strong, low-correlation structural diversity for downstream ensembling.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold scaffold CV (`data/processed/scaffold_5fold_splits.json`). All HPO trials fit scalers and models strictly on each fold's `train` split and evaluate on the scaffold-disjoint `val` split (`test` folds are never touched during HPO). Final fold models refit scalers and estimators strictly on `train + val` and predict on non-overlapping `test` folds for zero-leakage OOF evaluation.
- **Features & Kernels (`kernels.py`):**
  - Precomputed exact PSD Tanimoto kernels in float32 across 4 fingerprint views: binary Morgan 2048 (`morgan_bin`), concatenated binary Morgan + MACCS (`morgan_bin_maccs`), continuous Tanimoto on count Morgan (`morgan_cnt`), and their 50/50 PSD average (`fp_combo`).
  - Fold-local `StandardScaler` on the 211 RDKit 2D descriptors (clipped to `[-10, 10]` to control extreme descriptor outliers like `Ipc`), converted into an RBF kernel `exp(-(gamma_scale / 211) * D_sq)`.
  - Combined PSD kernel `K = w * K_tanimoto + (1 - w) * K_rbf_2d`.
  - Linear baselines (`Ridge`, `HuberRegressor`, `LogisticRegression`): L2-normalized fingerprint block (`morgan_bin+maccs` or `log1p(morgan_cnt)+maccs`) concatenated with L2-normalized clipped fold-standardized RDKit 2D descriptors weighted by `sqrt(w_fp)` and `sqrt(1 - w_fp)`.
  - Regression targets standardized per fold (`y_mean`, `y_std`) so `C`, `epsilon`, and `alpha` operate on a consistent scale and `KernelRidge` reverts to the training mean on distant scaffolds. `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu` are modeled in `log10` space and inverted via `10 ** pred` at submission time.
- **HPO & Post-processing (`train.py`, `predict.py`):**
  - 10 Optuna TPE rounds per model family & target (220 total trials logged in `hpo_results.csv`) across `SVR`, `KernelRidge` (GP-equivalent), `Ridge`, `Huber`, `SVC` (precomputed Tanimoto+RBF kernel, calibrated via `CalibratedClassifierCV(cv=3, ensemble=False)` for probabilities), and `LogisticRegression`.
  - Strictly nested-CV (4-fold-in / 1-fold-out) comparison of non-negative MAE-minimizing convex blending for Track 1, and nested-CV `(t1, t2)` threshold tuning on regressed `hERG_Inhibition` vs direct `SVC`/`LogReg` probabilities with class multipliers vs hybrid ordinal fusion for Track 2.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and training.
- 2026-12-16 11:56:20 Started `train.py` (CPU-only, 6 threads; RAM 7.3%, 62.2 GB free); precomputed 6,509×6,509 Tanimoto kernels + fold 2D distance caches in 9.8s.
- 2026-12-16 11:56:32 [SVR r0] (k=fp_combo, w=0.75, C=2, eps=0.080, g=1) → val MA-RAE 0.8101 (baseline) | HLM 0.854, MDCK 0.846, PPB 0.665, RPTEC 0.877, hERG_Inh 0.531
- 2026-12-16 11:56:33 [SVR r1] (k=morgan_bin_maccs, w=0.37, C=0.24, eps=0.012, g=1.9) → val MA-RAE 0.7940 (-0.0183, new best 0.7918) | HLM 0.862, MDCK 0.784, PPB 0.662, RPTEC 0.867, hERG_Inh 0.534
- 2026-12-16 11:56:35 [SVR r2] (k=fp_combo, w=0.87, C=0.34, eps=0.019, g=0.19) → val MA-RAE 0.7921 (-0.0029, new best 0.7889) | HLM 0.866, MDCK 0.784, PPB 0.657, RPTEC 0.861, hERG_Inh 0.555
- 2026-12-16 11:56:37 [SVR r3] (k=morgan_bin_maccs, w=0.71, C=0.22, eps=0.028, g=0.35) → val MA-RAE 0.8018 (-0.0011, new best 0.7878) | HLM 0.869, MDCK 0.779, PPB 0.695, RPTEC 0.864, hERG_Inh 0.560
- 2026-12-16 11:56:40 [SVR r4] (k=fp_combo, w=0.46, C=19, eps=0.128, g=0.11) → val MA-RAE 0.9009 (best 0.7878) | HLM 0.881, MDCK 0.977, PPB 0.796, RPTEC 0.949, hERG_Inh 0.597
- 2026-12-16 11:56:43 [SVR r5] (k=morgan_cnt, w=0.85, C=15, eps=0.014, g=0.43) → val MA-RAE 0.8989 (best 0.7878) | HLM 0.875, MDCK 0.937, PPB 0.809, RPTEC 0.975, hERG_Inh 0.571
- 2026-12-16 11:56:45 [SVR r6] (k=fp_combo, w=0.53, C=1.1, eps=0.043, g=0.23) → val MA-RAE 0.7866 (-0.0080, new best 0.7799) | HLM 0.860, MDCK 0.799, PPB 0.626, RPTEC 0.862, hERG_Inh 0.528
- 2026-12-16 11:56:47 [SVR r7] (k=fp_combo, w=0.26, C=2.8, eps=0.011, g=0.15) → val MA-RAE 0.8070 (-0.0020, new best 0.7778) | HLM 0.850, MDCK 0.892, PPB 0.620, RPTEC 0.865, hERG_Inh 0.539
- 2026-12-16 11:56:50 [SVR r8] (k=fp_combo, w=0.41, C=2.4, eps=0.030, g=2.2) → val MA-RAE 0.8586 (best 0.7778) | HLM 0.887, MDCK 1.018, PPB 0.664, RPTEC 0.866, hERG_Inh 0.523
- 2026-12-16 11:56:51 [SVR r9] (k=fp_combo, w=0.40, C=0.74, eps=0.264, g=0.47) → val MA-RAE 0.7896 (best 0.7778) | HLM 0.859, MDCK 0.788, PPB 0.649, RPTEC 0.863, hERG_Inh 0.547
- 2026-12-16 11:57:00 [KRR r0] (k=fp_combo, w=0.75, a=0.25, g=1) → val MA-RAE 0.8451 (baseline) | HLM 0.856, MDCK 0.912, PPB 0.724, RPTEC 0.889, hERG_Inh 0.554
- 2026-12-16 11:57:09 [KRR r1] (k=morgan_bin_maccs, w=0.37, a=0.0264, g=0.12) → val MA-RAE 0.8872 (best 0.8451) | HLM 0.862, MDCK 0.958, PPB 0.786, RPTEC 0.943, hERG_Inh 0.605
- 2026-12-16 11:57:18 [KRR r2] (k=morgan_bin, w=0.98, a=1.76, g=0.21) → val MA-RAE 0.9660 (best 0.8451) | HLM 0.913, MDCK 1.004, PPB 1.018, RPTEC 0.929, hERG_Inh 0.677
- 2026-12-16 11:57:26 [KRR r3] (k=fp_combo, w=0.57, a=0.0611, g=0.8) → val MA-RAE 0.8578 (best 0.8451) | HLM 0.859, MDCK 0.913, PPB 0.738, RPTEC 0.921, hERG_Inh 0.568
- 2026-12-16 11:57:35 [KRR r4] (k=morgan_cnt, w=0.34, a=1.18, g=1.2) → val MA-RAE 0.8217 (-0.0239, new best 0.8212) | HLM 0.858, MDCK 0.854, PPB 0.695, RPTEC 0.880, hERG_Inh 0.543
- 2026-12-16 11:57:43 [KRR r5] (k=morgan_cnt, w=0.38, a=1.79, g=0.75) → val MA-RAE 0.8261 (best 0.8212) | HLM 0.858, MDCK 0.858, PPB 0.708, RPTEC 0.880, hERG_Inh 0.557
- 2026-12-16 11:57:52 [KRR r6] (k=morgan_cnt, w=0.68, a=0.0168, g=0.12) → val MA-RAE 0.9118 (best 0.8212) | HLM 0.877, MDCK 0.997, PPB 0.801, RPTEC 0.972, hERG_Inh 0.631
- 2026-12-16 11:58:01 [KRR r7] (k=morgan_cnt, w=0.26, a=0.0215, g=2.9) → val MA-RAE 0.8505 (-0.0012, new best 0.8200) | HLM 0.886, MDCK 0.849, PPB 0.714, RPTEC 0.953, hERG_Inh 0.569
- 2026-12-16 11:58:09 [KRR r8] (k=morgan_cnt, w=0.48, a=0.133, g=0.39) → val MA-RAE 0.8583 (best 0.8200) | HLM 0.868, MDCK 0.965, PPB 0.708, RPTEC 0.892, hERG_Inh 0.565
- 2026-12-16 11:58:18 [KRR r9] (k=morgan_cnt, w=0.57, a=0.379, g=2.8) → val MA-RAE 0.8396 (best 0.8200) | HLM 0.861, MDCK 0.897, PPB 0.711, RPTEC 0.890, hERG_Inh 0.545
- 2026-12-16 11:58:21 [Ridge r0] (fp=cnt+maccs, w_fp=0.65, a=10) → val MA-RAE 0.8871 (baseline) | HLM 0.882, MDCK 0.924, PPB 0.826, RPTEC 0.916, hERG_Inh 0.631
- 2026-12-16 11:58:24 [Ridge r1] (fp=cnt+maccs, w_fp=0.71, a=18) → val MA-RAE 0.9213 (best 0.8871) | HLM 0.901, MDCK 0.962, PPB 0.896, RPTEC 0.926, hERG_Inh 0.651
- 2026-12-16 11:58:28 [Ridge r2] (fp=bin+maccs, w_fp=0.24, a=90) → val MA-RAE 0.9565 (best 0.8871) | HLM 0.940, MDCK 0.968, PPB 0.977, RPTEC 0.941, hERG_Inh 0.682
- 2026-12-16 11:58:31 [Ridge r3] (fp=cnt+maccs, w_fp=0.21, a=170) → val MA-RAE 0.9907 (best 0.8871) | HLM 0.958, MDCK 0.998, PPB 1.047, RPTEC 0.960, hERG_Inh 0.728
- 2026-12-16 11:58:35 [Ridge r4] (fp=cnt+maccs, w_fp=0.47, a=0.72) → val MA-RAE 0.8733 (-0.0142, new best 0.8728) | HLM 0.860, MDCK 0.920, PPB 0.795, RPTEC 0.918, hERG_Inh 0.604
- 2026-12-16 11:58:38 [Ridge r5] (fp=cnt+maccs, w_fp=0.58, a=0.61) → val MA-RAE 0.8771 (-0.0018, new best 0.8710) | HLM 0.860, MDCK 0.936, PPB 0.803, RPTEC 0.909, hERG_Inh 0.607
- 2026-12-16 11:58:41 [Ridge r6] (fp=cnt+maccs, w_fp=0.27, a=0.93) → val MA-RAE 0.8806 (-0.0072, new best 0.8638) | HLM 0.861, MDCK 0.899, PPB 0.787, RPTEC 0.975, hERG_Inh 0.603
- 2026-12-16 11:58:44 [Ridge r7] (fp=bin+maccs, w_fp=0.86, a=1.2) → val MA-RAE 0.8847 (best 0.8638) | HLM 0.892, MDCK 0.932, PPB 0.803, RPTEC 0.912, hERG_Inh 0.618
- 2026-12-16 11:58:47 [Ridge r8] (fp=cnt+maccs, w_fp=0.25, a=4.7) → val MA-RAE 0.8867 (-0.0044, new best 0.8594) | HLM 0.967, MDCK 0.887, PPB 0.782, RPTEC 0.911, hERG_Inh 0.610
- 2026-12-16 11:58:50 [Ridge r9] (fp=cnt+maccs, w_fp=0.22, a=14) → val MA-RAE 0.8922 (best 0.8594) | HLM 0.896, MDCK 0.902, PPB 0.807, RPTEC 0.965, hERG_Inh 0.773
- 2026-12-16 11:59:07 [Huber r0] (fp=cnt+maccs, w_fp=0.65, a=10, eps=1.20) → val MA-RAE 0.8065 (baseline) | HLM 0.862, MDCK 0.784, PPB 0.701, RPTEC 0.879, hERG_Inh 0.594
- 2026-12-16 11:59:20 [Huber r1] (fp=cnt+maccs, w_fp=0.71, a=18, eps=1.17) → val MA-RAE 0.8225 (best 0.8065) | HLM 0.881, MDCK 0.801, PPB 0.726, RPTEC 0.881, hERG_Inh 0.619
- 2026-12-16 11:59:33 [Huber r2] (fp=bin+maccs, w_fp=0.81, a=18, eps=1.58) → val MA-RAE 0.8611 (best 0.8065) | HLM 0.897, MDCK 0.872, PPB 0.785, RPTEC 0.890, hERG_Inh 0.627
- 2026-12-16 12:00:14 [Huber r3] (fp=cnt+maccs, w_fp=0.78, a=1.8, eps=1.19) → val MA-RAE 0.8101 (-0.0035, new best 0.8030) | HLM 0.848, MDCK 0.807, PPB 0.704, RPTEC 0.883, hERG_Inh 0.576
- 2026-12-16 12:00:56 [Huber r4] (fp=cnt+maccs, w_fp=0.34, a=4.8, eps=1.48) → val MA-RAE 0.8106 (best 0.8030) | HLM 0.854, MDCK 0.795, PPB 0.707, RPTEC 0.886, hERG_Inh 0.579
- 2026-12-16 12:01:18 [Huber r5] (fp=cnt+maccs, w_fp=0.58, a=81, eps=1.50) → val MA-RAE 0.8804 (best 0.8030) | HLM 0.848, MDCK 0.895, PPB 0.877, RPTEC 0.902, hERG_Inh 0.572
- 2026-12-16 12:01:26 [Huber r6] (fp=cnt+maccs, w_fp=0.22, a=56, eps=1.06) → val MA-RAE 0.8391 (best 0.8030) | HLM 0.912, MDCK 0.814, PPB 0.746, RPTEC 0.885, hERG_Inh 0.645
- 2026-12-16 12:02:09 [Huber r7] (fp=bin+maccs, w_fp=0.23, a=0.72, eps=1.34) → val MA-RAE 0.8216 (best 0.8030) | HLM 0.855, MDCK 0.829, PPB 0.714, RPTEC 0.888, hERG_Inh 0.653
- 2026-12-16 12:02:25 [Huber r8] (fp=bin+maccs, w_fp=0.23, a=79, eps=1.76) → val MA-RAE 0.8776 (best 0.8030) | HLM 0.854, MDCK 0.894, PPB 0.857, RPTEC 0.905, hERG_Inh 0.594
- 2026-12-16 12:02:39 [Huber r9] (fp=cnt+maccs, w_fp=0.56, a=12, eps=1.78) → val MA-RAE 0.8368 (best 0.8030) | HLM 0.859, MDCK 0.849, PPB 0.744, RPTEC 0.895, hERG_Inh 0.680
- 2026-12-16 12:02:39 [SVC r0] k=fp_combo, w=0.75, C=2, g=1, cw=balanced → hERG val MCC 0.5502 (baseline)
- 2026-12-16 12:02:40 [SVC r1] k=morgan_bin_maccs, w=0.37, C=0.24, g=0.12, cw=balanced → hERG val MCC 0.5303 (-0.0198)
- 2026-12-16 12:02:40 [SVC r2] k=morgan_cnt, w=0.41, C=0.28, g=0.19, cw=None → hERG val MCC 0.5306 (-0.0195)
- 2026-12-16 12:02:41 [SVC r3] k=morgan_cnt, w=0.47, C=0.81, g=0.47, cw=balanced → hERG val MCC 0.5261 (-0.0241)
- 2026-12-16 12:02:42 [SVC r4] k=fp_combo, w=0.96, C=5.8, g=0.32, cw=balanced → hERG val MCC 0.5414 (-0.0088)
- 2026-12-16 12:02:42 [SVC r5] k=fp_combo, w=0.86, C=0.94, g=2.7, cw=balanced → hERG val MCC 0.5499 (-0.0003)
- 2026-12-16 12:02:43 [SVC r6] k=morgan_bin_maccs, w=0.59, C=17, g=0.41, cw=balanced → hERG val MCC 0.5454 (-0.0048)
- 2026-12-16 12:02:44 [SVC r7] k=fp_combo, w=0.38, C=21, g=3, cw=balanced → hERG val MCC 0.5519 (+0.0017, new best)
- 2026-12-16 12:02:44 [SVC r8] k=fp_combo, w=0.34, C=0.26, g=2, cw=balanced → hERG val MCC 0.5285 (-0.0233)
- 2026-12-16 12:02:45 [SVC r9] k=fp_combo, w=0.29, C=3.6, g=0.4, cw=balanced → hERG val MCC 0.5420 (-0.0099)
- 2026-12-16 12:02:46 [LogReg r0] fp=cnt+maccs, w_fp=0.65, C=1, cw=balanced → hERG val MCC 0.5410 (baseline)
- 2026-12-16 12:02:48 [LogReg r1] fp=cnt+maccs, w_fp=0.71, C=3.1, cw=balanced → hERG val MCC 0.5497 (+0.0087, new best)
- 2026-12-16 12:02:50 [LogReg r2] fp=cnt+maccs, w_fp=0.62, C=6.7, cw=None → hERG val MCC 0.5565 (+0.0068, new best)
- 2026-12-16 12:02:50 [LogReg r3] fp=bin+maccs, w_fp=0.33, C=0.18, cw=None → hERG val MCC 0.5268 (-0.0296)
- 2026-12-16 12:02:52 [LogReg r4] fp=cnt+maccs, w_fp=0.23, C=12, cw=None → hERG val MCC 0.5658 (+0.0093, new best)
- 2026-12-16 12:02:53 [LogReg r5] fp=cnt+maccs, w_fp=0.87, C=0.21, cw=None → hERG val MCC 0.5316 (-0.0343)
- 2026-12-16 12:02:53 [LogReg r6] fp=cnt+maccs, w_fp=0.22, C=0.056, cw=None → hERG val MCC 0.4960 (-0.0698)
- 2026-12-16 12:02:57 [LogReg r7] fp=cnt+maccs, w_fp=0.43, C=46, cw=None → hERG val MCC 0.5332 (-0.0327)
- 2026-12-16 12:03:01 [LogReg r8] fp=cnt+maccs, w_fp=0.23, C=34, cw=balanced → hERG val MCC 0.5299 (-0.0359)
- 2026-12-16 12:03:01 [LogReg r9] fp=cnt+maccs, w_fp=0.40, C=0.23, cw=balanced → hERG val MCC 0.5518 (-0.0140)
- 2026-12-16 12:04:57 [Final 5-fold OOF refit on train+val] SVR OOF MA-RAE 0.7607 | KRR 0.7839 | Huber 0.7958 | Ridge 0.8147 | nested-CV SVR+KRR/all-4 blend → OOF MA-RAE 0.7541 (-0.0066 vs SVR; HLM 0.8502, MDCK 0.7419, PPB 0.5910, RPTEC 0.8333).
- 2026-12-16 12:08:16 [Track 2 nested-CV evaluation] SVR regressed hERG_Inhibition + nested-CV thresholds (t1=48.85, t2=53.55) → OOF MCC 0.5121 (+0.0487 vs fixed 30/70 0.4634; +0.0220 vs calibrated SVC nested mult 0.4901; +0.0201 vs LogReg nested mult 0.4920).
- 2026-12-16 12:11:30 Stripped unused `X_fit_` from precomputed `KernelRidge` models (compacting `models/tanimoto_kernel_svr_gp/artifacts.joblib` from 2.65 GB → 4.16 MB), re-ran `predict.py`, and verified `submission/adme_rptec.csv` and `submission/herg.csv` (2,789 rows each, zero NaN/inf, strictly >0 log10 targets).

# Metrics

## Track 1: Zero-Leakage 5-Fold Scaffold OOF Comparison Across Families

| Model Family | OOF MA-RAE | `HLM_CLint` RAE | `MDCK-MDR1_Papp` RAE | `PPB_fu` RAE | `RPTEC_Cytotoxicity` RAE | `hERG_Inhibition` RAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tanimoto+RBF SVR** | `0.7607` | `0.8598` | `0.7543` | **`0.5908`** | `0.8380` | `0.5753` |
| **Tanimoto+RBF KernelRidge (GP)** | `0.7839` | `0.8525` | `0.7921` | `0.6388` | `0.8524` | `0.5915` |
| **Huber (L2-norm FP + 2D)** | `0.7958` | `0.8793` | `0.7702` | `0.6778` | `0.8560` | `0.6306` |
| **Ridge (L2-norm FP + 2D)** | `0.8147` | `0.8786` | `0.8122` | `0.6964` | `0.8717` | `0.6482` |
| **Nested-CV Kernel Blend (`SVR + KRR`)** | `0.7541` | `0.8502` | `0.7419` | `0.5910` | `0.8333` | `0.5723` |
| **Nested-CV All-4 Blend (selected)** | **`0.7541`** | **`0.8502`** | **`0.7419`** | `0.5910` | **`0.8333`** | **`0.5716`** |

### Selected Model Full OOF Metrics (`metrics.csv`)

| Target | Scale | N | RAE | MAE | RMSE | R² | Spearman | MCC | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HLM_CLint` | log10 | 3,629 | 0.8502 | 0.2972 | 0.3712 | 0.2219 | 0.4755 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 1,961 | 0.7419 | 0.4119 | 0.6140 | 0.2619 | 0.6203 | — | — | — |
| `PPB_fu` | log10 | 4,226 | 0.5910 | 0.3014 | 0.4446 | 0.5301 | 0.7865 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.8333 | 15.1977 | 21.2117 | 0.2064 | 0.4403 | — | — | — |
| `hERG_Inhibition` | linear | 6,479 | 0.5716 | 14.1864 | 20.5808 | 0.5646 | 0.6688 | — | — | — |
| `hERG_Tier` | 3-class | 6,479 | — | — | — | — | — | **0.5121** | 0.7785 | 0.5712 |

- **Track 1 OOF MA-RAE:** **`0.7541`** (5-fold mean `0.7557 ± 0.0071`)
- **Track 2 OOF MCC:** **`0.5121`** (5-fold mean `0.5129 ± 0.0291`)
- Nested-CV Track 1 blend weights (`SVR / KRR / Ridge / Huber`): `HLM_CLint` `0.373 / 0.627 / 0 / 0`, `MDCK-MDR1_Papp` `0.644 / 0.356 / 0 / 0`, `PPB_fu` `0.926 / 0.074 / 0 / 0`, `RPTEC_Cytotoxicity` `0.679 / 0.321 / 0 / 0`, `hERG_Inhibition` `0.718 / 0.149 / 0 / 0.133`.

## Track 2: `hERG_Tier` Zero-Leakage Nested-CV Strategy Comparison

| Strategy | OOF MCC | Accuracy | Macro-F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`svr_nested_thresh` (selected)** | **`0.5121`** | `0.7785` | `0.5712` | SVR regressed `hERG_Inhibition`, nested-CV `(t1=48.85, t2=53.55)` |
| `blend_svr_krr_nested_thresh` | `0.5109` | `0.7781` | `0.5743` | SVR+KRR blend, nested-CV `(t1=47.85, t2=52.95)` |
| `blend_all_4_nested_thresh` | `0.5028` | `0.7740` | `0.5820` | All-4 blend, nested-CV `(t1=45.50, t2=52.25)` |
| `logreg_nested_mult` | `0.4920` | `0.7693` | `0.5464` | L2 LogReg proba + nested-CV multipliers `(1.0, 0.57, 0.98)` |
| `krr_nested_thresh` | `0.4903` | `0.7614` | `0.5563` | KRR regressed `hERG_Inhibition`, nested-CV `(t1=41.40, t2=46.05)` |
| `svc_cal_nested_mult` | `0.4901` | `0.7685` | `0.5433` | Calibrated Tanimoto+RBF SVC + nested-CV multipliers `(1.0, 1.14, 1.61)` |
| `svc_cal_argmax` | `0.4835` | `0.7683` | `0.5529` | Calibrated Tanimoto+RBF SVC argmax |
| `logreg_raw` | `0.4784` | `0.7620` | `0.5834` | L2 LogReg direct `predict` |
| `ridge_nested_thresh` | `0.4655` | `0.7549` | `0.5532` | Ridge regressed `hERG_Inhibition`, nested-CV thresholds |
| `svr_fixed_30_70` | `0.4634` | `0.7163` | `0.6198` | SVR regressed `hERG_Inhibition`, fixed `(30, 70)` |
| `svc_raw` | `0.4627` | `0.7527` | `0.5993` | Uncalibrated Tanimoto+RBF SVC direct `predict` |
| `krr_fixed_30_70` | `0.4585` | `0.7047` | `0.6079` | KRR regressed `hERG_Inhibition`, fixed `(30, 70)` |
| `huber_nested_thresh` | `0.4540` | `0.7461` | `0.5562` | Huber regressed `hERG_Inhibition`, nested-CV thresholds |

## Best HPO Hyperparameters Summary (`models/tanimoto_kernel_svr_gp/best_params.json`)

- **SVR:** `fp_combo` won 4/5 targets (`morgan_bin_maccs` on `MDCK-MDR1_Papp`); `w` cleanly separated physicochemical vs structural endpoints (`PPB_fu` `w=0.26`, `hERG_Inhibition` `w=0.42`, `MDCK-MDR1_Papp` `w=0.71`, `HLM_CLint` `w=0.74`, `RPTEC_Cytotoxicity` `w=0.87`).
- **KRR (GP):** `morgan_cnt` won 4/5 targets (`fp_combo` on `HLM_CLint`), with `alpha` in `[0.02, 1.18]` and `w` in `[0.26, 0.75]`.
- **Ridge / Huber:** `morgan_cnt_log1p_maccs` won 9/10 linear targets; L2-normalizing FP and standardized 2D blocks prevented rare fingerprint bits from inflating regularization variance (`alpha` in `[0.72, 10.0]`, Huber `epsilon` in `[1.19, 1.20]`).
- **SVC / LogReg (`hERG_Tier`):** SVC preferred `fp_combo` (`w=0.38, C=21.0, gamma_scale=2.97, class_weight="balanced"`); LogReg preferred `morgan_cnt_log1p_maccs` (`w_fp=0.23, C=11.6, class_weight=None`).

# Conclusions and conjectures

1. **L1-like loss strongly outperforms L2 loss for RAE on antibiotic ADMET endpoints:** Tanimoto+RBF `SVR` (`0.7607` OOF MA-RAE) beat exact GP/`KernelRidge` (`0.7839`) on 4/5 targets, and linear `Huber` (`0.7958`) beat `Ridge` (`0.8147`) on 4/5 targets—directly confirming that epsilon-insensitive / Huber losses align better with MA-RAE and resist experimental assay noise and heavy tails.
2. **SVR + KRR are complementary despite sharing kernel representations:** Blending `SVR` with `KernelRidge` via nested CV improved OOF MA-RAE from `0.7607` → **`0.7541`** (-0.0066), with `KRR` actually outperforming `SVR` on `HLM_CLint` (`0.8525` vs `0.8598`) and contributing 32–63% blend weight on `HLM_CLint`, `MDCK-MDR1_Papp`, and `RPTEC_Cytotoxicity`. Linear models (`Ridge`, `Huber`) received zero Track 1 blend weight once nonlinear kernels were present, though `Huber` contributed 13.3% weight to `hERG_Inhibition`.
3. **Combined Tanimoto + RDKit 2D RBF kernels capture assay biophysics:** HPO consistently allocated high RDKit 2D RBF weight (`1 - w = 0.74` on `PPB_fu`, `0.58` on `hERG_Inhibition`) to physicochemical-driven endpoints and high Tanimoto FP weight (`w = 0.71–0.87`) to structural/metabolic/toxicity endpoints (`HLM_CLint`, `MDCK-MDR1_Papp`, `RPTEC_Cytotoxicity`).
4. **Continuous `hERG_Inhibition` regression + nested-CV thresholds beats direct 3-class classification by +0.020–0.022 MCC:** `svr_nested_thresh` achieved **`0.5121` OOF MCC** vs `0.4901` (`svc_cal_nested_mult`) and `0.4920` (`logreg_nested_mult`), because continuous regression preserves ordinal margin information. Notably, maximizing 3-class MCC under 67%/16%/16% class imbalance narrows the middle Tier-1 band (`[48.85, 53.55]`), trading Macro-F1 (`0.6198` → `0.5712`) for +0.0487 MCC; downstream ensembles combining GBDT, GNN, and SVR continuous `hERG_Inhibition` predictions (saved in `oof_by_family.csv` and `models/tanimoto_kernel_svr_gp/test_predictions_by_family.csv`) should re-tune `(t1, t2)` jointly on the blended score.
5. **Artifacts & verification:** All fold models and scalers are saved compactly in `models/tanimoto_kernel_svr_gp/artifacts.joblib` (4.16 MB), full OOF and per-family OOF predictions are saved in `oof_predictions.csv` and `oof_by_family.csv`, and both `submission/adme_rptec.csv` and `submission/herg.csv` passed `save_and_verify_submissions` (2,789 rows each, zero NaN/inf, strictly positive log10 targets in linear training units, valid integer `{0, 1, 2}` `hERG_Tier` labels).
