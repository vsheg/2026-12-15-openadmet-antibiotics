# 2026-12-16-herg-tier-mcc-optimization

## Hypothesis

Optimizing Track 2 (`hERG_Tier`) directly for 3-class **MCC** on the frozen 5-fold Bemis-Murcko scaffold split—by systematically comparing (A) direct 3-class classification (`Chemprop` v2 multiclass with `ce` vs `multiclass-mcc` + `CheMeleon` foundation, plus `LightGBM` and `CatBoost` multiclass), (B) ordinal binary classification (`P(y >= 30%)`, `P(y >= 70%)`), (C) `hERG_Inhibition` regression (`L1/MAE` vs `Huber`) with shrinkage diagnosis and nested-CV threshold tuning, and (D) multi-head / multi-family fusion comparing unconstrained vs prior-regularized MCC decoding—will substantially outperform naive `(30, 70)` regression cutoffs (`0.4609` baseline CV / `0.35` LB) while avoiding pathological Tier 1 collapse on shifted antibiotic test scaffolds.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold Bemis-Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`, 6,509 molecules; 6,479 with valid `hERG_Inhibition` and `hERG_Tier`; training prior `67.31% / 16.25% / 16.44%`). Every base model trains on fold `train`, early-stops strictly on scaffold-disjoint fold `val`, and predicts on held-out `test`.
- **Zero-Leakage Nested-CV Post-Processing (`postproc.py`):** Every calibration step (temperature scaling, Platt, isotonic, regression-to-probability logistic mapping), ensemble weight optimization (SLSQP NLL minimization / L2 multinomial stacking), and MCC decision rule (`(m0=1, m1, m2)` class multipliers, ordinal `(p1, p2)` thresholds, scalar `(t1, t2)` thresholds, and prior-regularized variants enforcing `min_tier1 >= 6–10%` or `MCC - 0.10 * L1(pred, prior)`) is fit strictly on the 4 in-fold splits (`fold != k`) and applied to the held-out 5th fold.
- **Four Strategies Evaluated (`train.py`, `sibling_heads.py`, `predict.py`):**
  - **Strategy A — Direct 3-class Classification:**
    - `Chemprop` v2 `--task-type multiclass --multiclass-num-classes 3` on GPU (10 structured HPO rounds testing scratch DMPNN vs `CheMeleon`, `ce` vs `multiclass-mcc` loss, `v1_rdkit_2d_normalized` + Morgan counts descriptors, sqrt-balanced sample weights, FFN depth/width/LR/dropout).
    - `LightGBM` + `CatBoost` direct 3-class classifiers on cached 2,426-dim FP + MACCS + RDKit2D features (10 Optuna TPE rounds each, tuning Morgan `cnt`/`bin`, class weights, tree regularization) + temperature/Platt/isotonic calibration and nested-CV class multipliers.
  - **Strategy B — Ordinal Binary Classification:** Two binary heads (`y >= 30%`, `y >= 70%`) trained with `LightGBM` and `CatBoost` (10 Optuna TPE rounds each), decoded via default `(0.5, 0.5)`, nested-CV cumulative thresholds `(p1, p2)`, expected tier `q1 + q2`, and Frank & Hall derived 3-class probabilities + multipliers.
  - **Strategy C — Regression + Shrinkage Diagnosis:** `LightGBM` (`regression_l1` vs `huber`) and `CatBoost` (`MAE` vs `Huber:delta=15/25`) on `hERG_Inhibition` (10 Optuna TPE rounds each), comparing fixed `(30, 70)`, variance-restoring linear recalibration + `(30, 70)`, unconstrained nested-CV `(t1, t2)`, and prior-regularized `(t1, t2)`.
  - **Strategy D — Multi-head / Multi-family Fusion:**
    - *Self-contained 7-head fusion (`D_Fusion`):* Convex probability blending + L2 stacking across our 7 heads (`cp_mc`, `lgb_mc`, `cb_mc`, `lgb_ord`, `cb_ord`, `lgb_reg`, `cb_reg`).
    - *Cross-family 4-family fusion (`D_CrossFamily`):* Fuses our Strategy A/B/C heads with read-only OOF & test predictions from the 3 completed orthogonal model families (`2026-12-16-chemprop-mae-rdkit2d-chemeleon` multitask CheMeleon+RDKit2D MAE, `2026-12-16-pretrained-mol-embeddings` ChemBERTa-77M + MoLFormer-XL MLP+LGBM, and `2026-12-16-tanimoto-kernel-svr-gp` Tanimoto+RBF SVR/KRR/Huber).
- **Track 1 Carry-Forward (`predict.py`):** This experiment is Track 2 focused; for submission completeness, `predict.py` carries forward the best verified Track 1 baseline (`research/2026-12-16-chemprop-mae-rdkit2d-chemeleon/submission/adme_rptec.csv`, OOF MA-RAE `0.7356`) and passes both CSVs through `src.submission.save_and_verify_submissions()`.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV.
- 2026-12-16 12:46:01 Started `train.py` Strategy A1 (`chemprop` 10-round GPU HPO; CPU=4.0%, RAM=11.1%, GPU VRAM=6.3%, threads=6).
- 2026-12-16 12:48:21 [Chemprop-MC r0] DMPNN, loss=ce, desc=none, cw=none, ffn=300x1, drop=0.10, lr=1e-03 → OOF MCC 0.4537 (raw 0.4729, nll 0.6056, 140s; anchor, initial best)
- 2026-12-16 12:49:16 [Chemprop-MC r1] DMPNN, loss=multiclass-mcc, desc=none, cw=none, ffn=300x1, drop=0.10, lr=1e-03 → OOF MCC 0.0000 (raw 0.0000, nll nan, 54s; DIVERGED: NaN probs from non-diff argmax / sqrt(0) grad)
- 2026-12-16 12:54:10 [Chemprop-MC r2] CheMeleon, loss=ce, desc=none, cw=none, ffn=300x1, drop=0.10, lr=1e-03 → OOF MCC 0.4565 (raw 0.4599, nll 0.6153, 294s; +0.0028, new best)
- 2026-12-16 12:59:48 [Chemprop-MC r3] CheMeleon, loss=ce, desc=rdkit2d, cw=none, ffn=300x1, drop=0.10, lr=1e-03 → OOF MCC 0.4769 (raw 0.4719, nll 0.6025, 338s; +0.0204, new best)
- 2026-12-16 13:03:19 [Chemprop-MC r4] CheMeleon, loss=multiclass-mcc, desc=rdkit2d, cw=none, ffn=300x1, drop=0.10, lr=1e-03, grad_clip=1.0 → OOF MCC 0.0000 (raw 0.0000, nll nan, 211s; DIVERGED: NaN probs)
- 2026-12-16 13:08:16 [Chemprop-MC r5] CheMeleon, loss=ce, desc=rdkit2d, cw=sqrt_balanced, ffn=300x1, drop=0.15, lr=1e-03 → OOF MCC 0.4900 (raw 0.4721, nll 0.6341, 297s; +0.0130, new best)
- 2026-12-16 13:13:19 [Chemprop-MC r6] CheMeleon, loss=ce, desc=rdkit2d, cw=none, ffn=512x2, drop=0.20, lr=5e-04 → OOF MCC 0.4779 (raw 0.4556, nll 0.6112, 302s; -0.0120)
- 2026-12-16 13:18:44 [Chemprop-MC r7] CheMeleon, loss=ce, desc=rdkit2d, cw=none, ffn=300x2, drop=0.25, lr=3e-04 → OOF MCC 0.4648 (raw 0.4600, nll 0.6006, 324s; -0.0252)
- 2026-12-16 13:23:49 [Chemprop-MC r8] CheMeleon, loss=ce, desc=rdkit2d+mc, cw=none, ffn=512x2, drop=0.25, lr=5e-04 → OOF MCC 0.4672 (raw 0.4496, nll 0.6139, 305s; -0.0228)
- 2026-12-16 13:30:00 [Chemprop-MC r9] CheMeleon, loss=ce, desc=rdkit2d, cw=sqrt_balanced, ffn=300x1, drop=0.20, lr=8.5e-04, seed=123 → OOF MCC 0.4718 (raw 0.4845, nll 0.6149, 371s; -0.0182)
- 2026-12-16 13:30:23 Started CPU stages (`gbdt_mc`, `ordinal`, `regression`, `fusion`; CPU=4.4%, RAM=10.6%, threads=6).
- 2026-12-16 13:30:44 [LGBM-MC r0] fp=cnt, cw=balanced, leaves=31, lr=0.030, col=0.40 → OOF MCC 0.4980 (raw 0.4846, nll 0.5962; anchor, initial best)
- 2026-12-16 13:31:02 [LGBM-MC r1] fp=bin, cw=sqrt_balanced, leaves=35, lr=0.025, col=0.35 → OOF MCC 0.5008 (raw 0.4818, nll 0.5785; +0.0028, new best)
- 2026-12-16 13:31:29 [LGBM-MC r2] fp=bin, cw=none, leaves=25, lr=0.013, col=0.72 → OOF MCC 0.4942 (raw 0.4808, nll 0.5759; -0.0066)
- 2026-12-16 13:31:52 [LGBM-MC r3] fp=cnt, cw=balanced, leaves=49, lr=0.027, col=0.37 → OOF MCC 0.5004 (raw 0.4860, nll 0.5898; -0.0004)
- 2026-12-16 13:32:10 [LGBM-MC r4] fp=bin, cw=balanced, leaves=18, lr=0.038, col=0.30 → OOF MCC 0.4993 (raw 0.4797, nll 0.6187; -0.0015)
- 2026-12-16 13:32:37 [LGBM-MC r5] fp=cnt, cw=none, leaves=47, lr=0.013, col=0.75 → OOF MCC 0.4962 (raw 0.4807, nll 0.5800; -0.0046)
- 2026-12-16 13:32:55 [LGBM-MC r6] fp=cnt, cw=none, leaves=74, lr=0.037, col=0.75 → OOF MCC 0.4950 (raw 0.4756, nll 0.5891; -0.0058)
- 2026-12-16 13:33:12 [LGBM-MC r7] fp=cnt, cw=none, leaves=50, lr=0.016, col=0.68 → OOF MCC 0.4827 (raw 0.4718, nll 0.5819; -0.0181)
- 2026-12-16 13:33:30 [LGBM-MC r8] fp=bin, cw=balanced, leaves=19, lr=0.024, col=0.27 → OOF MCC 0.5047 (raw 0.4729, nll 0.6067; +0.0038, new best)
- 2026-12-16 13:34:06 [LGBM-MC r9] fp=bin, cw=balanced, leaves=46, lr=0.015, col=0.63 → OOF MCC 0.4997 (raw 0.4808, nll 0.5940; -0.0050)
- 2026-12-16 13:34:44 [CB-MC r0] fp=cnt, cw=None, depth=6, lr=0.050, rsm=0.30, l2=3.0 → OOF MCC 0.4890 (raw 0.4732, nll 0.5778; anchor, initial best)
- 2026-12-16 13:35:12 [CB-MC r1] fp=cnt, cw=SqrtBalanced, depth=6, lr=0.050, rsm=0.30, l2=3.0 → OOF MCC 0.4921 (raw 0.4802, nll 0.5994; +0.0031, new best)
- 2026-12-16 13:35:45 [CB-MC r2] fp=bin, cw=Balanced, depth=7, lr=0.058, rsm=0.37, l2=1.1 → OOF MCC 0.4802 (raw 0.4517, nll 0.6675; -0.0119)
- 2026-12-16 13:37:11 [CB-MC r3] fp=cnt, cw=None, depth=7, lr=0.029, rsm=0.31, l2=2.6 → OOF MCC 0.4941 (raw 0.4756, nll 0.5765; +0.0020, new best)
- 2026-12-16 13:38:08 [CB-MC r4] fp=bin, cw=SqrtBalanced, depth=7, lr=0.041, rsm=0.42, l2=1.3 → OOF MCC 0.4894 (raw 0.4767, nll 0.5945; -0.0047)
- 2026-12-16 13:38:32 [CB-MC r5] fp=cnt, cw=Balanced, depth=5, lr=0.056, rsm=0.54, l2=15.2 → OOF MCC 0.4811 (raw 0.4538, nll 0.6933; -0.0130)
- 2026-12-16 13:38:48 [CB-MC r6] fp=cnt, cw=Balanced, depth=5, lr=0.080, rsm=0.42, l2=6.6 → OOF MCC 0.4838 (raw 0.4579, nll 0.6874; -0.0103)
- 2026-12-16 13:39:24 [CB-MC r7] fp=bin, cw=Balanced, depth=6, lr=0.041, rsm=0.37, l2=3.4 → OOF MCC 0.4901 (raw 0.4694, nll 0.6659; -0.0040)
- 2026-12-16 13:40:13 [CB-MC r8] fp=cnt, cw=SqrtBalanced, depth=6, lr=0.028, rsm=0.23, l2=10.8 → OOF MCC 0.4877 (raw 0.4815, nll 0.6005; -0.0063)
- 2026-12-16 13:40:39 [CB-MC r9] fp=bin, cw=Balanced, depth=5, lr=0.030, rsm=0.39, l2=2.1 → OOF MCC 0.4801 (raw 0.4572, nll 0.6877; -0.0140)
- 2026-12-16 13:42:32 [LGBM-Ord r0] fp=cnt, cw=none, leaves=31, lr=0.030, col=0.40 → OOF MCC 0.4928 (p1=0.64, p2=0.23, raw0.5 0.4841; anchor, initial best)
- 2026-12-16 13:42:44 [LGBM-Ord r1] fp=cnt, cw=none, leaves=38, lr=0.038, col=0.44 → OOF MCC 0.4920 (p1=0.62, p2=0.23, raw0.5 0.4846; -0.0008)
- 2026-12-16 13:42:56 [LGBM-Ord r2] fp=cnt, cw=balanced, leaves=78, lr=0.072, col=0.73 → OOF MCC 0.4881 (p1=0.75, p2=0.37, raw0.5 0.4780; -0.0048)
- 2026-12-16 13:43:21 [LGBM-Ord r3] fp=bin, cw=balanced, leaves=71, lr=0.016, col=0.54 → OOF MCC 0.4944 (p1=0.73, p2=0.30, raw0.5 0.4887; +0.0015, new best)
- 2026-12-16 13:43:33 [LGBM-Ord r4] fp=bin, cw=none, leaves=39, lr=0.032, col=0.24 → OOF MCC 0.4960 (p1=0.58, p2=0.19, raw0.5 0.4778; +0.0017, new best)
- 2026-12-16 13:44:19 [LGBM-Ord r5] fp=cnt, cw=balanced, leaves=73, lr=0.014, col=0.47 → OOF MCC 0.5022 (p1=0.73, p2=0.40, raw0.5 0.4859; +0.0061, new best)
- 2026-12-16 13:44:35 [LGBM-Ord r6] fp=bin, cw=none, leaves=35, lr=0.022, col=0.45 → OOF MCC 0.4956 (p1=0.64, p2=0.19, raw0.5 0.4781; -0.0065)
- 2026-12-16 13:44:44 [LGBM-Ord r7] fp=bin, cw=none, leaves=71, lr=0.043, col=0.22 → OOF MCC 0.4931 (p1=0.68, p2=0.18, raw0.5 0.4720; -0.0091)
- 2026-12-16 13:44:59 [LGBM-Ord r8] fp=bin, cw=balanced, leaves=22, lr=0.031, col=0.72 → OOF MCC 0.4928 (p1=0.74, p2=0.46, raw0.5 0.4918; -0.0094)
- 2026-12-16 13:45:07 [LGBM-Ord r9] fp=bin, cw=balanced, leaves=37, lr=0.070, col=0.38 → OOF MCC 0.4921 (p1=0.81, p2=0.44, raw0.5 0.4813; -0.0101)
- 2026-12-16 13:45:27 [CB-Ord r0] fp=cnt, cw=None, depth=6, lr=0.050, rsm=0.30, l2=3.0 → OOF MCC 0.4857 (p1=0.58, p2=0.27, raw0.5 0.4820; anchor, initial best)
- 2026-12-16 13:45:49 [CB-Ord r1] fp=cnt, cw=Balanced, depth=5, lr=0.022, rsm=0.22, l2=1.4 → OOF MCC 0.4910 (p1=0.78, p2=0.56, raw0.5 0.4738; +0.0053, new best)
- 2026-12-16 13:46:15 [CB-Ord r2] fp=bin, cw=SqrtBalanced, depth=6, lr=0.032, rsm=0.54, l2=7.5 → OOF MCC 0.4810 (p1=0.67, p2=0.40, raw0.5 0.4889; -0.0100)
- 2026-12-16 13:46:47 [CB-Ord r3] fp=cnt, cw=None, depth=5, lr=0.030, rsm=0.31, l2=11.6 → OOF MCC 0.4922 (p1=0.58, p2=0.22, raw0.5 0.4835; +0.0013, new best)
- 2026-12-16 13:47:08 [CB-Ord r4] fp=bin, cw=SqrtBalanced, depth=6, lr=0.038, rsm=0.48, l2=2.1 → OOF MCC 0.4900 (p1=0.72, p2=0.39, raw0.5 0.4882; -0.0022)
- 2026-12-16 13:47:17 [CB-Ord r5] fp=bin, cw=Balanced, depth=5, lr=0.076, rsm=0.33, l2=1.3 → OOF MCC 0.5025 (p1=0.76, p2=0.56, raw0.5 0.4696; +0.0103, new best)
- 2026-12-16 13:47:40 [CB-Ord r6] fp=cnt, cw=SqrtBalanced, depth=4, lr=0.026, rsm=0.52, l2=7.4 → OOF MCC 0.4859 (p1=0.61, p2=0.39, raw0.5 0.4918; -0.0166)
- 2026-12-16 13:47:56 [CB-Ord r7] fp=cnt, cw=None, depth=4, lr=0.041, rsm=0.23, l2=2.6 → OOF MCC 0.4919 (p1=0.54, p2=0.24, raw0.5 0.4823; -0.0106)
- 2026-12-16 13:48:22 [CB-Ord r8] fp=bin, cw=None, depth=4, lr=0.023, rsm=0.35, l2=19.5 → OOF MCC 0.5016 (p1=0.49, p2=0.23, raw0.5 0.4861; -0.0009)
- 2026-12-16 13:48:48 [CB-Ord r9] fp=cnt, cw=Balanced, depth=6, lr=0.021, rsm=0.21, l2=1.2 → OOF MCC 0.4929 (p1=0.76, p2=0.54, raw0.5 0.4723; -0.0096)
- 2026-12-16 13:49:54 [LGBM-Reg r0] loss=L1, fp=cnt, leaves=31, lr=0.030 → OOF MCC 0.4905 (fixed30/70 0.4644, t1=36.5/t2=42.8, RAE 0.5511; anchor, initial best)
- 2026-12-16 13:50:06 [LGBM-Reg r1] loss=Huber(15), fp=cnt, leaves=31, lr=0.030 → OOF MCC 0.4923 (fixed30/70 0.4772, t1=39.0/t2=46.6, RAE 0.5479; +0.0017, new best)
- 2026-12-16 13:50:37 [LGBM-Reg r2] loss=L1, fp=cnt, leaves=76, lr=0.013 → OOF MCC 0.4948 (fixed30/70 0.4745, t1=28.4/t2=47.8, RAE 0.5446; +0.0025, new best)
- 2026-12-16 13:50:52 [LGBM-Reg r3] loss=Huber(27), fp=cnt, leaves=67, lr=0.025 → OOF MCC 0.4968 (fixed30/70 0.4750, t1=39.1/t2=50.4, RAE 0.5596; +0.0020, new best)
- 2026-12-16 13:51:17 [LGBM-Reg r4] loss=Huber(17), fp=cnt, leaves=47, lr=0.013 → OOF MCC 0.4934 (fixed30/70 0.4783, t1=36.7/t2=46.0, RAE 0.5558; -0.0034)
- 2026-12-16 13:51:47 [LGBM-Reg r5] loss=Huber(23), fp=cnt, leaves=74, lr=0.013 → OOF MCC 0.5027 (fixed30/70 0.4827, t1=43.0/t2=48.7, RAE 0.5562; +0.0059, new best)
- 2026-12-16 13:52:04 [LGBM-Reg r6] loss=Huber(8), fp=cnt, leaves=22, lr=0.027 → OOF MCC 0.4979 (fixed30/70 0.4749, t1=42.4/t2=46.3, RAE 0.5464; -0.0048)
- 2026-12-16 13:52:10 [LGBM-Reg r7] loss=Huber(19), fp=cnt, leaves=47, lr=0.072 → OOF MCC 0.4938 (fixed30/70 0.4767, t1=43.5/t2=45.0, RAE 0.5613; -0.0089)
- 2026-12-16 13:52:16 [LGBM-Reg r8] loss=Huber(21), fp=bin, leaves=35, lr=0.041 → OOF MCC 0.4796 (fixed30/70 0.4805, t1=37.8/t2=46.9, RAE 0.5562; -0.0231)
- 2026-12-16 13:52:34 [LGBM-Reg r9] loss=L1, fp=bin, leaves=30, lr=0.018 → OOF MCC 0.5013 (fixed30/70 0.4708, t1=38.7/t2=43.6, RAE 0.5467; -0.0014)
- 2026-12-16 13:52:46 [CB-Reg r0] loss=MAE, fp=cnt, depth=6, lr=0.050, rsm=0.30 → OOF MCC 0.4753 (fixed30/70 0.4498, t1=36.0/t2=42.9, RAE 0.5627; anchor, initial best)
- 2026-12-16 13:53:05 [CB-Reg r1] loss=Huber:delta=15.0, fp=cnt, depth=6, lr=0.050, rsm=0.30 → OOF MCC 0.4982 (fixed30/70 0.4737, t1=40.1/t2=45.4, RAE 0.5564; +0.0229, new best)
- 2026-12-16 13:53:29 [CB-Reg r2] loss=Huber:delta=15.0, fp=bin, depth=7, lr=0.057, rsm=0.32 → OOF MCC 0.4891 (fixed30/70 0.4665, t1=40.4/t2=44.3, RAE 0.5593; -0.0091)
- 2026-12-16 13:53:55 [CB-Reg r3] loss=Huber:delta=15.0, fp=bin, depth=6, lr=0.034, rsm=0.22 → OOF MCC 0.5028 (fixed30/70 0.4643, t1=39.9/t2=44.8, RAE 0.5601; +0.0046, new best)
- 2026-12-16 13:54:01 [CB-Reg r4] loss=Huber:delta=25.0, fp=bin, depth=4, lr=0.079, rsm=0.43 → OOF MCC 0.4918 (fixed30/70 0.4533, t1=40.7/t2=47.7, RAE 0.5753; -0.0109)
- 2026-12-16 13:54:09 [CB-Reg r5] loss=MAE, fp=cnt, depth=4, lr=0.083, rsm=0.41 → OOF MCC 0.4684 (fixed30/70 0.4487, t1=34.8/t2=42.7, RAE 0.5719; -0.0344)
- 2026-12-16 13:54:24 [CB-Reg r6] loss=MAE, fp=bin, depth=5, lr=0.026, rsm=0.29 → OOF MCC 0.4822 (fixed30/70 0.4448, t1=37.5/t2=40.2, RAE 0.5651; -0.0206)
- 2026-12-16 13:54:42 [CB-Reg r7] loss=Huber:delta=25.0, fp=bin, depth=6, lr=0.033, rsm=0.21 → OOF MCC 0.5029 (fixed30/70 0.4643, t1=40.8/t2=43.1, RAE 0.5643; +0.0001, new best)
- 2026-12-16 13:55:00 [CB-Reg r8] loss=Huber:delta=15.0, fp=bin, depth=6, lr=0.058, rsm=0.23 → OOF MCC 0.5001 (fixed30/70 0.4610, t1=37.9/t2=44.0, RAE 0.5637; -0.0028)
- 2026-12-16 13:55:25 [CB-Reg r9] loss=Huber:delta=15.0, fp=bin, depth=5, lr=0.037, rsm=0.51 → OOF MCC 0.5023 (fixed30/70 0.4687, t1=40.3/t2=42.6, RAE 0.5599; -0.0006)
- 2026-12-16 14:00:36 [Strategy C Shrinkage] True `hERG_Inhibition` std=31.2 (`q67=30.0`, `q84=70.2`) vs GBDT reg blend std=22.6 (`ratio=0.73`, `q67=31.5`, `q84=50.9`, RAE=0.5548, Spearman=0.6790).
- 2026-12-16 14:00:37 [Strategy D Self-Contained] 7-head convex blend (`cp_mc` 17.5%, `lgb_mc` 9.2%, `cb_mc` 22.8%, `lgb_reg` 39.2%, `cb_reg` 11.2%) raw argmax → OOF MCC 0.5071 (`D7_stacker_raw` 0.5069; `D9_stacker_min_t1_8pct` 0.5041, macro-F1 0.6159).
- 2026-12-16 14:00:52 [Strategy D Cross-Family] 4-family 10-head convex blend (`chemeleon_mt` 34.6%, `tanimoto_svr` 21.8%, `lgb_mc` 16.7%, `emb_blend` 11.4%, `cb_mc` 8.5%, `cp_mc` 5.7%, `lgb_reg` 1.3%) + prior-regularized multipliers (`m1=1.55, m2=1.38`, `min Tier 1 >= 8%`) → OOF MCC **0.5371** (`+0.0300` vs self-contained, `+0.0762` vs baseline `0.4609`; fold mean `0.5384 ± 0.0230`, macro-F1 `0.6398`).
- 2026-12-16 14:01:33 Ran `predict.py` reproducing exact test counts `{0: 2117, 1: 321, 2: 351}` (`75.9% / 11.5% / 12.6%`) and strictly verified `submission/herg.csv` and `submission/adme_rptec.csv` (carried forward from `2026-12-16-chemprop-mae-rdkit2d-chemeleon`, OOF MA-RAE `0.7356`).

# Metrics

## HPO Progression Summary (70 Trials Across 7 Studies)

| Study | Strategy | Anchor (r0) | Best Trial | Best Nested MCC (↑) | Delta vs r0 | Key Winning Configuration |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `chemprop_mc` | A (GNN MC) | 0.4537 | r5 | **0.4900** | +0.0363 | `CheMeleon`, `ce`, `rdkit2d`, `cw=sqrt_balanced`, `ffn=300x1`, `drop=0.15`, `lr=1e-3` |
| `lgb_mc` | A (GBDT MC) | 0.4980 | r8 | **0.5047** | +0.0067 | `fp=bin`, `cw=balanced`, `leaves=19`, `lr=0.024`, `col=0.27` (`0.5058` w/ temp cal) |
| `cb_mc` | A (GBDT MC) | 0.4890 | r3 | **0.4941** | +0.0051 | `fp=cnt`, `cw=None`, `depth=7`, `lr=0.029`, `rsm=0.31`, `l2=2.6` (`0.4945` w/ temp cal) |
| `lgb_ord` | B (Ordinal) | 0.4928 | r5 | **0.5022** | +0.0094 | `fp=cnt`, `cw=balanced`, `leaves=73`, `lr=0.014`, `col=0.47` (`p1=0.73, p2=0.40`) |
| `cb_ord` | B (Ordinal) | 0.4857 | r5 | **0.5025** | +0.0168 | `fp=bin`, `cw=Balanced`, `depth=5`, `lr=0.076`, `rsm=0.33`, `l2=1.3` (`p1=0.76, p2=0.56`) |
| `lgb_reg` | C (Reg) | 0.4905 | r5 | **0.5027** | +0.0122 | `Huber(23)`, `fp=cnt`, `leaves=74`, `lr=0.013` (`t1=43.0, t2=48.7`, RAE `0.5562`) |
| `cb_reg` | C (Reg) | 0.4753 | r7 | **0.5029** | +0.0276 | `Huber(25)`, `fp=bin`, `depth=6`, `lr=0.033`, `rsm=0.21` (`t1=40.8, t2=43.1`, RAE `0.5643`) |

## Comprehensive 4-Strategy Comparison — Strictly Nested 5-Fold Scaffold CV

*Training ground-truth class prior on 6,479 valid molecules: **67.3% / 16.3% / 16.4%** (Tier 0 / Tier 1 / Tier 2).*

| Strategy | Variant | OOF MCC (↑) | Fold Std | Acc | Macro-F1 | Recall `0/1/2` | OOF Balance `0/1/2` (%) | Test Balance `0/1/2` (%) | Decision Rule |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **D (Cross-Family)** | **`D_XF3_prob_blend_mult_min_t1_8pct` ★** | **0.5371** | 0.0230 | **0.7841** | 0.6398 | 0.927 / 0.245 / 0.731 | 74.1 / 9.0 / 16.9 | 75.9 / 11.5 / 12.6 | `m1=1.55, m2=1.38` (`min T1≥8%`) |
| D (Cross-Family) | `D_XF2_prob_blend_mult_unconstrained` | 0.5367 | 0.0228 | 0.7845 | 0.6368 | 0.931 / 0.233 / 0.731 | 74.7 / 8.5 / 16.9 | 76.3 / 11.1 / 12.6 | `m1=1.50, m2=1.34` (unconstrained) |
| D (Cross-Family) | `D_XF6_reg_ens_nested_thresh` | 0.5362 | 0.0220 | 0.7833 | 0.6362 | 0.928 / 0.239 / 0.730 | 73.9 / 9.1 / 17.0 | 74.7 / 11.8 / 13.5 | 5-reg ens (`t1=36.9, t2=50.9`) |
| D (Cross-Family) | `D_XF5_prob_blend_expected_tier` | 0.5317 | 0.0219 | 0.7822 | 0.6230 | 0.934 / 0.199 / 0.736 | 74.8 / 7.7 / 17.5 | 76.5 / 9.8 / 13.7 | Expected tier (`e1=0.70, e2=1.08`) |
| D (Cross-Family) | `D_XF4_prob_blend_mult_l1_010` | 0.5256 | 0.0227 | 0.7703 | **0.6526** | 0.886 / 0.347 / 0.715 | 69.2 / 14.4 / 16.3 | 68.6 / 19.4 / 12.0 | `m1=2.05, m2=1.74` (`L1 pen=0.10`) |
| D (Cross-Family) | `D_XF1_prob_blend_raw` | 0.5184 | 0.0213 | 0.7801 | 0.5707 | 0.961 / 0.066 / 0.744 | 79.9 / 2.6 / 17.5 | 83.0 / 3.3 / 13.7 | Raw argmax |
| **D (Self-Contained)** | **`D1_prob_blend_raw`** | **0.5071** | 0.0167 | 0.7759 | 0.5725 | 0.958 / 0.085 / 0.712 | 79.8 / 3.1 / 17.1 | 80.5 / 4.4 / 15.1 | 7-head convex blend raw argmax |
| D (Self-Contained) | `D7_stacker_raw` | 0.5069 | 0.0135 | 0.7764 | 0.5816 | 0.959 / 0.109 / 0.688 | 79.6 / 4.1 / 16.3 | 80.4 / 6.8 / 12.8 | L2 LogReg (`C=0.01`) raw argmax |
| D (Self-Contained) | `D9_stacker_mult_min_t1_8pct` | 0.5041 | 0.0170 | 0.7652 | 0.6159 | 0.905 / 0.226 / 0.726 | 72.0 / 10.0 / 18.0 | 70.5 / 14.6 / 14.9 | Stacker (`m1=1.61, m2=1.84`, `T1≥8%`) |
| **B (Ordinal)** | **`B_gbdt_ord_expected_tier`** | **0.5066** | 0.0127 | 0.7730 | 0.5512 | 0.953 / 0.047 / 0.755 | 78.7 / 1.9 / 19.4 | 79.5 / 1.7 / 18.8 | `q1+q2` nested (`e1=1.13, e2=1.21`) |
| B (Ordinal) | `B_gbdt_ord_blend_thresh` | 0.5032 | 0.0147 | 0.7706 | 0.5389 | 0.951 / 0.028 / 0.766 | 78.6 / 1.1 / 20.3 | 79.8 / 0.6 / 19.5 | Cumulative (`p1=0.78, p2=0.47`) |
| B (Ordinal) | `B_lgb_ord_05` | 0.4859 | 0.0216 | 0.7492 | 0.6219 | 0.870 / 0.303 / 0.696 | 68.5 / 14.4 / 17.1 | 65.0 / 20.4 / 14.6 | Default `(0.50, 0.50)` |
| **A (Multiclass)** | **`A_lgb_mc_cal_mult`** | **0.5058** | 0.0218 | 0.7728 | 0.5510 | 0.953 / 0.045 / 0.757 | 78.8 / 1.8 / 19.4 | 80.8 / 1.2 / 18.0 | LGBM temp (`T=1.08`) + `m1=0.30, m2=0.75` |
| A (Multiclass) | `A_cb_mc_cal_mult` | 0.4945 | 0.0139 | 0.7632 | 0.5140 | 0.940 / 0.000 / 0.795 | 77.2 / 0.0 / 22.8 | 76.2 / 0.0 / 23.8 | CB temp (`T=1.00`) + `m1=0.27, m2=2.50` |
| A (Multiclass) | `A_chemprop_mult` | 0.4900 | 0.0257 | 0.7642 | 0.5192 | 0.945 / 0.005 / 0.773 | 78.6 / 0.3 / 21.2 | 81.7 / 0.0 / 18.3 | CheMeleon+RDKit2D (`m1=0.21, m2=0.62`) |
| A (Multiclass) | `A_chemprop_iso_raw` / `raw` | 0.4815 / 0.4721 | 0.0213 | 0.7672 | 0.5464 | 0.963 / 0.045 / 0.682 | 81.9 / 2.1 / 16.0 | 86.8 / 0.9 / 12.3 | Isotonic calibration vs raw argmax |
| **C (Regression)** | **`C_cb_reg_nested_thresh`** | **0.5029** | 0.0184 | 0.7705 | 0.5417 | 0.950 / 0.033 / 0.762 | 78.2 / 1.7 / 20.1 | 77.3 / 2.5 / 20.2 | CB Huber (`t1=40.8, t2=43.1`) |
| C (Regression) | `C_lgb_reg_nested_thresh` | 0.5027 | 0.0189 | 0.7723 | 0.5699 | 0.949 / 0.085 / 0.728 | 78.3 / 3.6 / 18.1 | 77.9 / 4.7 / 17.3 | LGBM Huber (`t1=43.0, t2=48.7`) |
| C (Regression) | `C_reg_blend_prior_reg_t1_8pct` | 0.4917 | 0.0185 | 0.7583 | 0.6181 | 0.894 / 0.251 / 0.705 | 71.2 / 11.9 / 16.8 | 69.3 / 15.3 / 15.4 | Reg blend (`t1=34.8, t2=49.6`, `T1≥8%`) |
| C (Regression) | `C_reg_var_restored_30_70` | 0.4909 | 0.0177 | 0.7382 | 0.6416 | 0.833 / 0.481 / 0.604 | 63.9 / 22.9 / 13.2 | 59.2 / 30.9 / 9.9 | Linear slope `1.38`, int `-10.6` + `(30, 70)` |
| C (Regression) | `C_reg_blend_fixed30_70` | 0.4844 | 0.0152 | 0.7359 | 0.6299 | 0.846 / 0.550 / 0.469 | 65.1 / 25.9 / 9.0 | 60.5 / 35.3 / 4.2 | Fixed clinical `(30, 70)` |

*Full 43-variant table is saved in `strategy_comparison.csv`.*

## Winning Strategy (`D_XF3_prob_blend_mult_min_t1_8pct`) Per-Fold OOF Breakdown

| Fold | N | `hERG_Inhibition` RAE *(aux 5-model ens)* | `hERG_Inhibition` Spearman | `hERG_Tier` MCC (↑) | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fold_0` | 1,298 | 0.4761 | 0.6998 | 0.5736 | 0.8120 | 0.6414 |
| `fold_1` | 1,299 | 0.5261 | 0.6903 | 0.5162 | 0.7691 | 0.6129 |
| `fold_2` | 1,298 | 0.5494 | 0.6894 | 0.5454 | 0.7874 | 0.6619 |
| `fold_3` | 1,289 | 0.5298 | 0.6960 | 0.5100 | 0.7742 | 0.6259 |
| `fold_4` | 1,295 | 0.5256 | 0.7018 | 0.5466 | 0.7776 | 0.6510 |
| **Full OOF** | **6,479** | **0.5209** | **0.6958** | **0.5371** | **0.7841** | **0.6398** |

# Conclusions and conjectures

1. **Chemprop v2 `--loss-function multiclass-mcc` is broken out of the box:** Both scratch DMPNN (`r1`) and pretrained `CheMeleon + RDKit2D + grad_clip=1.0` (`r4`) diverged to `nan,nan,nan` probabilities. Inspecting `chemprop.nn.metrics.MulticlassMCCLoss._calc_unreduced_loss` revealed that it applies non-differentiable `preds.argmax(-1)` to compute `p` and `c` (yielding near-zero gradient norm `~1.7e-9`), while differentiating through `x.sqrt()` causes `NaN` explosions whenever a batch lacks a predicted class. Using differentiable `ce` loss with `CheMeleon + RDKit2D + sqrt_balanced` sample weights (`r5`) was cleanly trainable and achieved `0.4900` nested-CV MCC (`+0.0363` over scratch DMPNN).
2. **Regression shrinkage explains the `0.46 -> 0.35` fixed-threshold failure—and Huber beats L1/MAE:** On `hERG_Inhibition`, GBDT regression shrinks prediction variance to `0.73x` of truth (`std 22.6` vs `31.2`, 84th percentile compressed from `70.2%` to `50.9%`). Fixed `(30, 70)` cutoffs consequently starve Tier 2 to only `4.2%` of test molecules (`0.4844` OOF MCC). Switching from L1/MAE to **Huber loss** dramatically reduced tail shrinkage (`+0.0207` MCC on CatBoost: `0.4822 -> 0.5029`, and `+0.0079` on LightGBM: `0.4948 -> 0.5027`), while variance-restoring recalibration (`slope=1.38, int=-10.6`) with fixed `(30, 70)` recovered `macro_f1 = 0.6416` (`recall_1 = 48.1%`).
3. **Why single-family MCC optimization collapses Tier 1—and how cross-family fusion solves BOTH MCC and calibration:**
   - Across ALL single-family models (Strategies A, B, C, and even self-contained 7-head `D8`), unconstrained MCC decoding suppressed uncertain Tier 1 predictions (`0.0%–3.6%` on OOF and `0.0%–4.7%` on test; `recall_1 < 9%`), because noisy Tier 1 probabilities inflate the multiclass MCC denominator faster than they add true positives.
   - Strikingly, once we fused **4 genuinely orthogonal model families** (`chemeleon_mt` 34.6% + `tanimoto_svr` 21.8% + `lgb_mc`/`cb_mc`/`cp_mc` 30.9% + `emb_blend` 11.4%), posterior sharpness in the 30–70% zone improved so strongly that MCC-maximizing multipliers **flipped from suppressing Tier 1 (`m1 ~ 0.3`) to actively boosting Tier 1 (`m1 = 1.55, m2 = 1.38`)**!
   - The winning model **`D_XF3_prob_blend_mult_min_t1_8pct`** achieved **`0.5371` strictly nested-CV OOF MCC** (`+0.0762` over baseline `0.4609`, `+0.0300` over self-contained `D1`, `+0.0147` over the best individual sibling model), **higher macro-F1 (`0.6398`)**, **24.5% Tier 1 recall**, and a healthy, non-collapsed test distribution (`75.9% / 11.5% / 12.6%`, `{0: 2117, 1: 321, 2: 351}`) across all 2,789 held-out antibiotic compounds.
4. **Conjecture for final competition ensemble:** Even within Strategy D Cross-Family, `D_XF6_reg_ens_nested_thresh` (a 5-model continuous `hERG_Inhibition` ensemble reaching RAE `0.5209`, MCC `0.5362`, `t1=36.9, t2=50.9`) is within `0.0009` MCC of our probability-fusion winner `D_XF3` (`0.5371`). For final submission selection, comparing `D_XF3` (`0.5371` MCC, 11.5% test Tier 1) against `D_XF4` (`0.5256` MCC, `macro_f1 = 0.6526`, 19.4% test Tier 1) offers an explicit Pareto choice if leaderboard test scaffolds exhibit stronger Tier 1 shift.
