# 2026-12-16-gbdt-fp-rdkit2d

## Hypothesis

Gradient boosted decision trees (LightGBM and CatBoost) trained with L1/MAE loss on Morgan fingerprints + MACCS keys + RDKit 2D physicochemical descriptors will match or outperform graph-only neural baselines on ADME endpoints dominated by global physchem properties (`PPB_fu`, `MDCK-MDR1_Papp`, `HLM_CLint`), benefit from blending asymmetric (leaf-wise LightGBM) and oblivious (symmetric CatBoost) tree ensembles, and provide strong orthogonal predictions for downstream multi-family ensembling.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold Bemis-Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`, 6,509 molecules; each fold uses scaffold-disjoint `val` strictly for early stopping and evaluates on held-out `test` with zero leakage).
- **Features:** Cached 2,426-dim tabular matrix (`data/processed/features_fp_rdkit2d.npz`): Morgan radius-2 2048-bit fingerprints (`cnt` vs `bin` selected per study in HPO) + 167 MACCS keys + 211 valid median-imputed RDKit 2D descriptors.
- **Targets & Losses:**
  - Track 1 Regression: `log10` transform on `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`; linear scale on `RPTEC_Cytotoxicity` (plus training-only `hERG_Inhibition`). Single-task LightGBM (`objective="regression_l1"`, up to 2,500 trees, ES=50) and CatBoost (`loss_function="MAE"`, CPU, up to 1,500 trees, ES=80).
  - Track 2 Classification (`hERG_Tier`, 3-class): Direct LightGBM (`multiclass`) and CatBoost (`MultiClass`), compared against `hERG_Inhibition` regression mapped via fixed `(30, 70)` thresholds and zero-leakage nested-CV tuned thresholds / class multipliers.
- **HPO & Ensembling:** 10 Optuna TPE rounds per study (40 trials total across `lgb_reg`, `lgb_cls`, `cb_reg`, `cb_cls`) on 6 CPU threads (`OMP_NUM_THREADS=6`). Evaluated LightGBM, CatBoost, 50/50 blend, and nested-CV weighted blend (`blend_final`).

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV implementation and training.
- 2026-12-16 11:54:43 Started `train.py` (6 CPU threads, RAM 5.3% / 63.6 GB free, GPU VRAM 0.1%) on frozen 5-fold scaffold splits and 2,426 FP+RDKit2D features.
- 2026-12-16 11:55:09 [LGBM-Reg r0] morgan=cnt, leaves=31, lr=0.030, colsample=0.40, min_child=20 → OOF MA-RAE 0.7547 (anchor, initial best)
- 2026-12-16 11:55:26 [LGBM-Reg r1] morgan=bin, leaves=63, lr=0.051, colsample=0.29, min_child=17 → OOF MA-RAE 0.7640 (+0.0094)
- 2026-12-16 11:55:44 [LGBM-Reg r2] morgan=cnt, leaves=82, lr=0.076, colsample=0.31, min_child=20 → OOF MA-RAE 0.7696 (+0.0149)
- 2026-12-16 11:56:03 [LGBM-Reg r3] morgan=cnt, leaves=26, lr=0.042, colsample=0.42, min_child=24 → OOF MA-RAE 0.7589 (+0.0042)
- 2026-12-16 11:56:54 [LGBM-Reg r4] morgan=bin, leaves=64, lr=0.016, colsample=0.24, min_child=18 → OOF MA-RAE 0.7600 (+0.0053)
- 2026-12-16 11:57:21 [LGBM-Reg r5] morgan=cnt, leaves=50, lr=0.047, colsample=0.50, min_child=16 → OOF MA-RAE 0.7651 (+0.0104)
- 2026-12-16 11:58:01 [LGBM-Reg r6] morgan=cnt, leaves=59, lr=0.036, colsample=0.78, min_child=19 → OOF MA-RAE 0.7580 (+0.0033)
- 2026-12-16 11:59:08 [LGBM-Reg r7] morgan=bin, leaves=30, lr=0.017, colsample=0.40, min_child=12 → OOF MA-RAE 0.7557 (+0.0010)
- 2026-12-16 11:59:38 [LGBM-Reg r8] morgan=cnt, leaves=26, lr=0.037, colsample=0.24, min_child=50 → OOF MA-RAE 0.7610 (+0.0063)
- 2026-12-16 12:00:03 [LGBM-Reg r9] morgan=bin, leaves=74, lr=0.049, colsample=0.24, min_child=49 → OOF MA-RAE 0.7651 (+0.0104)
- 2026-12-16 12:00:45 [LGBM-Cls r0] morgan=cnt, leaves=31, lr=0.030, colsample=0.40, cw=balanced → OOF MCC 0.4846 (anchor, initial best)
- 2026-12-16 12:01:10 [LGBM-Cls r1] morgan=cnt, leaves=31, lr=0.030, colsample=0.40, cw=None → OOF MCC 0.4754 (-0.0092)
- 2026-12-16 12:01:48 [LGBM-Cls r2] morgan=bin, leaves=34, lr=0.019, colsample=0.72, cw=None → OOF MCC 0.4798 (-0.0047)
- 2026-12-16 12:02:57 [LGBM-Cls r3] morgan=cnt, leaves=85, lr=0.016, colsample=0.44, cw=balanced → OOF MCC 0.4812 (-0.0034)
- 2026-12-16 12:03:21 [LGBM-Cls r4] morgan=bin, leaves=69, lr=0.032, colsample=0.74, cw=None → OOF MCC 0.4727 (-0.0119)
- 2026-12-16 12:03:33 [LGBM-Cls r5] morgan=bin, leaves=88, lr=0.069, colsample=0.26, cw=None → OOF MCC 0.4771 (-0.0075)
- 2026-12-16 12:03:53 [LGBM-Cls r6] morgan=cnt, leaves=31, lr=0.067, colsample=0.80, cw=balanced → OOF MCC 0.4782 (-0.0064)
- 2026-12-16 12:04:06 [LGBM-Cls r7] morgan=bin, leaves=64, lr=0.049, colsample=0.32, cw=None → OOF MCC 0.4723 (-0.0123)
- 2026-12-16 12:04:37 [LGBM-Cls r8] morgan=bin, leaves=34, lr=0.025, colsample=0.35, cw=balanced → OOF MCC 0.4907 (+0.0062, new best)
- 2026-12-16 12:05:03 [LGBM-Cls r9] morgan=bin, leaves=63, lr=0.021, colsample=0.80, cw=balanced → OOF MCC 0.4820 (-0.0088)
- 2026-12-16 12:05:52 [CB-Reg r0] morgan=cnt, depth=6, lr=0.050, rsm=0.30, l2=3.0 → OOF MA-RAE 0.7629 (anchor, initial best)
- 2026-12-16 12:06:22 [CB-Reg r1] morgan=cnt, depth=5, lr=0.066, rsm=0.39, l2=1.9 → OOF MA-RAE 0.7621 (-0.0009, new best)
- 2026-12-16 12:06:46 [CB-Reg r2] morgan=bin, depth=5, lr=0.094, rsm=0.20, l2=2.4 → OOF MA-RAE 0.7693 (+0.0072)
- 2026-12-16 12:07:12 [CB-Reg r3] morgan=cnt, depth=4, lr=0.057, rsm=0.21, l2=5.2 → OOF MA-RAE 0.7705 (+0.0085)
- 2026-12-16 12:07:32 [CB-Reg r4] morgan=bin, depth=4, lr=0.080, rsm=0.21, l2=4.0 → OOF MA-RAE 0.7640 (+0.0020)
- 2026-12-16 12:08:15 [CB-Reg r5] morgan=bin, depth=7, lr=0.072, rsm=0.30, l2=9.7 → OOF MA-RAE 0.7667 (+0.0046)
- 2026-12-16 12:08:54 [CB-Reg r6] morgan=cnt, depth=6, lr=0.083, rsm=0.43, l2=10.8 → OOF MA-RAE 0.7744 (+0.0124)
- 2026-12-16 12:09:27 [CB-Reg r7] morgan=cnt, depth=5, lr=0.042, rsm=0.21, l2=0.7 → OOF MA-RAE 0.7626 (+0.0006)
- 2026-12-16 12:10:15 [CB-Reg r8] morgan=cnt, depth=5, lr=0.025, rsm=0.32, l2=1.6 → OOF MA-RAE 0.7636 (+0.0015)
- 2026-12-16 12:11:57 [CB-Reg r9] morgan=bin, depth=7, lr=0.031, rsm=0.16, l2=13.9 → OOF MA-RAE 0.7615 (-0.0006, new best)
- 2026-12-16 12:12:40 [CB-Cls r0] morgan=cnt, depth=6, lr=0.050, rsm=0.30, cw=Balanced → OOF MCC 0.4550 (anchor, initial best)
- 2026-12-16 12:14:07 [CB-Cls r1] morgan=cnt, depth=6, lr=0.050, rsm=0.30, cw=SqrtBalanced → OOF MCC 0.4776 (+0.0226, new best)
- 2026-12-16 12:15:49 [CB-Cls r2] morgan=cnt, depth=6, lr=0.050, rsm=0.30, cw=None → OOF MCC 0.4788 (+0.0012, new best)
- 2026-12-16 12:17:06 [CB-Cls r3] morgan=cnt, depth=4, lr=0.031, rsm=0.34, cw=SqrtBalanced → OOF MCC 0.4771 (-0.0016)
- 2026-12-16 12:18:33 [CB-Cls r4] morgan=bin, depth=6, lr=0.043, rsm=0.54, cw=Balanced → OOF MCC 0.4548 (-0.0240)
- 2026-12-16 12:20:19 [CB-Cls r5] morgan=bin, depth=5, lr=0.030, rsm=0.18, cw=None → OOF MCC 0.4750 (-0.0038)
- 2026-12-16 12:21:07 [CB-Cls r6] morgan=bin, depth=5, lr=0.030, rsm=0.25, cw=Balanced → OOF MCC 0.4550 (-0.0238)
- 2026-12-16 12:21:36 [CB-Cls r7] morgan=bin, depth=4, lr=0.066, rsm=0.18, cw=None → OOF MCC 0.4748 (-0.0040)
- 2026-12-16 12:21:59 [CB-Cls r8] morgan=bin, depth=5, lr=0.060, rsm=0.33, cw=Balanced → OOF MCC 0.4508 (-0.0280)
- 2026-12-16 12:22:36 [CB-Cls r9] morgan=bin, depth=4, lr=0.025, rsm=0.55, cw=SqrtBalanced → OOF MCC 0.4725 (-0.0063)
- 2026-12-16 12:27:39 Refit & saved best 5-fold LightGBM + CatBoost models (all 5 regression targets + `hERG_Tier`) to `models/gbdt_fp_rdkit2d/`; nested-CV blend achieved OOF MA-RAE **0.7531** (HLM 0.8626, MDCK 0.7311, PPB 0.5923, RPTEC 0.8267) and direct multiclass blend with nested-CV multipliers achieved OOF `hERG_Tier` MCC **0.5027**.
- 2026-12-16 12:27:52 Ran `predict.py` and strictly verified `submission/adme_rptec.csv` (2,789 rows, strictly positive log10 targets, zero NaN/Inf) and `submission/herg.csv` (2,789 rows, integer classes `{0: 2215, 1: 55, 2: 519}`).

# Metrics

## HPO Progression Summary (10 Optuna Trials per Study)

| Study | Metric | Anchor (r0) | Best Trial | Best Score | Delta vs r0 | Key Winning Settings |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `lgb_reg` | OOF MA-RAE (↓) | 0.7547 | r0 | **0.7547** | 0.0000 | `morgan=cnt`, `leaves=31`, `lr=0.030`, `colsample=0.40`, `min_child=20` |
| `lgb_cls` | OOF MCC (↑) | 0.4846 | r8 | **0.4907** | +0.0062 | `morgan=bin`, `leaves=34`, `lr=0.025`, `colsample=0.35`, `cw=balanced` |
| `cb_reg` | OOF MA-RAE (↓) | 0.7629 | r9 | **0.7615** | -0.0014 | `morgan=bin`, `depth=7`, `lr=0.031`, `rsm=0.16`, `l2=13.9` |
| `cb_cls` | OOF MCC (↑) | 0.4550 | r2 | **0.4788** | +0.0238 | `morgan=cnt`, `depth=6`, `lr=0.050`, `rsm=0.30`, `cw=None` |

## Model Comparison — Full 5-Fold Scaffold OOF (6,509 Molecules)

| Model | OOF MA-RAE (↓) | Fold Mean ± Std | HLM_CLint RAE | MDCK-MDR1 RAE | PPB_fu RAE | RPTEC RAE | hERG_Inh RAE | hERG_Tier MCC (↑) | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM (best) | 0.7547 | 0.7563 ± 0.0097 | 0.8638 | 0.7341 | **0.5920** | 0.8288 | 0.5511 | 0.4907 | 0.7523 | **0.6276** |
| CatBoost (best) | 0.7615 | 0.7631 ± 0.0076 | 0.8667 | 0.7369 | 0.6133 | 0.8291 | 0.5628 | 0.4788 | 0.7666 | 0.5671 |
| Blend 50/50 (raw) | 0.7543 | 0.7559 ± 0.0089 | **0.8623** | **0.7306** | 0.5984 | **0.8259** | 0.5531 | 0.4811 | 0.7614 | 0.5979 |
| **Blend Final (nested-CV)** | **0.7531** | **0.7547 ± 0.0093** | 0.8626 | 0.7311 | 0.5923 | 0.8267 | **0.5509** | **0.5027** | **0.7713** | 0.5513 |

*Nested-CV mean LightGBM blend weights (`w_lgb`): `PPB_fu=0.99`, `hERG_Inhibition=0.88`, `HLM_CLint=0.63`, `MDCK-MDR1_Papp=0.57`, `RPTEC_Cytotoxicity=0.52`.*

## Final Blend (`blend_final`) Full OOF Breakdown

| Target | Scale | N | RAE | MAE | RMSE | R² | Spearman | MCC | Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HLM_CLint` | log10 | 3,629 | 0.8626 | 0.3015 | 0.3760 | 0.2017 | 0.4655 | — | — | — |
| `MDCK-MDR1_Papp` | log10 | 1,961 | 0.7311 | 0.4060 | 0.6066 | 0.2794 | 0.6138 | — | — | — |
| `PPB_fu` | log10 | 4,226 | 0.5923 | 0.3020 | 0.4596 | 0.4978 | 0.7614 | — | — | — |
| `RPTEC_Cytotoxicity` | linear | 5,698 | 0.8267 | 15.0757 | 21.4782 | 0.1864 | 0.4263 | — | — | — |
| `hERG_Inhibition` *(aux)* | linear | 6,479 | 0.5509 | 13.6730 | 21.0931 | 0.5426 | 0.6727 | — | — | — |
| `hERG_Tier` | 3-class | 6,479 | — | — | — | — | — | **0.5027** | 0.7713 | 0.5513 |

## Track 2 (`hERG_Tier`) Strategy Ablation (Full OOF MCC)

| Strategy | Method | Source | Post-processing | OOF MCC (↑) | Params |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`blend_50_50_cls_tuned`** | Direct 3-class | LGB + CB (50/50) | Nested-CV multipliers | **0.5027** | `m1=0.63, m2=1.28` |
| `cb_cls_tuned` | Direct 3-class | CatBoost | Nested-CV multipliers | 0.4975 | `m1=0.81, m2=1.86` |
| `blend_50_50_reg_nested_tuned` | `hERG_Inhibition` reg | LGB + CB (50/50) | Nested-CV thresholds | 0.4969 | `t1=38.1, t2=43.6` |
| `lgb_reg_nested_tuned` | `hERG_Inhibition` reg | LightGBM | Nested-CV thresholds | 0.4934 | `t1=35.1, t2=43.3` |
| `cb_reg_nested_tuned` | `hERG_Inhibition` reg | CatBoost | Nested-CV thresholds | 0.4926 | `t1=39.7, t2=45.4` |
| `lgb_cls_tuned` | Direct 3-class | LightGBM | Nested-CV multipliers | 0.4908 | `m1=0.75, m2=1.37` |
| `lgb_cls_raw` | Direct 3-class | LightGBM | Raw argmax | 0.4907 | — |
| `blend_cls_raw` | Direct 3-class | LGB + CB (50/50) | Raw argmax | 0.4811 | — |
| `cb_cls_raw` | Direct 3-class | CatBoost | Raw argmax | 0.4788 | — |
| `lgb_reg_fixed_30_70` | `hERG_Inhibition` reg | LightGBM | Fixed `(30, 70)` | 0.4644 | `t1=30.0, t2=70.0` |
| `blend_50_50_reg_fixed_30_70` | `hERG_Inhibition` reg | LGB + CB (50/50) | Fixed `(30, 70)` | 0.4591 | `t1=30.0, t2=70.0` |
| `cb_reg_fixed_30_70` | `hERG_Inhibition` reg | CatBoost | Fixed `(30, 70)` | 0.4527 | `t1=30.0, t2=70.0` |

# Conclusions and conjectures

1. **Strong tabular baseline across both tracks:** Combining Morgan FP + MACCS + RDKit 2D descriptors with L1/MAE GBDTs achieved **0.7531 OOF MA-RAE** on Track 1 and **0.5027 OOF MCC** on Track 2 across all 6,509 compounds on the strict Bemis-Murcko scaffold CV. `PPB_fu` (RAE 0.5923, Spearman 0.7614) and `MDCK-MDR1_Papp` (RAE 0.7311, Spearman 0.6138) benefited most strongly from explicit physicochemical descriptors, whereas `HLM_CLint` (0.8626) and `RPTEC_Cytotoxicity` (0.8267) remain harder on scaffold splits.
2. **LightGBM vs CatBoost complementarity:** LightGBM dominated `PPB_fu` (0.5920 vs 0.6133) and `hERG_Inhibition` (0.5511 vs 0.5628), while CatBoost added genuine diversity on `HLM_CLint`, `MDCK-MDR1_Papp`, and `RPTEC_Cytotoxicity`. Nested-CV per-target blending captured the diversity gains on those three endpoints while assigning `w_lgb=0.99` on `PPB_fu`, improving overall OOF MA-RAE from `0.7547` (LightGBM) / `0.7615` (CatBoost) to **`0.7531`**.
3. **Why direct multiclass + nested-CV calibration beats fixed-threshold regression on `hERG_Tier`:**
   - Fixed `(30, 70)` cutoffs on L1 `hERG_Inhibition` regression performed worst (0.4527–0.4644 MCC) because MAE-trained regressors shrink extreme tail predictions toward the median (~17%), starving Tier 2 (≥70%). Nested-CV threshold tuning recovered **+0.0378 MCC** (`0.4591 → 0.4969`) by lowering `t2` to `~43.6`.
   - Direct 3-class LightGBM (`class_weight="balanced"`) and CatBoost (`auto_class_weights="None"`) initially had mismatched probability scales when blended raw (`0.4811`), but zero-leakage nested-CV class multipliers (`m1=0.63, m2=1.28`) aligned their probabilities and pushed OOF MCC to **`0.5027`** (a +0.0216 gain over raw blend and +0.0120 over best single model).
   - **Trade-off to watch:** Optimizing 3-class MCC aggressively suppresses uncertain Tier 1 predictions (`m1=0.63`, predicting Tier 1 on only 2.0% of test compounds; `macro_f1` drops from 0.6276 to 0.5513). This is mathematically optimal for MCC under label noise in the 30–70% boundary zone, though future work should test ordinal / cumulative-logit losses and ensembling `hERG_Inhibition` regression + multiclass probabilities + GNN/foundation embeddings.
4. **Next-step conjectures:**
   - Per-target HPO (rather than shared hyperparams across all 4 endpoints) could help `MDCK-MDR1_Papp` (n=1,961, higher regularization) vs `RPTEC_Cytotoxicity` (n=5,698).
   - Adding Mordred / 3D conformer descriptors, chiral Morgan radius-3 FPs, or target-encoded scaffold/physicochemical interactions—and blending these GBDT OOF predictions with Chemprop / pretrained molecular transformers—should yield the largest jump on `HLM_CLint` and `RPTEC_Cytotoxicity`.
