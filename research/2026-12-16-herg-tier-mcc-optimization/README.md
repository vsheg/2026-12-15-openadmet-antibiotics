# 2026-12-16-herg-tier-mcc-optimization

## Hypothesis

Optimizing Track 2 directly for 3-class **MCC**—by comparing (a) OOF threshold tuning `(t1, t2)` on regressed `hERG_Inhibition`, (b) direct 3-class classification (`multiclass` Chemprop / GBDT with class weighting or `multiclass-mcc` loss), and (c) ordinal classification (`P(>=30%)`, `P(>=70%)`) with tuned thresholds—will substantially improve `hERG_Tier` MCC over naive `<30` / `≥70` regression cutoffs (`0.4609`).

## Methodology

- **Validation:** Frozen non-overlapping 5-fold scaffold CV (`data/processed/scaffold_5fold_splits.json`); tune decision thresholds strictly via nested / out-of-fold CV to prevent threshold overfitting.
- **Approaches to compare:**
  1. Baseline regression `hERG_Inhibition` + nested-CV optimized thresholds `(t1, t2)` maximizing MCC.
  2. Direct 3-class classifiers (Chemprop `--task-type multiclass`, LightGBM/CatBoost multiclass) with probability multiplier / threshold tuning for MCC.
  3. Ordinal binary classifiers (`y >= 30`, `y >= 70`) + expected-tier / threshold decoding.
  4. Blend of regression + classification probabilities.
- **Evaluation:** Full OOF 3-class `MCC` (primary), plus per-class recall, accuracy, macro-F1, and predicted class balance vs training prior (`67.3% / 16.3% / 16.4%`).

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
