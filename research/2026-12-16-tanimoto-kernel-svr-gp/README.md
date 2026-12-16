# 2026-12-16-tanimoto-kernel-svr-gp

## Hypothesis

Kernel methods using a Tanimoto similarity kernel on molecular fingerprints (SVR / Gaussian Process) and regularized linear models (Ridge / Huber) on fingerprints + RDKit 2D descriptors will resist overfitting on noisy, smaller assays (`HLM_CLint`, `RPTEC_Cytotoxicity`) and add low-correlation diversity to tree and GNN ensembles.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold scaffold CV (`data/processed/scaffold_5fold_splits.json`).
- **Features:** Morgan fingerprints (2048 bits) for precomputed Tanimoto kernel `K(x, y)` + standardized RDKit 2D descriptors for linear/RBF kernel baselines.
- **Models:** Precomputed Tanimoto-kernel `SVR` (L1-like epsilon-insensitive loss) and `KernelRidge` / `GaussianProcessRegressor` per endpoint; logistic / SVC multiclass baseline for `hERG_Tier`.
- **Evaluation:** Full OOF per-target `RAE`, Track 1 `MA-RAE`, Track 2 `MCC`, and blend check against GBDT/Chemprop OOF predictions.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and training.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
