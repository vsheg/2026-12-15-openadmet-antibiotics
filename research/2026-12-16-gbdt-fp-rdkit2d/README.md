# 2026-12-16-gbdt-fp-rdkit2d

## Hypothesis

Gradient boosted decision trees (LightGBM and CatBoost) trained with L1/MAE loss on Morgan fingerprints + MACCS keys + RDKit 2D physicochemical descriptors will match or outperform the graph-only Chemprop baseline on ADME endpoints dominated by global physchem properties (`PPB_fu`, `MDCK-MDR1_Papp`, `HLM_CLint`) and provide strong orthogonal predictions for ensembling.

## Methodology

- **Validation:** Generate and freeze a non-overlapping 5-fold Bemis-Murcko scaffold CV (`data/processed/scaffold_5fold_splits.json`) to serve as the canonical benchmark split across all experiments.
- **Features:** Morgan count/binary fingerprints (radius 2/3, 2048 bits) + MACCS keys + RDKit 2D physicochemical descriptors (LogP, TPSA, MW, HBD/HBA, rotatable bonds, aromatic rings, QED, charge proxies).
- **Models:** Single-task LightGBM (`objective="regression_l1"`) and CatBoost (`loss_function="MAE"`) per target (`log10` on `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`; linear on `RPTEC_Cytotoxicity`, `hERG_Inhibition`) plus direct 3-class `hERG_Tier` classifiers.
- **Evaluation:** Full OOF `MA-RAE` (Track 1) and OOF 3-class `MCC` (Track 2) on all 6,509 training compounds.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV implementation and training.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
