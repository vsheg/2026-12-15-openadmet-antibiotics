# 2026-12-16-chemprop-mae-rdkit2d-chemeleon

## Hypothesis

Switching Chemprop v2 from MSE to L1 (`--loss-function mae`), augmenting message passing with normalized RDKit 2D molecular descriptors (`--molecule-featurizers v1_rdkit_2d_normalized`), and initializing from the pretrained CheMeleon foundation encoder (`--from-foundation CheMeleon`) will reduce `MA-RAE` over the vanilla D-MPNN baseline—especially on lower-N endpoints (`MDCK-MDR1_Papp`, `HLM_CLint`).

## Methodology

- **Validation:** Frozen non-overlapping 5-fold scaffold CV (`--splits-file data/processed/scaffold_5fold_splits.json`).
- **Ablations (on identical folds):**
  1. Vanilla D-MPNN with `--loss-function mae` (isolate loss alignment vs MSE).
  2. Add `--molecule-featurizers v1_rdkit_2d_normalized` (isolate global physchem descriptors).
  3. Add `--from-foundation CheMeleon` (isolate pretrained foundation representation).
- **Evaluation:** Full OOF per-target `RAE`, Track 1 `MA-RAE`, and Track 2 `MCC`.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and ablation runs.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
