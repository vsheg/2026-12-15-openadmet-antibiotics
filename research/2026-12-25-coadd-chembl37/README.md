# 2026-12-25-coadd-chembl37

## Hypothesis

Our models are stuck at 0.67 regression error and 0.45 hERG classification score on the public leaderboard (our targets are 0.61 and 0.47). Most of the remaining error comes from kidney toxicity and liver clearance on novel antibiotic structures, where our local training data is too small.

Adding public antibiotic toxicity data from CO-ADD and full ADME and toxicity records from ChEMBL-37 should give our pretrained molecular models far better coverage of antibiotic-like chemistry, improving our validation scores by at least 0.01.

## Methodology

1. **Download ChEMBL-37.** Fetch `chembl_37_sqlite.tar.gz` from the EBI FTP server (`https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz`) into `data/external/chembl/`, check its checksum, unpack `chembl_37.db`, and delete the archive. CO-ADD is already included inside ChEMBL-37 under `src_id = 40`, along with its human kidney cell toxicity and red blood cell lysis screens.
2. **Build a leak-free external dataset.** Query `chembl_37.db` for five groups of assays: CO-ADD screens, human kidney and general cell toxicity, liver microsome stability (human, rat, and mouse), cell permeability and plasma protein binding, and hERG channel inhibition. Clean every molecule by stripping salts and neutralizing charges, then drop any compound identical to or within 0.85 Tanimoto similarity of any molecule in `pharebio_train.csv`. Never inspect or filter against the test set.
3. **Pretrain molecular backbones.** Pretrain our graph (CheMeleon), graph-transformer (GraphGPS), and sequence (MoLFormer) encoders from their base weights on this new dataset, then extract predictions and embeddings for all challenge molecules.
4. **Evaluate cleanly against Checkpoint #7.** Plug the new features and backbones into the clean 8-script Checkpoint #7 pipeline (`research/2026-12-22-autoresearch/`) using the canonical 7-fold pure-novel Butina split and fixed ensemble weights—no meta-stacking or extra complexity. Only keep the experiment if it beats Checkpoint #7 by at least 0.01 on final validation metrics (regression MA-RAE of 0.7088 or lower, or hERG MCC of 0.5535 or higher). Run a read-only leakage and submission check before exporting CSVs.

# Lab journal

- 2026-12-25 17:17:00 Created experiment proposal starting from audited Checkpoint #7 (commit `73e6189`).

# Metrics

Baseline to beat (Checkpoint #7, canonical 7-fold pure-novel Butina split):
- **Track 1 (ADME & kidney toxicity MA-RAE):** 0.7188 validation (0.67 public leaderboard; target is 0.61).
- **Track 2 (hERG tier MCC):** 0.5435 validation (0.45 public leaderboard; target is 0.47).

# Conclusions and conjectures

Pending execution once a fast internet connection is available to download ChEMBL-37.
