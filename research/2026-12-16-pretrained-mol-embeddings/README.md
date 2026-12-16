# 2026-12-16-pretrained-mol-embeddings

## Hypothesis

Frozen (and/or fine-tuned) embeddings from pretrained molecular foundation models (e.g., MoLFormer / ChemBERTa-2 / Uni-Mol) capture broader chemical-space priors from millions of unlabeled molecules, improving scaffold-extrapolation performance on sparse endpoints (`MDCK-MDR1_Papp`, `HLM_CLint`) and adding strong ensemble diversity.

## Methodology

- **Validation:** Frozen non-overlapping 5-fold scaffold CV (`data/processed/scaffold_5fold_splits.json`).
- **Representations:** Extract and cache fixed molecular embeddings from pretrained Hugging Face molecular encoders (`ibm/MoLFormer-XL-both-10pct`, `DeepChem/ChemBERTa-77M-MTR`, or 3D Uni-Mol) for train and test SMILES.
- **Downstream heads:** Evaluate lightweight Ridge/Huber, MLP (L1 loss), and CatBoost/LightGBM heads trained on embeddings alone and concatenated with RDKit 2D descriptors.
- **Evaluation:** Full OOF per-target `RAE`, Track 1 `MA-RAE`, and Track 2 `MCC`.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and embedding extraction.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
