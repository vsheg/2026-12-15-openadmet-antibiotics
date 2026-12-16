# 2026-12-16-censored-bounded-mae

## Hypothesis

Incorporating the censored measurements from `data/raw/pharebio_train_raw.csv` (+1,628 `HLM_CLint`, +811 `RPTEC_Cytotoxicity`, +664 `PPB_fu`, +360 `MDCK-MDR1_Papp` rows with `<` / `>` modifiers) using Chemprop v2's native `--loss-function bounded-mae` will improve predictions on uncensored held-out test molecules—particularly for `HLM_CLint` where nearly a third of measurements are censored.

## Methodology

- **Data:** Parse `data/raw/pharebio_train_raw.csv` (`*_modifier` columns) into Chemprop bounded-target format (`<val`, `>val`, exact `val`), applying `log10` to strictly positive `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu` bounds.
- **Validation:** Evaluate strictly on the **uncensored** ground-truth rows of the frozen 5-fold scaffold CV (`data/processed/scaffold_5fold_splits.json`) so metrics are directly comparable to uncensored-only models.
- **Model:** Chemprop v2 multitask D-MPNN with `--loss-function bounded-mae` vs identical architecture trained on uncensored rows only with `--loss-function mae`.
- **Evaluation:** Full OOF per-target `RAE` and Track 1 `MA-RAE` on uncensored validation targets.

# Lab journal

- 2026-12-16 11:21:31 Planned experiment; pending frozen 5-fold scaffold CV and censored modifier audit.

# Metrics

Pending run.

# Conclusions and conjectures

Pending run.
