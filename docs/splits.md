# Splits & Compound Provenance

Canonical validation split: **7-fold Taylor–Butina (`ECFP4, Tanimoto ≥ 0.35`)** keeping literature-known clusters in training and validating exclusively on novel clusters ([`src/pipelines/splits.py`](../src/pipelines/splits.py) → `data/processed/butina_tc35_novel_7fold_splits.json`).

## 1. Public Availability / Provenance Audit

All `9,298` challenge compounds (`6,509` train + `2,789` blind test) were desalted and neutralized with RDKit, then matched by InChIKey against **ChEMBL 37** (`2.9M` compounds) and **PubChem** (CIDs + source references). Compounds in ChEMBL 37 or with a paper, patent, or drug-database record are marked **Published** (`is_published_lit = True`); vendor-catalog-only or absent compounds are marked **Unstudied** (`False`). Saved to `data/processed/compound_novelty_chembl37_web.csv`.

| Source | Published | Train (`6,509`) | Blind Test (`2,789`) |
|---|:---:|---:|---:|
| ChEMBL 37 | Yes | 3,598 (55.3%) | 671 (24.1%) |
| PubMed / Patents / DrugBank | Yes | 542 (8.3%) | 368 (13.2%) |
| Vendor catalog only (PubChem) | No | 2,125 (32.6%) | 1,576 (56.5%) |
| Not in ChEMBL 37 or PubChem | No | 244 (3.7%) | 174 (6.2%) |
| **Total Published** | **Yes** | **4,140 (63.6%)** | **1,039 (37.3%)** |
| **Total Unstudied** | **No** | **2,369 (36.4%)** | **1,750 (62.7%)** |

*Structure presence only—no external assay labels are used.*

## 2. 7-Fold Taylor–Butina Novel-Cluster Split

- **Clustering:** RDKit Taylor–Butina on 2048-bit ECFP4 at `Tanimoto ≥ 0.35` (`distThresh = 0.65`) → `2,083` clusters across the `6,509` training molecules.
- **Literature rule (`any`, 0% published in val):** Every cluster containing `≥ 1` published molecule (`1,389` clusters, `5,685` molecules) stays in **every training fold** (`fold_id = -1`).
- **Validation folds:** The remaining `694` pure-unstudied clusters (`824` molecules, max cluster size `6`) are L2 load-balanced into **7 cluster-disjoint folds** across total size and all 5 endpoints (`HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, `RPTEC_Cytotoxicity`, `hERG_Tier`).

| Fold | Train | Val | Med `maxTc` (val→train) | `HLM` | `MDCK` | `PPB` | `RPTEC` | `hERG` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6,388 | 121 | 0.329 | 63 | 85 | 90 | 106 | 121 |
| 1 | 6,392 | 117 | 0.337 | 72 | 86 | 90 | 103 | 117 |
| 2 | 6,389 | 120 | 0.335 | 68 | 78 | 91 | 109 | 120 |
| 3 | 6,394 | 115 | 0.333 | 72 | 88 | 90 | 110 | 115 |
| 4 | 6,392 | 117 | 0.338 | 69 | 86 | 91 | 107 | 117 |
| 5 | 6,391 | 118 | 0.335 | 71 | 83 | 90 | 107 | 117 |
| 6 | 6,393 | 116 | 0.338 | 71 | 89 | 91 | 107 | 116 |
| **Total / Pooled** | **~6,391/fold** | **824** | **0.333** (`63.0% < 0.35`) | **486** | **595** | **633** | **749** | **823** |

For comparison, blind test (`2,789`) → train (`6,509`) has median `maxTc = 0.375` (`39.3% < 0.35`).

## Usage

```bash
redun run src/pipelines/splits.py save_butina_splits
```

```python
from src.splits import load_butina_splits

splits = load_butina_splits()  # loads data/processed/butina_tc35_novel_7fold_splits.json
for k in range(splits["meta"]["n_folds"]):
    tr_idx = splits["folds"][str(k)]["train_idx"]
    va_idx = splits["folds"][str(k)]["val_idx"]
```
