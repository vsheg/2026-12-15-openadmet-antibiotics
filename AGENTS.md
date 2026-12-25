# openadmet-antibiotics

Modeling repository for the OpenADMET × Phare Bio Antibiotic ADMET Blind Challenge. The challenge spans two tracks—ADME & RPTEC regression and hERG classification—using 6,509 training molecules (`openadmet/pharebio-challenge-train-test`) to predict 2,789 held-out antibiotic-like test compounds.

## Rules

- Use Conventional Commits format (`type: description` or `type(scope): description`, e.g., `feat:`, `fix:`, `exp:`, `docs:`, `refactor:`, `chore:`).
- Keep code and repo structure minimal (inspired by Cookiecutter Data Science 2.0, no unnecessary boilerplate).
- Put shared, reusable code under `src/` (imported as `from src.<module> import ...`); keep all experiment-specific code under its experiment folder in `research/`.
- Changes that improve final metrics by less than `0.01` (`-0.010` MA-RAE or `+0.010` MCC) are noise and must be discarded.
- Use the canonical **7-fold pure-novel Taylor–Butina** CV split (`data/processed/butina_tc35_novel_7fold_splits.json`, loaded via `src.splits.load_butina_splits()`): `N = 824` novel validation molecules (`0%` published in val, `Tc < 0.35`, cluster-disjoint, `~6,391` / `98.2%` train rows per fold, zero outer-val peeking; details in `docs/splits.md`).
- Keep all generated text concise, readable, and easy to scan—especially for readers with ADHD. Prefer plain prose over dense jargon, acronyms, or ciphered metric dumps.

## Experiments

Record every experiment in its own folder under `research/YYYY-MM-DD-experiment-name/` containing:

- `README.md` (following the template below; log every HPO/optimization round as an entry in `# Lab journal`)
- Experiment-specific scripts (e.g., `train.py`, `predict.py`)
- `submission/` folder with the experiment's submission CSVs

```markdown
# YYYY-MM-DD-experiment-name

## Hypothesis

...

## Methodology

...

# Lab journal

- YYYY-MM-DD HH:MM:SS ...

# Metrics

...

# Conclusions and conjectures

...
```

## Submission

Submit two separate **CSV** files, each with exactly **2,789 rows** and no `NaN` or `inf` values.

### 1. ADME & RPTEC Regression (6 columns)

`SMILES,Molecule_Name,HLM_CLint,MDCK-MDR1_Papp,PPB_fu,RPTEC_Cytotoxicity`

- Ranked by **MA-RAE** (macro-averaged relative absolute error across the 4 endpoints, lower is better).
- Submit all values in **linear training units** (never submit `log10`-transformed predictions).
- `HLM_CLint` (µL/min/mg), `MDCK-MDR1_Papp` (10⁻⁶ cm/s), `PPB_fu` (0–1): must be strictly `> 0` (evaluator applies `log10` before scoring).
- `RPTEC_Cytotoxicity` (% cell death): scored on linear scale.

### 2. hERG Classification (3 columns)

`SMILES,Molecule_Name,hERG_Tier`

- `hERG_Tier`: integer class `0` (<30%), `1` (30–70%), `2` (≥70%); scored by **MCC**.
- `hERG_Inhibition` is training-only and not submitted.
