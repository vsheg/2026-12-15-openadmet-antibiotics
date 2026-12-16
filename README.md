# openadmet-antibiotics

Modeling repository for the [OpenADMET × Phare Bio Antibiotic ADMET Blind Challenge](https://huggingface.co/datasets/openadmet/pharebio-challenge-train-test), inspired by Cookiecutter Data Science 2.0.

## Structure

```text
├── data/
│   ├── raw/                     # Downloaded Hugging Face CSVs (immutable)
│   └── processed/               # Prepared datasets and CV splits
├── models/                      # Trained model checkpoints and artifacts
├── src/                         # Shared code (`from src.<module> import ...`)
├── research/
│   └── YYYY-MM-DD-experiment/   # Experiment code, README.md, metrics, and submission/
└── pyproject.toml
```

## Usage

```bash
uv sync
uv run python -m src.dataset
uv run python research/2026-12-16-chemprop-baseline/train.py
uv run python research/2026-12-16-chemprop-baseline/predict.py
```
