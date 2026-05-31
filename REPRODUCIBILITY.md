# Reproducibility Notes

## Environment

The project uses `uv` and commits `uv.lock` so the Python environment can be
recreated exactly.

```bash
cd /Users/rahul/code/phd/courses/202C/llm_message_rules
uv sync
```

## Data

The raw dataset is `data/raw/spam.csv`. To download it again from Kaggle:

```bash
mkdir -p data/raw
uv run kaggle datasets download -d uciml/sms-spam-collection-dataset -p data/raw --unzip
```

The experiment uses `random_state=42` and a stratified 80/20 split. The exact
indices used in the current run are stored in `outputs/split_indices.csv`.

## Experiment

Run:

```bash
uv run python src/run_experiments.py
```

The script performs three steps:

1. Load and normalize the Kaggle SMS labels into `ham=0` and `spam=1`.
2. Replay six deterministic harness rounds that add weighted lexical,
   contact-path, offer, money, and lure-template rules.
3. Train a TF-IDF logistic-regression baseline on the same training split and
   evaluate both detectors on the same held-out test split.

The main metrics are written to `outputs/summary.json`. Presentation figures
are regenerated as PDF and PNG files under `outputs/`.
