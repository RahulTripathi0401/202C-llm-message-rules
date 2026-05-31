# LLM-Guided Message Rules

This project repeats the 239AS rule-discovery idea on a different Kaggle
dataset: the SMS Spam Collection. The task is binary spam detection from short
message text. The harness replays an LLM-guided rule discovery process with a
deterministic, weighted rule engine, then compares the final rule set against a
traditional TF-IDF logistic-regression baseline on the same stratified 80/20
train/test split.

## Dataset

The dataset comes from Kaggle:

https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

It contains 5,572 SMS messages: 4,825 ham messages and 747 spam messages.

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

If the dataset is missing, download it through the Kaggle CLI installed in the
project environment:

```bash
mkdir -p data/raw
uv run kaggle datasets download -d uciml/sms-spam-collection-dataset -p data/raw --unzip
```

This requires Kaggle credentials in the normal Kaggle CLI location.

## Run Experiments

```bash
uv run python src/run_experiments.py
```

The script writes all outputs under `outputs/`:

- `summary.json`: dataset counts, final rule metrics, ML baseline metrics, and runtime.
- `rule_rounds.csv`: held-out test metrics after each accepted harness round.
- `split_indices.csv`: exact train/test split indices for reproducibility.
- `rule_rounds.pdf`: score over harness rounds.
- `model_comparison.pdf`: final rule set versus TF-IDF logistic regression.
- `rule_confusion_matrix.pdf`: final rule-set confusion matrix.

## Current Results

On the held-out 20% test split, the final deterministic rule set reaches
98.03% accuracy, 100.00% precision, 85.23% recall, and 0.9203 F1. The
TF-IDF logistic-regression baseline reaches 98.92% accuracy, 97.90% precision,
93.96% recall, and 0.9589 F1. The rule set is less complete, but it makes no
false-positive spam claims on this split and remains inspectable rule by rule.
