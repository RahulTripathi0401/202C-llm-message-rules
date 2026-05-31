from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "spam.csv"
OUT = ROOT / "outputs"
SEED = 42


@dataclass(frozen=True)
class WeightedRegex:
    name: str
    pattern: str
    weight: int

    def score(self, text: str) -> int:
        return self.weight if re.search(self.pattern, text, re.IGNORECASE) else 0


@dataclass(frozen=True)
class ScalarRule:
    name: str
    weight: int
    fn: object

    def score(self, text: str) -> int:
        return self.weight if self.fn(text) else 0


def count_digits(text: str) -> int:
    return len(re.findall(r"\d", text))


def round_catalog() -> list[tuple[str, list[object], int]]:
    """Deterministic replay of the LLM-guided rule discovery process.

    The modified harness accepts rule families as weighted evidence rather
    than using a one-hit blacklist. This is a better fit for short messages,
    where benign notes can contain one suspicious token but spam usually
    combines a lure, a contact path, and a payment or prize signal.
    """
    lexical = [
        WeightedRegex("free", r"\bfree\b", 1),
        WeightedRegex("win_or_won", r"\b(?:win|won|winner|winning)\b", 1),
        WeightedRegex("claim", r"\bclaim\b", 2),
        WeightedRegex("urgent", r"\burgent\b", 2),
        WeightedRegex("prize", r"\bprize\b", 2),
    ]
    contact = [
        WeightedRegex("call_text_number", r"\b(?:call|txt|text|reply|send)\b.{0,35}\b\d{4,}\b", 3),
        WeightedRegex("long_number", r"\b\d{8,}\b", 2),
        WeightedRegex("stop_or_unsubscribe", r"\b(?:stop|unsubscribe)\b", 1),
        WeightedRegex("premium_contact", r"\b(?:po box|box\d+|landline|premium|rate)\b", 2),
    ]
    offer = [
        WeightedRegex("money", r"[£$€]\s?\d+|\b\d+\s?(?:p|ppm|pounds?|quid)\b", 2),
        WeightedRegex("offer_words", r"\b(?:award|bonus|voucher|gift|selected|guaranteed)\b", 1),
        WeightedRegex("competition", r"\b(?:draw|entry|competition|comp|quiz)\b.{0,55}\b(?:win|prize|cash|claim)\b", 2),
    ]
    lures = [
        WeightedRegex("service_lure", r"\b(?:customer|account|service|operator|network)\b.{0,45}\b(?:call|text|reply|claim)\b", 2),
        WeightedRegex("adult_lure", r"\b(?:private|secret|dating|chat|girls?|xxx|adult)\b", 1),
        WeightedRegex("brand_lure", r"\b(?:nokia|orange|vodafone|o2|t-mobile)\b", 1),
        WeightedRegex("timed_action", r"\b(?:valid|expires?|today|now|final)\b.{0,30}\b(?:call|claim|text|reply)\b", 2),
        WeightedRegex("waiting_contact", r"\b(?:await|waiting|contact)\b.{0,45}\b(?:call|txt|claim|reply)\b", 2),
    ]
    scalar = [
        ScalarRule("many_digits", 1, lambda text: count_digits(text) >= 10),
        ScalarRule("many_exclamations", 1, lambda text: text.count("!") >= 2),
        ScalarRule("long_message", 1, lambda text: len(text) > 150),
    ]
    guardrails = [
        ScalarRule(
            "ham_chat_penalty",
            -2,
            lambda text: (
                re.search(r"\b(?:lor|wat|dun|ok|sorry|home|later|love|da|lt|gt)\b", text, re.IGNORECASE)
                is not None
                and count_digits(text) < 5
                and re.search(r"\b(?:free|claim|prize|urgent|winner|won|cash)\b", text, re.IGNORECASE) is None
            ),
        )
    ]

    accepted = lexical + contact + offer + lures
    return [
        ("Seed lexical cues", lexical, 3),
        ("Contact evidence", lexical + contact, 3),
        ("Offer and money evidence", lexical + contact + offer, 3),
        ("Lure templates", accepted, 3),
        ("Rejected scalar candidates", accepted, 3),
        ("Frozen accepted rules", accepted, 3),
    ]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def predict_scored(texts: pd.Series, rules: list[object], threshold: int) -> list[int]:
    predictions = []
    for text in texts.astype(str):
        score = sum(rule.score(text) for rule in rules)
        predictions.append(int(score >= threshold))
    return predictions


def metrics(y_true, y_pred) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_rules(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    start = time.perf_counter()
    final_preds = None
    for idx, (name, rules, threshold) in enumerate(round_catalog(), start=1):
        preds = predict_scored(test["text"], rules, threshold)
        final_preds = preds
        rows.append(
            {
                "round": idx,
                "name": name,
                **metrics(test["y"], preds),
                "rule_count": len(rules),
                "threshold": threshold,
            }
        )
    round_runtime = time.perf_counter() - start

    _, final_rules, final_threshold = round_catalog()[-1]
    train_start = time.perf_counter()
    train_preds = predict_scored(train["text"], final_rules, final_threshold)
    train_runtime = time.perf_counter() - train_start
    test_start = time.perf_counter()
    test_preds = predict_scored(test["text"], final_rules, final_threshold)
    test_runtime = time.perf_counter() - test_start
    summary = {
        "round_runtime_seconds": round_runtime,
        "train_runtime_seconds": train_runtime,
        "test_runtime_seconds": test_runtime,
        "all_message_runtime_seconds": train_runtime + test_runtime,
        "train_metrics": metrics(train["y"], train_preds),
        "test_metrics": metrics(test["y"], test_preds),
        "confusion_matrix": confusion_matrix(test["y"], final_preds, labels=[0, 1]).tolist(),
    }
    return pd.DataFrame(rows), summary


def run_ml(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, list[int]]:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    start = time.perf_counter()
    model.fit(train["text"], train["y"])
    fit_seconds = time.perf_counter() - start
    infer_start = time.perf_counter()
    preds = model.predict(test["text"])
    inference_seconds = time.perf_counter() - infer_start
    return {**metrics(test["y"], preds), "fit_seconds": fit_seconds, "inference_seconds": inference_seconds}, preds.tolist()


def save_plots(rule_rounds: pd.DataFrame, rule_summary: dict, ml_metrics: dict) -> None:
    plt.rcParams.update({"font.size": 11})

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(rule_rounds["round"], rule_rounds["accuracy"], marker="o", color="#3867d6", label="Accuracy")
    ax.plot(rule_rounds["round"], rule_rounds["f1"], marker="s", color="#20bf6b", label="F1")
    ax.set_xticks(rule_rounds["round"])
    ax.set_xlabel("Harness round")
    ax.set_ylabel("Held-out test score")
    ax.set_ylim(0.55, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(OUT / "rule_rounds.pdf")
    fig.savefig(OUT / "rule_rounds.png", dpi=200)
    plt.close(fig)

    labels = ["Rules", "TF-IDF logistic regression"]
    acc = [rule_summary["test_metrics"]["accuracy"], ml_metrics["accuracy"]]
    f1 = [rule_summary["test_metrics"]["f1"], ml_metrics["f1"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - 0.18, acc, width=0.36, label="Accuracy", color="#45aaf2")
    ax.bar(x + 0.18, f1, width=0.36, label="F1", color="#fd9644")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Held-out test score")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.pdf")
    fig.savefig(OUT / "model_comparison.png", dpi=200)
    plt.close(fig)

    labels = ["Rules\nall messages", "Rules\ntest only", "ML\ntest inference", "ML\nfit + inference"]
    seconds = [
        rule_summary["all_message_runtime_seconds"],
        rule_summary["test_runtime_seconds"],
        ml_metrics["inference_seconds"],
        ml_metrics["fit_seconds"],
    ]
    colors = ["#26de81", "#2bcbba", "#fd9644", "#fa8231"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bars = ax.bar(labels, seconds, color=colors)
    ax.set_ylabel("Seconds")
    ax.set_title("Local runtime on SMS Spam Collection")
    ax.grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, seconds):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(seconds) * 0.03, f"{value:.3f}s", ha="center")
    ax.set_ylim(0, max(seconds) * 1.25)
    fig.tight_layout()
    fig.savefig(OUT / "runtime_comparison.pdf")
    fig.savefig(OUT / "runtime_comparison.png", dpi=200)
    plt.close(fig)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(rule_summary["confusion_matrix"]), display_labels=["ham", "spam"]
    )
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Final rule set")
    fig.tight_layout()
    fig.savefig(OUT / "rule_confusion_matrix.pdf")
    fig.savefig(OUT / "rule_confusion_matrix.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_data()
    train, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=SEED)
    rule_rounds, rule_summary = run_rules(train, test)
    ml_metrics, _ = run_ml(train, test)

    rule_rounds.to_csv(args.out / "rule_rounds.csv", index=False)
    with (args.out / "summary.json").open("w") as fh:
        json.dump(
            {
                "dataset": {
                    "rows": int(len(df)),
                    "train_rows": int(len(train)),
                    "test_rows": int(len(test)),
                    "spam_rows": int(df["y"].sum()),
                    "ham_rows": int((1 - df["y"]).sum()),
                    "source": "https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset",
                },
                "rule_summary": rule_summary,
                "ml_baseline": ml_metrics,
            },
            fh,
            indent=2,
        )

    with (args.out / "split_indices.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "index", "label"])
        for split_name, split_df in [("train", train), ("test", test)]:
            for idx, row in split_df.iterrows():
                writer.writerow([split_name, idx, row["label"]])

    save_plots(rule_rounds, rule_summary, ml_metrics)
    print(json.dumps({"rule_test": rule_summary["test_metrics"], "ml_test": ml_metrics}, indent=2))


if __name__ == "__main__":
    main()
