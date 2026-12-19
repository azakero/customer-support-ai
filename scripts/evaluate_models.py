"""Evaluate the trained intent, sentiment, and priority models.

Usage (from the project root):

    uv run python -m scripts.evaluate_models
    uv run python -m scripts.evaluate_models --tasks intent sentiment
    uv run python -m scripts.evaluate_models --no-plots

Writes:
    reports/evaluation.json          full metrics for every task/model
    reports/evaluation.md            human-readable summary
    reports/confusion_<task>_<model>.png
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from app.ai.intent.utils import preprocess_for_intent
from app.ai.priority.utils import preprocess_for_priority
from app.ai.sentiment.utils import preprocess_for_sentiment

BASE_DIR = Path(__file__).resolve().parents[1]

TASKS = {
    "intent": {
        "data": BASE_DIR / "datasets" / "raw" / "banking77_test.csv",
        "text_column": "text",
        "label_column": "label_text",
        "preprocess": preprocess_for_intent,
        "model_dir": BASE_DIR / "models" / "intent",
        "models": {
            "svc": ("intent_classifier_svc.joblib", "tfidf_vectorizer_svc.joblib"),
            "logistic": (
                "intent_classifier_logistic.joblib",
                "tfidf_vectorizer_logistic.joblib",
            ),
        },
        "labels": None,
        "target_names": None,
        "plot": False,
    },
    "sentiment": {
        "data": BASE_DIR / "datasets" / "raw" / "sentiment_test.csv",
        "text_column": "text",
        "label_column": "label",
        "preprocess": preprocess_for_sentiment,
        "model_dir": BASE_DIR / "models" / "sentiment",
        "models": {
            "svc": ("sentiment_classifier_svc.joblib", "tfidf_vectorizer_svc.joblib"),
            "logistic": (
                "sentiment_classifier_logistic.joblib",
                "tfidf_vectorizer_logistic.joblib",
            ),
        },
        "labels": [0, 1, 2],
        "target_names": ["negative", "neutral", "positive"],
        "plot": True,
    },
    "priority": {
        "data": BASE_DIR / "datasets" / "processed" / "priority_test.csv",
        "text_column": "text",
        "label_column": "priority",
        "preprocess": preprocess_for_priority,
        "model_dir": BASE_DIR / "models" / "priority",
        "models": {
            "svc": ("priority_classifier_svc.joblib", "tfidf_vectorizer_svc.joblib"),
            "logistic": (
                "priority_classifier_logistic.joblib",
                "tfidf_vectorizer_logistic.joblib",
            ),
        },
        "labels": ["low", "medium", "high"],
        "target_names": ["low", "medium", "high"],
        "plot": True,
    },
}


def evaluate_model(task: str, model_name: str, config: dict, output_dir: Path, make_plots: bool) -> dict:
    """Score one saved model on its test split and return a metrics dict.

    Example return (intent svc): ``{"task": "intent", "model": "svc",
    "n_samples": 3076, "accuracy": 0.8683, "macro_f1": 0.8684,
    "weighted_f1": 0.8684, "per_class": {...}, "confusion_matrix": [[...]],
    "top_confusions": [...], "confidence": {...}}``. Also saves a confusion
    matrix PNG when ``make_plots`` is true and the task enables plots.
    """
    model_file, vectorizer_file = config["models"][model_name]

    model = joblib.load(config["model_dir"] / model_file)
    vectorizer = joblib.load(config["model_dir"] / vectorizer_file)

    df = pd.read_csv(config["data"])
    processed = df[config["text_column"]].astype(str).apply(config["preprocess"])

    X = vectorizer.transform(processed)
    y_true = df[config["label_column"]].to_numpy()
    y_pred = model.predict(X)

    labels = config["labels"] or sorted(pd.unique(y_true).tolist())
    target_names = config["target_names"]
    display_labels = [str(label) for label in (target_names or labels)]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "task": task,
        "model": model_name,
        "n_samples": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": report,
        "labels": [str(label) for label in labels],
        "display_labels": display_labels,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions(cm, display_labels),
        "confidence": confidence_metrics(model, X, y_true, y_pred),
    }

    if make_plots and config["plot"]:
        plot_confusion_matrix(
            cm=cm,
            display_labels=display_labels,
            title=f"{task.title()} — {model_name.upper()}",
            output_path=output_dir / f"confusion_{task}_{model_name}.png",
        )

    return metrics


def top_confusions(cm: np.ndarray, labels: list, limit: int = 10) -> list[dict]:
    """Return the largest off-diagonal confusion pairs from a confusion matrix.

    Example: ``[{"true": "verify_my_identity", "predicted":
    "why_verify_identity", "count": 12}, ...]`` sorted by count descending.
    """
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)

    ranked = []
    for i, j in zip(*np.unravel_index(np.argsort(off_diagonal, axis=None)[::-1], cm.shape)):
        count = int(off_diagonal[i, j])
        if count == 0:
            break
        ranked.append(
            {
                "true": str(labels[i]),
                "predicted": str(labels[j]),
                "count": count,
            }
        )
        if len(ranked) == limit:
            break

    return ranked


def confidence_metrics(model, X, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Measure coverage/accuracy at confidence thresholds for calibrated models."""
    if not hasattr(model, "predict_proba"):
        return {}

    probabilities = model.predict_proba(X)
    confidence = probabilities.max(axis=1)
    correct = y_pred == y_true

    thresholds = {}
    for threshold in (0.5, 0.7, 0.9):
        mask = confidence >= threshold
        thresholds[str(threshold)] = {
            "n_samples": int(mask.sum()),
            "coverage": float(mask.mean()),
            "accuracy": float(correct[mask].mean()) if mask.any() else None,
        }

    return {
        "mean_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(confidence[~correct].mean()) if (~correct).any() else None,
        "thresholds": thresholds,
    }


def plot_confusion_matrix(cm: np.ndarray, display_labels: list[str], title: str, output_path: Path) -> None:
    """Save a confusion matrix heatmap image to ``output_path``.

    Example: writes ``reports/confusion_sentiment_svc.png`` and prints
    ``saved reports/confusion_sentiment_svc.png``.
    """
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    figure, axes = plt.subplots(figsize=(6, 5))
    display.plot(ax=axes, cmap="Blues", colorbar=False, values_format="d")
    axes.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"  saved {output_path.relative_to(BASE_DIR)}")


def build_markdown(results: list[dict], generated_at: str) -> str:
    """Render the evaluation results as the Markdown text written to ``reports/evaluation.md``.

    Example output starts with ``# Model Evaluation`` followed by a summary
    table (task, model, samples, accuracy, macro F1, weighted F1) and per-model
    sections with confidence thresholds and confusions / per-class metrics.
    """
    lines = [
        "# Model Evaluation",
        "",
        f"_Generated {generated_at}_",
        "",
        "## Summary",
        "",
        "| Task | Model | Samples | Accuracy | Macro F1 | Weighted F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for result in results:
        lines.append(
            "| {task} | {model} | {n} | {accuracy:.4f} | {macro:.4f} | {weighted:.4f} |".format(
                task=result["task"],
                model=result["model"],
                n=result["n_samples"],
                accuracy=result["accuracy"],
                macro=result["macro_f1"],
                weighted=result["weighted_f1"],
            )
        )

    for result in results:
        task = result["task"]
        model = result["model"]

        lines += [
            "",
            f"## {task.title()} — {model.upper()}",
            "",
            f"- Accuracy: **{result['accuracy']:.4f}**",
            f"- Macro F1: **{result['macro_f1']:.4f}**",
            f"- Weighted F1: **{result['weighted_f1']:.4f}**",
        ]

        confidence = result.get("confidence") or {}
        if confidence:
            lines += [
                "",
                "### Confidence",
                "",
                f"- Mean confidence: {confidence['mean_confidence']:.4f}",
                f"- Mean confidence (correct): {confidence['mean_confidence_correct']:.4f}",
                f"- Mean confidence (incorrect): {confidence['mean_confidence_incorrect']:.4f}",
                "",
                "| Threshold | Coverage | Accuracy |",
                "| ---: | ---: | ---: |",
            ]
            for threshold, values in confidence["thresholds"].items():
                accuracy = "n/a" if values["accuracy"] is None else f"{values['accuracy']:.4f}"
                lines.append(
                    f"| {threshold} | {values['coverage']:.2%} | {accuracy} |"
                )

        if task in {"sentiment", "priority"}:
            lines += [
                "",
                "### Per-class metrics",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for label in result["display_labels"]:
                class_metrics = result["per_class"].get(label, {})
                lines.append(
                    "| {label} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {support} |".format(
                        label=label,
                        precision=class_metrics.get("precision", 0.0),
                        recall=class_metrics.get("recall", 0.0),
                        f1=class_metrics.get("f1-score", 0.0),
                        support=int(class_metrics.get("support", 0)),
                    )
                )
        else:
            lines += [
                "",
                "### Most frequent confusions",
                "",
                "| True label | Predicted label | Count |",
                "| --- | --- | ---: |",
            ]
            for confusion in result["top_confusions"]:
                lines.append(
                    f"| {confusion['true']} | {confusion['predicted']} | {confusion['count']} |"
                )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Evaluate the requested tasks and write JSON + Markdown reports.

    Example console summary: ``intent  svc  0.8683  0.8684  0.8684`` and
    ``Wrote reports/evaluation.json`` / ``Wrote reports/evaluation.md``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(TASKS),
        default=sorted(TASKS),
        help="Tasks to evaluate (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "reports",
        help="Directory for JSON/Markdown/plot outputs.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip confusion-matrix images.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    results = []
    for task in args.tasks:
        config = TASKS[task]
        print(f"\nEvaluating {task}...")

        for model_name in config["models"]:
            print(f"  {model_name}...")
            results.append(
                evaluate_model(
                    task=task,
                    model_name=model_name,
                    config=config,
                    output_dir=args.output_dir,
                    make_plots=not args.no_plots,
                )
            )

    (args.output_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (args.output_dir / "evaluation.md").write_text(
        build_markdown(results, generated_at),
        encoding="utf-8",
    )

    print(f"\nWrote {args.output_dir / 'evaluation.json'}")
    print(f"Wrote {args.output_dir / 'evaluation.md'}")

    print("\nSummary")
    print("-" * 72)
    print(f"{'task':<12}{'model':<10}{'accuracy':>10}{'macro_f1':>12}{'weighted_f1':>14}")
    for result in results:
        print(
            f"{result['task']:<12}{result['model']:<10}"
            f"{result['accuracy']:>10.4f}{result['macro_f1']:>12.4f}"
            f"{result['weighted_f1']:>14.4f}"
        )


if __name__ == "__main__":
    main()
