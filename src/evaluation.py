from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def evaluate_model(model_name, model, X_test, y_test, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(X_test)

    report_dict = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_precision": report_dict["macro avg"]["precision"],
        "macro_recall": report_dict["macro avg"]["recall"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_precision": report_dict["weighted avg"]["precision"],
        "weighted_recall": report_dict["weighted avg"]["recall"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
    }

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    with open(output_dir / f"{model_name}_classification_report.txt", "w", encoding="utf-8") as file:
        file.write(report)

    labels = sorted(set(y_test))

    cm = confusion_matrix(y_test, predictions, labels=labels)

    plt.figure(figsize=(14, 11))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
    )
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=200)
    plt.close()

    return result
