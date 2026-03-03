"""General utilities."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def print_results(
    df: pd.DataFrame,
    report_path: Path,
    y_test: pd.Series,
    y_pred: pd.Series,
    report: str,
) -> None:
    """Print model results and summary."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print(df.head())
    print("Classification report saved to ", report_path)
    print("Model accuracy: ", accuracy_score(y_test, y_pred))
    print("Model precision (weighted): ", precision)
    print("Model recall (weighted): ", recall)
    print("Model f1-score (weighted): ", f1)
    print("Model support: ", len(y_test))
    print("Model confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Model classification report:\n", report)
