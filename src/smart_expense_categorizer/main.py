"""Main application logic."""

import pandas as pd

from smart_expense_categorizer.constants import CLASSIFICATION_REPORT_PATH, PT_FILE_PATH
from smart_expense_categorizer.utils import print_results
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def main() -> None:
    """Run the application."""
    df = pd.read_csv(PT_FILE_PATH)
    X = df.drop(columns=["Category"])
    y = df["Category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # Convert text data to numerical features
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train["Description"])
    X_test_vec = vectorizer.transform(X_test["Description"])
    # Train a logistic regression model
    model = LogisticRegression()
    model.fit(X_train_vec, y_train)
    # Evaluate the model
    y_pred = model.predict(X_test_vec)
    report = classification_report(y_test, y_pred, zero_division=0)
    # Save the classification report
    CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_REPORT_PATH.write_text(report)
    print_results(df, CLASSIFICATION_REPORT_PATH, y_test, y_pred, report)
