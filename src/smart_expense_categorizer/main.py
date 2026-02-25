"""Main application logic."""

import pandas as pd

from smart_expense_categorizer.constants import PT_FILE_PATH
from sklearn.model_selection import train_test_split


def main() -> None:
    """Run the application."""
    df = pd.read_csv(PT_FILE_PATH)
    print(df.head())
    X = df.drop(columns=["category"])
    y = df["category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
