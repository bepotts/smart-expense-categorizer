"""Project constants and paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PT_FILE_PATH = PROJECT_ROOT / "data" / "personal-finance" / "personal_transactions.csv"
CLASSIFICATION_REPORT_PATH = PROJECT_ROOT / "output" / "classification_report.txt"
