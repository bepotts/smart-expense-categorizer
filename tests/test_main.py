"""Tests for main module."""

import pytest

from smart_expense_categorizer.main import main


def test_main(capsys: pytest.CaptureFixture[str]) -> None:
    """Test main prints greeting."""
    main()
    captured = capsys.readouterr()
    assert "smart-expense-categorizer" in captured.out
