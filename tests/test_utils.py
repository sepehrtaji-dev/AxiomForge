import numpy as np
import pandas as pd
import pytest

from utils import extract_boxed, is_finite_number, normalize_text, pick_columns


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"Answer: \\boxed{42}", "42"),
        (r"\\boxed{\\frac{1}{2}}", r"\\frac{1}{2}"),
        (r"First \\boxed{1}, then \\boxed{x+{2}}", "x+{2}"),
        ("No boxed answer here", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_boxed(source, expected):
    assert extract_boxed(source) == expected


@pytest.mark.parametrize("value", [None, np.nan, pd.NA])
def test_normalize_text_converts_missing_values_to_empty_string(value):
    assert normalize_text(value) == ""


def test_normalize_text_strips_whitespace_and_stringifies_values():
    assert normalize_text("  proof  ") == "proof"
    assert normalize_text(123) == "123"


def test_pick_columns_is_case_insensitive():
    frame = pd.DataFrame(columns=["Problem", "SOLUTION"])
    assert pick_columns(frame) == ("Problem", "SOLUTION")


def test_pick_columns_reports_unrecognized_schema():
    with pytest.raises(ValueError, match="Could not infer"):
        pick_columns(pd.DataFrame(columns=["input", "target"]))


@pytest.mark.parametrize(("value", "expected"), [(2, True), (2.5, True), ("3", True), ("nan", False), ("x", False), (None, False)])
def test_is_finite_number(value, expected):
    assert is_finite_number(value) is expected
