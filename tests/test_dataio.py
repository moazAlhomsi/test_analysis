"""Unit tests for the pure two-group upload parser."""
from __future__ import annotations

import pandas as pd
import pytest

import dataio


def test_first_label_is_group_a_and_sign_is_preserved() -> None:
    frame = pd.DataFrame(
        {
            "group": ["malignant"] * 6 + ["benign"] * 6,
            "value": [1, 2, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15],
        }
    )
    parsed = dataio.parse_group_frame(frame)
    assert parsed.labels == ("malignant", "benign")
    assert parsed.group_a.tolist() == [1, 2, 2, 3, 4, 5]
    assert parsed.group_b.tolist() == [10, 11, 12, 13, 14, 15]
    assert parsed.group_a.mean() - parsed.group_b.mean() < 0
    assert parsed.truncated is False


def test_exactly_two_groups_are_required() -> None:
    one = pd.DataFrame({"group": ["only"] * 6, "value": range(6)})
    three = pd.DataFrame(
        {
            "group": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
            "value": range(9),
        }
    )
    with pytest.raises(ValueError, match="exactly two"):
        dataio.parse_group_frame(one)
    with pytest.raises(ValueError, match="exactly two"):
        dataio.parse_group_frame(three)


def test_non_numeric_and_short_groups_are_rejected() -> None:
    frame = pd.DataFrame(
        {
            "group": ["a", "a", "a", "b", "b", "b"],
            "value": ["1", "bad", "3", "4", "5", "6"],
        }
    )
    with pytest.raises(ValueError, match="at least three"):
        dataio.parse_group_frame(frame)


def test_truncation_is_explicit() -> None:
    frame = pd.DataFrame(
        {
            "group": ["a"] * 7 + ["b"] * 7,
            "value": list(range(14)),
        }
    )
    parsed = dataio.parse_group_frame(frame, max_rows=10)
    assert parsed.truncated is True
    assert len(parsed.group_a) + len(parsed.group_b) == 10


def test_missing_columns_are_rejected() -> None:
    frame = pd.DataFrame({"only": [1, 2, 3]})
    with pytest.raises(ValueError, match="group column"):
        dataio.parse_group_frame(frame)
