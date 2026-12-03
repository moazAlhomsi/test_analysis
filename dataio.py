"""Pure parsing for two-group CSV uploads.

Keeping this module free of Streamlit lets the upload contract be tested
without a running app. The caller owns the user-facing error messages.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_UPLOAD_ROWS = 5_000


@dataclass(frozen=True)
class ParsedGroups:
    """A validated A-minus-B contrast and its source labels."""

    group_a: np.ndarray
    group_b: np.ndarray
    labels: tuple[str, str]
    truncated: bool


def parse_group_frame(
    frame: pd.DataFrame,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> ParsedGroups:
    """Validate a two-column group frame without silently reordering groups.

    The first group label encountered in the file is group A; the second is
    group B. Exactly two non-empty labels are accepted.
    """
    if frame.shape[1] < 2:
        raise ValueError("The file needs a group column and a numeric value column.")
    group_column = "group" if "group" in frame.columns else frame.columns[0]
    value_column = "value" if "value" in frame.columns else frame.columns[1]
    working = frame[[group_column, value_column]].copy()
    working.columns = ["group", "value"]
    working["group"] = working["group"].astype(str).str.strip()
    working["value"] = pd.to_numeric(working["value"], errors="coerce")
    working = working.dropna(subset=["group", "value"])
    working = working.loc[working["group"].str.len() > 0]
    if working.empty:
        raise ValueError("The file contains no non-empty numeric rows.")
    truncated = len(working) > max_rows
    if truncated:
        working = working.head(max_rows)
    labels = list(dict.fromkeys(working["group"].tolist()))
    if len(labels) != 2:
        raise ValueError(
            "The file needs exactly two non-empty groups; "
            f"found {len(labels)}."
        )
    group_names = (str(labels[0]), str(labels[1]))
    group_a = working.loc[working["group"] == group_names[0], "value"].to_numpy()
    group_b = working.loc[working["group"] == group_names[1], "value"].to_numpy()
    if len(group_a) < 3 or len(group_b) < 3:
        raise ValueError("Each uploaded group needs at least three numeric rows.")
    return ParsedGroups(
        group_a=group_a,
        group_b=group_b,
        labels=group_names,
        truncated=truncated,
    )
