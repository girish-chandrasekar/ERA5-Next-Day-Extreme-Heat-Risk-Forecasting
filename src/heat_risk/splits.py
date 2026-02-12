"""Train/test splitting helpers."""

from __future__ import annotations

import pandas as pd


def time_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data by date order to avoid leakage."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")

    ordered = df.sort_values("date").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_fraction))
    cut = max(1, min(cut, len(ordered) - 1))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
