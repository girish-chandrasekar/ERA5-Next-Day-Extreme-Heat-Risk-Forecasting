"""Date-based splitting helpers to avoid leakage."""

from __future__ import annotations

import pandas as pd

TRAIN_END_DATE_DEFAULT = "2023-12-31"
VAL_END_DATE_DEFAULT = "2024-12-31"


def time_split(
    df: pd.DataFrame,
    train_end_date: str = TRAIN_END_DATE_DEFAULT,
    val_end_date: str = VAL_END_DATE_DEFAULT,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return train/val/test boolean masks based on date boundaries.

    Splits:
    - train: date <= train_end_date
    - val: train_end_date < date <= val_end_date
    - test: date > val_end_date
    """
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain a 'date' column for time_split")

    dates = pd.to_datetime(df["date"])
    train_end = pd.Timestamp(train_end_date)
    val_end = pd.Timestamp(val_end_date)
    if val_end <= train_end:
        raise ValueError("val_end_date must be later than train_end_date")

    train_mask = dates <= train_end
    val_mask = (dates > train_end) & (dates <= val_end)
    test_mask = dates > val_end
    return train_mask, val_mask, test_mask
