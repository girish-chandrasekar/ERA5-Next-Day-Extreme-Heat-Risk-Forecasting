"""LightGBM baseline model wrapper."""

from __future__ import annotations

from lightgbm import LGBMClassifier
import pandas as pd


FEATURES = ["tmax_c", "tmean_c", "dew_mean_c", "wind_mean", "sp_mean", "ssrd_sum", "swvl1_mean"]
TARGET = "next_day_extreme_heat"


def fit_lgbm(train_df: pd.DataFrame) -> LGBMClassifier:
    """Train a LightGBM classifier."""
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
    )
    model.fit(train_df[FEATURES], train_df[TARGET])
    return model
