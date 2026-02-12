"""XGBoost baseline model wrapper."""

from __future__ import annotations

import pandas as pd
from xgboost import XGBClassifier


FEATURES = ["tmax_c", "tmean_c", "dew_mean_c", "wind_mean", "sp_mean", "ssrd_sum", "swvl1_mean"]
TARGET = "next_day_extreme_heat"


def fit_xgb(train_df: pd.DataFrame) -> XGBClassifier:
    """Train an XGBoost classifier."""
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(train_df[FEATURES], train_df[TARGET])
    return model
