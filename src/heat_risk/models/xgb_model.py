"""XGBoost classifier wrapper with a minimal train/predict interface."""

from __future__ import annotations

import pandas as pd
from xgboost import XGBClassifier


def _default_scale_pos_weight(y_train: pd.Series) -> float:
    """Compute a simple class-imbalance ratio."""
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    if pos <= 0:
        return 1.0
    return max(1.0, neg / pos)


def train_xgb_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict | None = None,
) -> XGBClassifier:
    """Train an XGBoost classifier with early stopping."""
    default_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    if "scale_pos_weight" not in default_params:
        default_params["scale_pos_weight"] = _default_scale_pos_weight(y_train)

    early_stopping_rounds = int(default_params.pop("early_stopping_rounds", 50))
    if early_stopping_rounds > 0:
        # XGBoost >=3 expects this in constructor, not fit(...).
        default_params["early_stopping_rounds"] = early_stopping_rounds
    model = XGBClassifier(**default_params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def predict_proba(model: XGBClassifier, X: pd.DataFrame) -> pd.Series:
    """Return positive-class probabilities."""
    return pd.Series(model.predict_proba(X)[:, 1], index=X.index)


# Backward-compatible alias used by older training script.
def fit_xgb(train_df: pd.DataFrame) -> XGBClassifier:
    """Train using a single dataframe with holdout from tail rows."""
    if "extreme_heat_next_day" not in train_df.columns:
        raise ValueError("Expected target column 'extreme_heat_next_day'")

    n = len(train_df)
    cut = max(1, int(n * 0.8))
    x_train = train_df.iloc[:cut].drop(columns=["extreme_heat_next_day", "city", "date"], errors="ignore")
    y_train = train_df.iloc[:cut]["extreme_heat_next_day"]
    x_val = train_df.iloc[cut:].drop(columns=["extreme_heat_next_day", "city", "date"], errors="ignore")
    y_val = train_df.iloc[cut:]["extreme_heat_next_day"]
    return train_xgb_classifier(x_train, y_train, x_val, y_val, params=None)
