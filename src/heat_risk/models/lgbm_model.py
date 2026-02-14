"""LightGBM classifier wrapper with a minimal train/predict interface."""

from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation


def _default_scale_pos_weight(y_train: pd.Series) -> float:
    """Compute a simple class-imbalance ratio."""
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    if pos <= 0:
        return 1.0
    return max(1.0, neg / pos)


def train_lgbm_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict | None = None,
) -> LGBMClassifier:
    """Train a LightGBM classifier with early stopping."""
    default_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "binary",
        "metric": "binary_logloss",
        "is_unbalance": True,
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    if "is_unbalance" not in default_params and "scale_pos_weight" not in default_params:
        default_params["scale_pos_weight"] = _default_scale_pos_weight(y_train)

    early_stopping_rounds = int(default_params.pop("early_stopping_rounds", 50))
    model = LGBMClassifier(**default_params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            log_evaluation(period=0),
        ],
    )
    return model


def predict_proba(model: LGBMClassifier, X: pd.DataFrame) -> pd.Series:
    """Return positive-class probabilities."""
    return pd.Series(model.predict_proba(X)[:, 1], index=X.index)


# Backward-compatible alias used by older training script.
def fit_lgbm(train_df: pd.DataFrame) -> LGBMClassifier:
    """Train using a single dataframe with holdout from tail rows."""
    if "extreme_heat_next_day" not in train_df.columns:
        raise ValueError("Expected target column 'extreme_heat_next_day'")

    n = len(train_df)
    cut = max(1, int(n * 0.8))
    x_train = train_df.iloc[:cut].drop(columns=["extreme_heat_next_day", "city", "date"], errors="ignore")
    y_train = train_df.iloc[:cut]["extreme_heat_next_day"]
    x_val = train_df.iloc[cut:].drop(columns=["extreme_heat_next_day", "city", "date"], errors="ignore")
    y_val = train_df.iloc[cut:]["extreme_heat_next_day"]
    return train_lgbm_classifier(x_train, y_train, x_val, y_val, params=None)
