"""Simple model interface for selecting train/predict wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from heat_risk.models.lgbm_model import predict_proba as lgbm_predict_proba
from heat_risk.models.lgbm_model import train_lgbm_classifier
from heat_risk.models.xgb_model import predict_proba as xgb_predict_proba
from heat_risk.models.xgb_model import train_xgb_classifier


TrainFn = Callable[[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict | None], Any]
PredictFn = Callable[[Any, pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class ModelWrapper:
    """Small wrapper to keep model training/prediction interfaces consistent."""

    name: str
    task: str
    train: TrainFn
    predict_proba: PredictFn


def get_model(model_name: str, task: str) -> ModelWrapper:
    """Return a model wrapper by name and task."""
    task_norm = task.strip().lower()
    if task_norm != "classification":
        raise ValueError(f"Unsupported task '{task}'. Only 'classification' is supported.")

    name = model_name.strip().lower()
    if name in {"lgbm", "lightgbm"}:
        return ModelWrapper(
            name="lgbm",
            task="classification",
            train=train_lgbm_classifier,
            predict_proba=lgbm_predict_proba,
        )
    if name in {"xgb", "xgboost"}:
        return ModelWrapper(
            name="xgb",
            task="classification",
            train=train_xgb_classifier,
            predict_proba=xgb_predict_proba,
        )

    raise ValueError(f"Unknown model_name '{model_name}'. Use one of: lgbm, xgb.")


__all__ = ["ModelWrapper", "get_model"]
