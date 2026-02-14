"""Evaluation metrics and plotting utilities for classification models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_metric(func, *args, **kwargs) -> float | None:
    """Return metric value or None when undefined."""
    try:
        value = func(*args, **kwargs)
    except ValueError:
        return None
    return float(value)


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute core classification metrics from probabilities."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    y_pred = (y_proba_arr >= threshold).astype(int)

    return {
        "roc_auc": _safe_metric(roc_auc_score, y_true_arr, y_proba_arr),
        "pr_auc": _safe_metric(average_precision_score, y_true_arr, y_proba_arr),
        "brier_score": _safe_metric(brier_score_loss, y_true_arr, y_proba_arr),
        "accuracy": _safe_metric(accuracy_score, y_true_arr, y_pred),
        "precision": _safe_metric(precision_score, y_true_arr, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true_arr, y_pred, zero_division=0),
        "f1": _safe_metric(f1_score, y_true_arr, y_pred, zero_division=0),
    }


def plot_calibration_curve(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
    out_path: str | Path,
) -> None:
    """Save a simple calibration curve plot."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    prob_true, prob_pred = calibration_curve(y_true_arr, y_proba_arr, n_bins=10, strategy="quantile")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(prob_pred, prob_true, marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Calibration curve")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _extract_importance(model: Any, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Extract feature importance for LightGBM/XGBoost-style models."""
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        names = feature_names
        return imp, names

    booster = model.get_booster() if hasattr(model, "get_booster") else None
    if booster is None:
        return np.array([]), []

    score = booster.get_score(importance_type="gain")
    if not score:
        return np.array([]), []

    # XGBoost keys are usually f0, f1, ... map back to provided names.
    keys = list(score.keys())
    values = np.array([float(score[k]) for k in keys], dtype=float)

    mapped_names: list[str] = []
    for k in keys:
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            mapped_names.append(feature_names[idx] if idx < len(feature_names) else k)
        else:
            mapped_names.append(k)

    return values, mapped_names


def plot_feature_importance(
    model: Any,
    feature_names: list[str],
    out_path: str | Path,
    top_n: int = 25,
) -> None:
    """Save a simple top-N feature importance plot."""
    values, names = _extract_importance(model, feature_names)
    if len(values) == 0:
        return

    order = np.argsort(values)[::-1][:top_n]
    values_top = values[order]
    names_top = [names[i] for i in order]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.bar(range(len(values_top)), values_top)
    plt.xticks(range(len(values_top)), names_top, rotation=70, ha="right")
    plt.ylabel("Importance")
    plt.title("Feature importance")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()
