"""Evaluation and plotting helpers for forecasting classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe_metric(func, *args, **kwargs) -> float | None:
    try:
        return float(func(*args, **kwargs))
    except ValueError:
        return None


def pick_threshold_by_f1(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5

    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best_idx = int(np.nanargmax(f1_values))
    return float(thresholds[best_idx])


def evaluate_split(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict[str, float | None]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": _safe_metric(average_precision_score, y_true, y_prob),
        "roc_auc": _safe_metric(roc_auc_score, y_true, y_prob),
        "brier_score": _safe_metric(brier_score_loss, y_true, y_prob),
        "precision": _safe_metric(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe_metric(f1_score, y_true, y_pred, zero_division=0),
        "positive_rate": float(y_true.mean()) if len(y_true) else None,
        "n_samples": int(len(y_true)),
    }


def plot_calibration(y_val: pd.Series, p_val: np.ndarray, y_test: pd.Series, p_test: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, y_true, y_prob, title in [
        (axes[0], y_val, p_val, "Validation"),
        (axes[1], y_test, p_test, "Test"),
    ]:
        if len(y_true) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_title(title)
            continue
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title(title)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")

    fig.suptitle("Calibration Curves")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _extract_importance(model: Any, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        return vals, feature_names

    if hasattr(model, "get_booster"):
        score = model.get_booster().get_score(importance_type="gain")
        if not score:
            return np.array([]), []
        keys = list(score.keys())
        vals = np.array([float(score[k]) for k in keys], dtype=float)
        names: list[str] = []
        for key in keys:
            if key.startswith("f") and key[1:].isdigit():
                idx = int(key[1:])
                names.append(feature_names[idx] if idx < len(feature_names) else key)
            else:
                names.append(key)
        return vals, names

    return np.array([]), []


def plot_feature_importance(model: Any, feature_names: list[str], out: Path, top_n: int = 25) -> None:
    vals, names = _extract_importance(model, feature_names)
    if len(vals) == 0:
        return

    order = np.argsort(vals)[::-1][:top_n]
    vals_top = vals[order]
    names_top = [names[i] for i in order]

    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(vals_top))[::-1], vals_top, color="#4C72B0")
    plt.yticks(range(len(names_top))[::-1], names_top)
    plt.xlabel("Importance")
    plt.title("Top Feature Importance")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
