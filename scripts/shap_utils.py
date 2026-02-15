"""SHAP utilities for tree-based heat-risk models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def maybe_plot_shap(model: Any, X_ref: pd.DataFrame, out: Path) -> tuple[bool, str | None]:
    try:
        import shap  # type: ignore
    except ImportError:
        return False, "shap not installed"

    sample = X_ref.sample(n=min(1000, len(X_ref)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[-1])
    else:
        vals = np.asarray(shap_values)
    if vals.ndim != 2:
        return False, "unexpected SHAP output shape"

    mean_abs = np.abs(vals).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:25]
    names = sample.columns.to_numpy()[order]
    vals_sorted = mean_abs[order]

    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(vals_sorted))[::-1], vals_sorted, color="#2E8B57")
    plt.yticks(range(len(names))[::-1], names)
    plt.xlabel("mean(|SHAP value|)")
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return True, None
