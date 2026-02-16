"""SHAP utilities for tree-based heat-risk models."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _import_third_party_shap():
    module_dir = Path(__file__).resolve().parent
    original_sys_path = list(sys.path)
    original_shap = sys.modules.get("shap")
    try:
        # Avoid importing this local file as the third-party `shap` package.
        sys.path = [p for p in original_sys_path if Path(p or ".").resolve() != module_dir]
        if original_shap is not None and Path(getattr(original_shap, "__file__", "")).resolve() == Path(__file__).resolve():
            sys.modules.pop("shap", None)
        shap_pkg = importlib.import_module("shap")
        if not hasattr(shap_pkg, "TreeExplainer"):
            raise ImportError("Imported module named `shap` does not expose TreeExplainer.")
        return shap_pkg
    finally:
        sys.path = original_sys_path
        if original_shap is not None:
            sys.modules["shap"] = original_shap


def maybe_plot_shap(model: Any, X_ref: pd.DataFrame, out: Path) -> tuple[bool, str | None]:
    try:
        shap_pkg = _import_third_party_shap()
    except Exception:
        return False, "shap not installed"

    sample = X_ref.sample(n=min(1000, len(X_ref)), random_state=42)
    explainer = shap_pkg.TreeExplainer(model)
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
