"""Train a classification model for next-day extreme heat risk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from heat_risk.evaluate import (
    classification_metrics,
    plot_calibration_curve,
    plot_feature_importance,
)
from heat_risk.models import get_model
from heat_risk.splits import TRAIN_END_DATE_DEFAULT, VAL_END_DATE_DEFAULT, time_split


TARGET = "extreme_heat_next_day"
LEAKAGE_COLUMNS = {"next_day_t2m_max"}
DATA_PATH = Path("data/processed/daily_city_table.parquet")
TRAIN_END_DATE = TRAIN_END_DATE_DEFAULT
VAL_END_DATE = VAL_END_DATE_DEFAULT
OUT_DIR = Path(".")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (model selection only)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lgbm", "xgb"], default="lgbm")
    return parser.parse_args()


def _prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build model matrix and target while excluding leakage columns."""
    if TARGET not in df.columns:
        raise ValueError(f"Required target column missing: {TARGET}")

    y = df[TARGET].astype(int)

    drop_cols = {TARGET, "date"}
    drop_cols |= LEAKAGE_COLUMNS
    drop_cols |= {c for c in df.columns if "threshold" in c.lower()}

    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    X = pd.get_dummies(X, columns=["city"], drop_first=False)
    return X, y


def _pos_rate(y: pd.Series) -> float:
    """Return positive class rate for binary target series."""
    if len(y) == 0:
        return 0.0
    return float(y.mean())


def _resolve_split_dates(df: pd.DataFrame) -> tuple[str, str]:
    """Return split dates that guarantee non-empty train/val/test masks.

    Uses configured default dates first. If they yield empty splits, fallback to:
    - train: up to year[-3]
    - val: year[-2]
    - test: year[-1]
    """
    train_mask, val_mask, test_mask = time_split(
        df,
        train_end_date=TRAIN_END_DATE,
        val_end_date=VAL_END_DATE,
    )
    if train_mask.sum() > 0 and val_mask.sum() > 0 and test_mask.sum() > 0:
        return TRAIN_END_DATE, VAL_END_DATE

    years = sorted(pd.to_datetime(df["date"]).dt.year.unique())
    if len(years) < 3:
        raise ValueError(
            "Need at least 3 distinct years for train/val/test split. "
            f"Found years: {years}"
        )

    train_end_year = int(years[-3])
    val_end_year = int(years[-2])
    return f"{train_end_year}-12-31", f"{val_end_year}-12-31"


def main() -> None:
    """Train selected model, evaluate, and save artifacts."""
    args = parse_args()

    df = pd.read_parquet(DATA_PATH)
    X, y = _prepare_features(df)

    train_end_date, val_end_date = _resolve_split_dates(df)
    train_mask, val_mask, test_mask = time_split(
        df,
        train_end_date=train_end_date,
        val_end_date=val_end_date,
    )

    if train_end_date != TRAIN_END_DATE or val_end_date != VAL_END_DATE:
        print(
            "Adjusted split dates to match available data: "
            f"train_end_date={train_end_date}, val_end_date={val_end_date}"
        )

    if train_mask.sum() == 0 or val_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError("One or more time splits are empty. Adjust split dates or input data range.")

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    rates = {
        "train": _pos_rate(y_train),
        "val": _pos_rate(y_val),
        "test": _pos_rate(y_test),
    }
    print(
        "Positive class rate (extreme_heat_next_day): "
        + ", ".join([f"{k}={v:.3f}" for k, v in rates.items()])
    )
    if any(v <= 0.02 or v >= 0.98 for v in rates.values()):
        print(
            "Warning: class imbalance is extreme in at least one split. "
            "Model calibration and threshold choice may be unstable."
        )

    model_wrapper = get_model(args.model, task="classification")
    model = model_wrapper.train(X_train, y_train, X_val, y_val, params=None)

    y_prob_test = model_wrapper.predict_proba(model, X_test)
    metrics = classification_metrics(y_test, y_prob_test)

    out_root = OUT_DIR
    artifacts_dir = out_root / "artifacts"
    figures_dir = out_root / "reports" / "figures"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / f"{args.model}_classifier.pkl"
    metrics_path = artifacts_dir / "metrics.json"
    calibration_path = figures_dir / f"calibration_{args.model}.png"
    fi_path = figures_dir / f"fi_{args.model}.png"

    joblib.dump(model, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_calibration_curve(y_test, y_prob_test, calibration_path)
    plot_feature_importance(model, list(X.columns), fi_path, top_n=25)

    print(f"Saved model -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved calibration plot -> {calibration_path}")
    print(f"Saved feature importance plot -> {fi_path}")


if __name__ == "__main__":
    main()
