"""Print F1-threshold peak width stats for saved models on validation data."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

INPUT_CANDIDATES = [
    Path("data/processed/engineer_daily_features.csv"),
    Path("data/processed/daily_city_features.csv"),
]

TRAIN_START = "2005-01-01"
TRAIN_END = "2021-12-31"
VAL_START = "2022-01-01"
VAL_END = "2023-12-31"

TARGET = "extreme_heat_next_day"
REQUIRED_BASE = {"date", "city", "t2m_max", "next_day_t2m_max"}
LEAKAGE_EXACT = {"next_day_t2m_max", "date", "city"}

MODEL_PATHS = {
    "lightgbm": Path("artifacts/lgbm_classifier.pkl"),
    "xgboost": Path("artifacts/xgb_classifier.pkl"),
}


def load_daily_table() -> pd.DataFrame:
    for path in INPUT_CANDIDATES:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        missing = REQUIRED_BASE - set(df.columns)
        if missing:
            continue
        df["date"] = pd.to_datetime(df["date"])
        return df.copy()
    raise FileNotFoundError(
        "Could not find a valid engineered daily table. "
        f"Tried: {[str(p) for p in INPUT_CANDIDATES]}"
    )


def relabel_with_train_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    train_mask = (df["date"] >= pd.Timestamp(TRAIN_START)) & (df["date"] <= pd.Timestamp(TRAIN_END))
    thresholds = (
        df.loc[train_mask]
        .groupby("city", as_index=False)["t2m_max"]
        .quantile(0.95)
        .rename(columns={"t2m_max": "threshold_t2m_max_p95_train"})
    )

    threshold_map = dict(zip(thresholds["city"], thresholds["threshold_t2m_max_p95_train"]))
    out = df.copy()
    out["threshold_t2m_max_p95_train"] = out["city"].map(threshold_map)
    out[TARGET] = np.where(
        out["next_day_t2m_max"].notna(),
        (out["next_day_t2m_max"] >= out["threshold_t2m_max_p95_train"]).astype(int),
        np.nan,
    )
    return out


def build_validation_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    leakage_cols = set(LEAKAGE_EXACT)
    leakage_cols |= {c for c in df.columns if "threshold" in c.lower()}

    feature_df = df.drop(columns=[c for c in leakage_cols | {TARGET} if c in df.columns], errors="ignore")
    valid_mask = df[TARGET].notna() & feature_df.notna().all(axis=1)

    X = feature_df.loc[valid_mask].copy()
    y = df.loc[valid_mask, TARGET].astype(int).copy()
    date = df.loc[valid_mask, "date"]

    val_mask = (date >= pd.Timestamp(VAL_START)) & (date <= pd.Timestamp(VAL_END))
    X_val = X.loc[val_mask].copy()
    y_val = y.loc[val_mask].copy()
    return X_val, y_val


def _peak_stats(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        raise ValueError("No thresholds from precision_recall_curve (likely single-class target).")

    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best_idx = int(np.nanargmax(f1_values))
    best_f1 = float(f1_values[best_idx])
    best_threshold = float(thresholds[best_idx])

    within_1_mask = f1_values >= (best_f1 * 0.99)
    within_2_mask = f1_values >= (best_f1 * 0.98)

    thr_1 = thresholds[within_1_mask]
    thr_2 = thresholds[within_2_mask]

    def _width(arr: np.ndarray) -> float:
        if arr.size == 0:
            return 0.0
        return float(arr.max() - arr.min())

    return {
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "count_within_1pct": int(within_1_mask.sum()),
        "count_within_2pct": int(within_2_mask.sum()),
        "threshold_width_within_1pct": _width(thr_1),
        "threshold_width_within_2pct": _width(thr_2),
    }


def main() -> None:
    df = load_daily_table()
    labeled = relabel_with_train_thresholds(df)
    X_val, y_val = build_validation_matrix(labeled)

    if len(X_val) == 0:
        raise ValueError("Validation set is empty for the configured split (2022-2023).")

    print(f"Validation rows: {len(X_val)}")
    print(f"Validation positive rate: {float(y_val.mean()):.4f}")

    for model_name, model_path in MODEL_PATHS.items():
        if not model_path.exists():
            print(f"[{model_name}] model file not found: {model_path}")
            continue

        loaded = joblib.load(model_path)
        if isinstance(loaded, dict) and "model" in loaded:
            base_model = loaded["model"]
            y_prob_raw = base_model.predict_proba(X_val)[:, 1]
            calibrator = loaded.get("calibrator")
            if calibrator is not None:
                y_prob = calibrator.predict_proba(y_prob_raw.reshape(-1, 1))[:, 1]
            else:
                y_prob = y_prob_raw
        else:
            y_prob = loaded.predict_proba(X_val)[:, 1]

        stats = _peak_stats(y_val, y_prob)

        print(f"\n[{model_name}]")
        print(f"best_f1: {stats['best_f1']:.6f}")
        print(f"best_threshold: {stats['best_threshold']:.6f}")
        print(f"thresholds within 1% of best F1: {stats['count_within_1pct']}")
        print(f"thresholds within 2% of best F1: {stats['count_within_2pct']}")
        print(f"threshold width (1% band): {stats['threshold_width_within_1pct']:.6f}")
        print(f"threshold width (2% band): {stats['threshold_width_within_2pct']:.6f}")


if __name__ == "__main__":
    main()
