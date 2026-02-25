"""Train LightGBM and XGBoost for next-day extreme heat forecasting."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = Path(tempfile.gettempdir()) / "matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import joblib

try:
    from models import (
        evaluate_split,
        pick_threshold_by_f1,
        pick_threshold_by_target_recall,
        plot_calibration,
        plot_feature_importance,
    )
    from shap import maybe_plot_shap
except ImportError:
    from modeling.models import (  # type: ignore
        evaluate_split,
        pick_threshold_by_f1,
        pick_threshold_by_target_recall,
        plot_calibration,
        plot_feature_importance,
    )
    from modeling.shap import maybe_plot_shap  # type: ignore

INPUT_CANDIDATES = [
    Path("data/processed/engineer_daily_features.csv"),
    Path("data/processed/daily_city_features.csv"),
]

TRAIN_START = "2005-01-01"
TRAIN_END = "2021-12-31"
VAL_START = "2022-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2025-12-31"

TARGET = "extreme_heat_next_day"
LEAKAGE_EXACT = {"next_day_t2m_max", "date"}
REQUIRED_BASE = {"date", "city", "t2m_max", "next_day_t2m_max"}

ARTIFACTS_DIR = Path("artifacts")
FIGURES_DIR = Path("reports/figures")

LGBM_MODEL_PATH = ARTIFACTS_DIR / "lgbm_classifier.pkl"
XGB_MODEL_PATH = ARTIFACTS_DIR / "xgb_classifier.pkl"
THRESHOLDS_PATH = ARTIFACTS_DIR / "thresholds.csv"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

CAL_LGBM_PATH = FIGURES_DIR / "calibration_lgbm.png"
CAL_XGB_PATH = FIGURES_DIR / "calibration_xgb.png"
FI_LGBM_PATH = FIGURES_DIR / "fi_lgbm.png"
FI_XGB_PATH = FIGURES_DIR / "fi_xgb.png"
SHAP_LGBM_PATH = FIGURES_DIR / "shap_lgbm.png"
SHAP_XGB_PATH = FIGURES_DIR / "shap_xgb.png"


def _to_native(value: Any) -> Any:
    if isinstance(value, (np.integer, np.int64)):
        return int(value)
    if isinstance(value, (np.floating, np.float64)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {k: _to_native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_native(v) for v in value]
    return value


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
        "Expected one of: "
        + ", ".join(str(p) for p in INPUT_CANDIDATES)
    )


def relabel_with_train_thresholds(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask = (df["date"] >= pd.Timestamp(TRAIN_START)) & (df["date"] <= pd.Timestamp(TRAIN_END))
    thresholds = (
        df.loc[train_mask]
        .groupby("city", as_index=False)["t2m_max"]
        .quantile(0.95)
        .rename(columns={"t2m_max": "threshold_t2m_max_p95_train"})
    )

    threshold_map = dict(zip(thresholds["city"], thresholds["threshold_t2m_max_p95_train"]))
    missing = sorted(set(df["city"]) - set(threshold_map))
    if missing:
        raise ValueError(f"Missing train thresholds for city/cities: {missing}")

    out = df.copy()
    out["threshold_t2m_max_p95_train"] = out["city"].map(threshold_map)
    condition = out["next_day_t2m_max"] >= out["threshold_t2m_max_p95_train"]
    out[TARGET] = np.where(out["next_day_t2m_max"].notna(), condition.astype(int), np.nan)
    return out, thresholds


def build_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    leakage_cols = set(LEAKAGE_EXACT)
    leakage_cols |= {c for c in df.columns if "threshold" in c.lower()}
    # Keep city out of model features; only use it for thresholding/metadata.
    leakage_cols.add("city")

    drop_cols = {TARGET}
    drop_cols |= leakage_cols
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    y = df[TARGET]
    valid_mask = y.notna() & feature_df.notna().all(axis=1)

    X = feature_df.loc[valid_mask].copy()
    y = y.loc[valid_mask].astype(int).copy()
    meta = df.loc[valid_mask, ["date", "city"]].copy()
    return X, y, meta


def split_by_time(meta: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    date = meta["date"]
    train_mask = (date >= pd.Timestamp(TRAIN_START)) & (date <= pd.Timestamp(TRAIN_END))
    val_mask = (date >= pd.Timestamp(VAL_START)) & (date <= pd.Timestamp(VAL_END))
    test_mask = (date >= pd.Timestamp(TEST_START)) & (date <= pd.Timestamp(TEST_END))
    return train_mask, val_mask, test_mask


def compute_scale_pos_weight(y: pd.Series) -> float:
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos == 0:
        raise ValueError("No positive samples in training split.")
    return neg / pos


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    scale_pos_weight: float,
):
    try:
        from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    except ImportError as exc:  # pragma: no cover - runtime dependency check
        raise ImportError("Missing dependency: lightgbm") from exc

    model = LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=42,
        scale_pos_weight=scale_pos_weight,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            early_stopping(stopping_rounds=300, verbose=False),
            log_evaluation(period=0),
        ],
    )
    return model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    scale_pos_weight: float,
):
    try:
        from xgboost import XGBClassifier, callback
    except ImportError as exc:  # pragma: no cover - runtime dependency check
        raise ImportError("Missing dependency: xgboost") from exc

    model = XGBClassifier(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=2,
        gamma=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        callbacks=[callback.EarlyStopping(rounds=200, save_best=True)],
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def run_model(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_path: Path,
    calibration_path: Path,
    fi_path: Path,
    shap_path: Path,
    threshold_mode: str = "f1",
    target_recall: float = 0.5,
    calibrate_sigmoid: bool = False,
) -> dict[str, Any]:
    p_val_raw = model.predict_proba(X_val)[:, 1]
    p_test_raw = model.predict_proba(X_test)[:, 1]

    predictor_to_save: Any = model
    calibrated = False
    calibration_note: str | None = None
    p_val = p_val_raw
    p_test = p_test_raw

    if calibrate_sigmoid:
        try:
            calibrator = LogisticRegression(solver="lbfgs")
            calibrator.fit(p_val_raw.reshape(-1, 1), y_val)
            p_val = calibrator.predict_proba(p_val_raw.reshape(-1, 1))[:, 1]
            p_test = calibrator.predict_proba(p_test_raw.reshape(-1, 1))[:, 1]
            predictor_to_save = {"model": model, "calibrator": calibrator, "method": "platt_sigmoid"}
            calibrated = True
        except ValueError as exc:
            calibration_note = f"sigmoid calibration skipped: {exc}"

    if threshold_mode == "target_recall":
        chosen_threshold = pick_threshold_by_target_recall(y_val, p_val, target_recall=target_recall)
    else:
        chosen_threshold = pick_threshold_by_f1(y_val, p_val)
    metrics_val = evaluate_split(y_val, p_val, chosen_threshold)
    metrics_test = evaluate_split(y_test, p_test, chosen_threshold)

    joblib.dump(predictor_to_save, model_path)
    plot_calibration(y_val, p_val, y_test, p_test, calibration_path)
    plot_feature_importance(model, list(X_train.columns), fi_path)
    shap_ok, shap_msg = maybe_plot_shap(model, X_train, shap_path)

    best_iteration = int(getattr(model, "best_iteration_", -1))
    if name == "xgboost":
        try:
            best_iteration = int(model.get_booster().best_iteration)
        except Exception:
            pass

    return {
        "model_path": str(model_path),
        "calibration_plot": str(calibration_path),
        "feature_importance_plot": str(fi_path),
        "shap_plot": str(shap_path) if shap_ok else None,
        "shap_note": None if shap_ok else shap_msg,
        "decision_threshold": chosen_threshold,
        "threshold_mode": threshold_mode,
        "val_metrics": metrics_val,
        "test_metrics": metrics_test,
        "best_iteration": best_iteration,
        "model_name": name,
        "is_calibrated": calibrated,
        "calibration_note": calibration_note,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_daily_table()
    labeled_df, thresholds = relabel_with_train_thresholds(raw_df)
    X, y, meta = build_model_matrix(labeled_df)

    train_mask, val_mask, test_mask = split_by_time(meta)
    if train_mask.sum() == 0 or val_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError(
            "One or more splits are empty after dropping rows with missing lags/target. "
            f"Counts -> train: {int(train_mask.sum())}, val: {int(val_mask.sum())}, test: {int(test_mask.sum())}"
        )

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    scale_pos_weight = compute_scale_pos_weight(y_train)

    lgbm = train_lightgbm(X_train, y_train, X_val, y_val, scale_pos_weight)
    xgb = train_xgboost(X_train, y_train, X_val, y_val, scale_pos_weight)

    lgbm_results = run_model(
        name="lightgbm",
        model=lgbm,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        model_path=LGBM_MODEL_PATH,
        calibration_path=CAL_LGBM_PATH,
        fi_path=FI_LGBM_PATH,
        shap_path=SHAP_LGBM_PATH,
        threshold_mode="target_recall",
        target_recall=0.5,
        calibrate_sigmoid=True,
    )
    xgb_results = run_model(
        name="xgboost",
        model=xgb,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        model_path=XGB_MODEL_PATH,
        calibration_path=CAL_XGB_PATH,
        fi_path=FI_XGB_PATH,
        shap_path=SHAP_XGB_PATH,
        threshold_mode="target_recall",
        target_recall=0.5,
        calibrate_sigmoid=True,
    )

    thresholds.to_csv(THRESHOLDS_PATH, index=False)

    summary = {
        "config": {
            "target": TARGET,
            "train_range": [TRAIN_START, TRAIN_END],
            "val_range": [VAL_START, VAL_END],
            "test_range": [TEST_START, TEST_END],
            "scale_pos_weight_train": scale_pos_weight,
            "n_features": int(X_train.shape[1]),
        },
        "data_rows": {
            "after_drop_missing": int(len(X)),
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
            "train_positive_rate": float(y_train.mean()),
            "val_positive_rate": float(y_val.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "artifacts": {
            "thresholds_csv": str(THRESHOLDS_PATH),
            "metrics_json": str(METRICS_PATH),
        },
        "models": {
            "lightgbm": lgbm_results,
            "xgboost": xgb_results,
        },
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(_to_native(summary), f, indent=2)

    print(f"Saved thresholds -> {THRESHOLDS_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    print(f"Saved model -> {LGBM_MODEL_PATH}")
    print(f"Saved model -> {XGB_MODEL_PATH}")
    print(f"Saved plot -> {CAL_LGBM_PATH}")
    print(f"Saved plot -> {CAL_XGB_PATH}")
    print(f"Saved plot -> {FI_LGBM_PATH}")
    print(f"Saved plot -> {FI_XGB_PATH}")
    if Path(SHAP_LGBM_PATH).exists():
        print(f"Saved plot -> {SHAP_LGBM_PATH}")
    if Path(SHAP_XGB_PATH).exists():
        print(f"Saved plot -> {SHAP_XGB_PATH}")


if __name__ == "__main__":
    main()
