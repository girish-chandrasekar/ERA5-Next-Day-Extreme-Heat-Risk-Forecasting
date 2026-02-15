# ERA5 Heat Risk ML (Minimal Workspace)

This workspace keeps:
- `scripts/download_era5.py` to download hourly ERA5 warm-season data.
- `scripts/engineer_daily_features.py` to convert hourly ERA5 to one row per city-day, add lag/rolling/calendar features, and define the next-day extreme-heat label.
- `scripts/make_visualizations.py` to generate core sanity-check charts from the daily table.
- `scripts/train_models.py` to build a leakage-safe forecasting dataset, train LightGBM + XGBoost, evaluate, and save artifacts.
- `scripts/model_evaluation.py` with evaluation metrics and calibration/feature-importance plotting helpers.
- `scripts/shap_utils.py` with SHAP plotting helpers.
- `data/raw/` for NetCDF inputs.

## Data pattern expected
Raw files are expected under:
- `data/raw/era5_<city_name>_<year>_<m11_12 or m01_03>_warm_season.nc`

## What `engineer_daily_features.py` creates
Output files:
- `data/processed/daily_city_features.csv` (default output)
- `data/processed/city_heat_thresholds.csv`

Feature logic:
- Daily aggregations from hourly ERA5:
  - Temperature: `t2m_max`, `t2m_min`, `t2m_mean`
  - Dew point: `td2m_mean`, `td2m_max`
  - Wind from `u10`,`v10` hourly speed: `wind10_mean`, `wind10_max`
  - Surface pressure: `sp_mean`, `sp_min`, `sp_max`
  - Solar radiation: `ssrd_sum`
  - Soil moisture: `soil1_mean`, `soil1_min`
- Lag features:
  - `t2m_max_lag1`, `t2m_max_lag2`, `t2m_min_lag1`
  - `td2m_mean_lag1`, `wind10_mean_lag1`, `ssrd_sum_lag1`
  - `soil1_mean_lag1`, `soil1_mean_lag7`
- Rolling features:
  - `t2m_max_roll3_mean`, `t2m_max_roll7_mean`, `soil1_mean_roll7_mean`
- Calendar features:
  - `month`, `day_of_year`
- Target and label:
  - `next_day_t2m_max` (city-wise shift of `t2m_max` by -1 day)
  - City threshold = 95th percentile of `t2m_max` using train data up to `2022-12-31`
  - `extreme_heat_next_day = 1` if `next_day_t2m_max >= threshold_city`, else `0`

## Run
Install dependencies, then run:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/engineer_daily_features.py
python3 scripts/make_visualizations.py
python3 scripts/train_models.py
```

Configuration is hardcoded in `scripts/engineer_daily_features.py`:
- `INPUT_DIR = Path("data/raw")`
- `OUTPUT_PATH = Path("data/processed/daily_city_features.csv")`
- `THRESHOLDS_PATH = Path("data/processed/city_heat_thresholds.csv")`
- `TRAIN_END_DATE = "2022-12-31"`

## Visualizations generated
`scripts/make_visualizations.py` writes:
- `Visualizations/daily_max_temperature_over_time_<city>.png`
- `Visualizations/t2m_max_distribution_with_p95_threshold.png`
- `Visualizations/key_interactions_extreme_heat.png`

## Modeling setup (`scripts/train_models.py`)
- Time split (chronological, no random split):
  - Train: `2005-01-01` to `2021-12-31`
  - Val: `2022-01-01` to `2023-12-31`
  - Test: `2024-01-01` to `2025-12-31`
- Labels are recomputed with city-specific train-only p95 thresholds from train-period `t2m_max`.
- Leakage columns are excluded (for example: `next_day_t2m_max`, threshold columns, date).
- Rows with missing lag features or missing next-day label are dropped in-memory only (source CSV unchanged).

## Training artifacts
`scripts/train_models.py` writes:
- Models:
  - `artifacts/lgbm_classifier.pkl`
  - `artifacts/xgb_classifier.pkl`
- Thresholds:
  - `artifacts/thresholds.csv`
- Metrics:
  - `artifacts/metrics.json`
- Plots:
  - `reports/figures/calibration_lgbm.png`
  - `reports/figures/calibration_xgb.png`
  - `reports/figures/fi_lgbm.png`
  - `reports/figures/fi_xgb.png`
  - `reports/figures/shap_lgbm.png` (if `shap` is installed)
  - `reports/figures/shap_xgb.png` (if `shap` is installed)
