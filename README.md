# 1. Project Overview
This project builds a city-level forecasting pipeline for next-day extreme heat risk using ERA5 hourly reanalysis data.  
The pipeline covers data download, hourly-to-daily feature engineering, model training (LightGBM and XGBoost), probability calibration, threshold selection, evaluation, and visual analytics.

# 2. Research Question
Can we predict whether the **next day** will be an extreme-heat day for a city, using only information available up to the current day?

# 3. Data
## 3.1 Source
- ERA5 single-level reanalysis from Copernicus CDS (`reanalysis-era5-single-levels`)
- Accessed via CDS API (`cdsapi`) in `/Users/girish/Projects/ERA5-heat-risk-ml/scripts/download_era5.py`

## 3.2 Spatial Coverage
- City-focused bounding boxes (configured in download script)
- Current processed/trained dataset includes:
  - `brisbane`
  - `sydney`

## 3.3 Temporal Coverage
- Raw files available in this workspace span warm-season blocks from `2005` to `2025`
- Modeling split used in training:
  - Train: `2005-01-01` to `2021-12-31`
  - Validation: `2022-01-01` to `2023-12-31`
  - Test: `2024-01-01` to `2025-12-31`

## 3.4 Variables Used
- `2m_temperature`
- `2m_dewpoint_temperature`
- `10m_u_component_of_wind`
- `10m_v_component_of_wind`
- `surface_pressure`
- `surface_solar_radiation_downwards`
- `volumetric_soil_water_layer_1`

# 4. Problem Definition
Binary forecasting problem: predict if **next day** is an extreme-heat event for each city-day.

## 4.1 Target (Label)
- Helper target from features: `next_day_t2m_max` (city-wise shift of daily max temp by -1 day)
- Operational label in training: `extreme_heat_next_day`
  - City-specific threshold = train-only (`2005-2021`) 95th percentile of `t2m_max`
  - Label = `1` if `next_day_t2m_max >= threshold_city`, else `0`

## 4.2 Train/Validation/Test Split (Time-Based)
- No random split
- Chronological split in `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/train.py`:
  - Train: `2005-01-01` to `2021-12-31`
  - Validation: `2022-01-01` to `2023-12-31`
  - Test: `2024-01-01` to `2025-12-31`

# 5. Feature Engineering
Implemented in `/Users/girish/Projects/ERA5-heat-risk-ml/scripts/engineer_daily_features.py`.

## 5.1 Hourly → Daily Aggregations (per city-day)
- Temperature: `t2m_max`, `t2m_min`, `t2m_mean`
- Dew point: `td2m_mean`, `td2m_max`
- Wind speed (from `u10`,`v10`): `wind10_mean`, `wind10_max`
- Pressure: `sp_mean`, `sp_min`, `sp_max`
- Radiation: `ssrd_sum`
- Soil moisture: `soil1_mean`, `soil1_min`

## 5.2 Lag Features
- `t2m_max_lag1`, `t2m_max_lag2`
- `t2m_min_lag1`
- `td2m_mean_lag1`
- `wind10_mean_lag1`
- `ssrd_sum_lag1`
- `soil1_mean_lag1`, `soil1_mean_lag7`
- Rolling: `t2m_max_roll3_mean`, `t2m_max_roll7_mean`, `soil1_mean_roll7_mean`

## 5.3 Categorical / Calendar Features
- `month`
- `day_of_year`
- `city` is retained for metadata/labeling but excluded from model feature matrix in training.

# 6. Models
- LightGBM binary classifier
- XGBoost binary classifier
- Imbalance handling: `scale_pos_weight = negatives / positives` on train split
- Early stopping on validation split

## 6.1 Probability Calibration
- Both models use Platt scaling (sigmoid) on validation predictions via logistic regression.
- Calibrated probabilities are used for thresholding and metric reporting.

# 7. Evaluation
Implemented via `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/models.py` and orchestrated in `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/train.py`.

## 7.1 Why PR-AUC Matters
Extreme-heat events are rare. PR-AUC focuses on precision-recall tradeoff for the positive class and is more informative than accuracy under imbalance.

## 7.2 Metrics Reported
For validation and test:
- PR-AUC
- ROC-AUC
- Brier score
- Precision
- Recall
- F1
- Positive rate
- Sample count

## 7.3 Threshold Policy (Operational Decision)
- Both models use `target_recall` threshold mode.
- Threshold is selected on validation set to satisfy recall target `>= 0.5`.
- Rationale: for early warning, missing true extreme-heat events is costlier than extra alerts.

# 8. Results
Current results are from `/ERA5-heat-risk-ml/artifacts/metrics.json`.

## 8.1 Summary Table (Test)
| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Decision Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.3694 | 0.8781 | 0.0461 | 0.2597 | 0.5882 | 0.3604 | 0.0525 |
| XGBoost | 0.3221 | 0.8828 | 0.0460 | 0.2941 | 0.5882 | 0.3922 | 0.1160 |

# 9. Visualisations Produced
From `/scripts/make_visualizations.py`:
- `/ERA5-heat-risk-ml/Visualizations/daily_max_temperature_over_time_brisbane.png`
- `/ERA5-heat-risk-ml/Visualizations/daily_max_temperature_over_time_sydney.png`
- `/ERA5-heat-risk-ml/Visualizations/t2m_max_distribution_with_p95_threshold.png`
- `/ERA5-heat-risk-ml/Visualizations/key_interactions_extreme_heat.png`

Model diagnostics:
- `/ERA5-heat-risk-ml/reports/figures/calibration_lgbm.png`
- `/ERA5-heat-risk-ml/reports/figures/calibration_xgb.png`
- `/ERA5-heat-risk-ml/eports/figures/fi_lgbm.png`
- `/ERA5-heat-risk-ml/reports/figures/fi_xgb.png`
- `/ERA5-heat-risk-ml/reports/figures/shap_lgbm.png`
- `/ERA5-heat-risk-ml/reports/figures/shap_xgb.png`

# 10. How to Run
## 10.1 Setup
```bash
cd ERA5-heat-risk-ml
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Windows PowerShell:
```powershell
cd ERA5-heat-risk-ml
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 10.2 Configure ERA5 API
Create `~/.cdsapirc`:
```text
url: https://cds.climate.copernicus.eu/api
key: <your_api_key>
```

## 10.3 Download ERA5 (one file per city)
```bash
python3 scripts/download_era5.py
```
Note: current download script constants control which cities/years are requested.  
Output naming convention:
`era5_<city>_<year>_<m01_03|m11_12>_warm_season.nc`

## 10.4 Build daily feature table
```bash
python3 scripts/engineer_daily_features.py
```
Output:
- `/ERA5-heat-risk-ml/data/processed/daily_city_features.csv`

## 10.5 Train model
```bash
python3 modeling/train.py
```
Outputs:
- models: `/ERA5-heat-risk-ml/artifacts/*.pkl`
- thresholds: `/ERA5-heat-risk-ml/artifacts/thresholds.csv`
- metrics: `/ERA5-heat-risk-ml/artifacts/metrics.json`

# 11. Project Structure
```text
/ERA5-heat-risk-ml
├── scripts/
│   ├── download_era5.py
│   ├── engineer_daily_features.py
│   └── make_visualizations.py
├── modeling/
│   ├── train.py
│   ├── models.py
│   ├── shap.py
│   └── f1_peak_width.py
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── artifacts/
│   ├── visualizations/
│   └── reports/figures/
├── artifacts -> outputs/artifacts
├── Visualizations -> outputs/visualizations
├── reports -> outputs/reports
└── requirements.txt
```

# 12. Limitations and Future Work
- Limited city set and warm-season-only scope; expand to more regions and full-year context.
- No spatial neighborhood features (single city boxes only); add surrounding-grid context.
- Threshold policy is fixed (`target_recall >= 0.5`); tune for operational cost matrix by stakeholder.
- Add uncertainty quantification and prediction intervals for operational risk communication.
- Add robust experiment tracking (config snapshots, model cards, run registry).
- Consider temporal cross-validation windows beyond one fixed split for robustness checks.
