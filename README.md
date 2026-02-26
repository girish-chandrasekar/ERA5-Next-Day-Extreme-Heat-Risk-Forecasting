# 1. ERA5 Next-Day Extreme Heat Risk Forecasting using LightGBM and XGBoost
This repository implements an end-to-end **next-day extreme heat early-warning pipeline** using ERA5 hourly reanalysis data at city scale.

The workflow is intentionally practical and operational:
- acquire ERA5 single-level weather variables,
- convert hourly data into one row per city-day,
- train calibrated probabilistic classifiers,
- convert probabilities to alert decisions using a recall-constrained threshold policy,
- evaluate both ranking quality and probability quality,
- produce plots for sanity checks, interpretability, and reporting.

The design goal is not only predictive performance, but also decision usefulness for public-safty style early warning where missing true events is costly.

# 2. Research Question
Can we reliably predict whether the **next day** will be an extreme-heat day for a city, using only information available up to the current day?

# 3. How to Run
## 3.1 Setup
```bash
cd /Users/girish/Projects/ERA5-heat-risk-ml
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Windows PowerShell:
```powershell
cd /Users/girish/Projects/ERA5-heat-risk-ml
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 3.2 Configure ERA5 API
Create `~/.cdsapirc`:
```text
url: https://cds.climate.copernicus.eu/api
key: <your_api_key>
```

## 3.3 Download ERA5 (one file per city)
```bash
python3 scripts/download_era5.py
```
Note: download script constants define active city list and year range.
Output naming:
`era5_<city>_<year>_<m01_03|m11_12>_warm_season.nc`

## 3.4 Build daily feature table
```bash
python3 scripts/engineer_daily_features.py
```
Output:
- `/Users/girish/Projects/ERA5-heat-risk-ml/data/processed/daily_city_features.csv`

## 3.5 Train model
```bash
python3 modeling/train.py
```
Outputs:
- models: `/Users/girish/Projects/ERA5-heat-risk-ml/artifacts/*.pkl`
- thresholds: `/Users/girish/Projects/ERA5-heat-risk-ml/artifacts/thresholds.csv`
- metrics: `/Users/girish/Projects/ERA5-heat-risk-ml/artifacts/metrics.json`


# 4. Data
## 4.1 Source
- ERA5 single-level reanalysis from Copernicus CDS (`reanalysis-era5-single-levels`)
- Accessed with CDS API via `/Users/girish/Projects/ERA5-heat-risk-ml/scripts/download_era5.py`

## 4.2 Spatial Coverage
- City-focused bounding boxes (configured in download script)
- Current processed/trained data in this workspace includes:
  - `brisbane`
  - `sydney`

## 4.3 Temporal Coverage
- Raw warm-season files available in this workspace: `2005` to `2025`
- Modeling windows:
  - Train: `2005-01-01` to `2021-12-31`
  - Validation: `2022-01-01` to `2023-12-31`
  - Test: `2024-01-01` to `2025-12-31`

## 4.4 Variables Used
- `2m_temperature` (`t2m`): near-surface air temperature; core signal for heat exposure.
- `2m_dewpoint_temperature` (`d2m`): moisture/humidity proxy; high humidity can amplify apparent heat stress.
- `10m_u_component_of_wind`, `10m_v_component_of_wind` (`u10`,`v10`): used to derive wind speed; lower ventilation can worsen heat accumulation.
- `surface_pressure` (`sp`): synoptic-scale regime indicator (fronts/high-pressure persistence).
- `surface_solar_radiation_downwards` (`ssrd`): incoming solar energy; strong daytime heating driver.
- `volumetric_soil_water_layer_1` (`swvl1`): shallow soil moisture; dry land tends to partition more energy into sensible heat.

# 5. Problem Definition
This is a **binary forecasting** task on city-day observations.

Given features at day `t`, predict whether day `t+1` is an extreme-heat day.

Important constraints:
- strictly time-ordered splits (no random mixing),
- no leakage from future information into features,
- label thresholds estimated on train period only.

## 5.1 Target (Label)
Two related columns are used:
- `next_day_t2m_max`: city-wise one-day-ahead shifted max temperature (helper target)
- `extreme_heat_next_day`: binary label generated in training pipeline

Label construction in `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/train.py`:
1. For each city, compute train-only (`2005-2021`) p95 of `t2m_max`.
2. Set `extreme_heat_next_day = 1` when `next_day_t2m_max >= city_threshold`, else `0`.

This creates city-specific extremes and avoids distribution leakage from val/test into threshold estimation.

## 5.2 Train/Validation/Test Split (Time-Based)
No random split is used.

Chronological split in `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/train.py`:
- Train: `2005-01-01` to `2021-12-31`
- Validation: `2022-01-01` to `2023-12-31`
- Test: `2024-01-01` to `2025-12-31`

Why this matters:
- random splits can overstate performance in forecasting,
- chronological split better approximates deployment conditions.

# 6. Feature Engineering
Implemented in `/Users/girish/Projects/ERA5-heat-risk-ml/scripts/engineer_daily_features.py`.

Core principle: convert hourly meteorology into stable daily predictors that capture thermal stress, moisture state, energy input, and persistence.

## 6.1 Hourly → Daily Aggregations (per city-day)
- Temperature: `t2m_max`, `t2m_min`, `t2m_mean`
  - captures daytime peaks, overnight cooling, and baseline daily load.
- Dew point: `td2m_mean`, `td2m_max`
  - captures moisture burden, relevant for combined heat stress.
- Wind speed (from `u10`,`v10`): `wind10_mean`, `wind10_max`
  - captures ventilation and stagnation conditions.
- Pressure: `sp_mean`, `sp_min`, `sp_max`
  - proxies synoptic setup and regime changes.
- Radiation: `ssrd_sum`
  - daily radiative forcing indicator.
- Soil moisture: `soil1_mean`, `soil1_min`
  - captures dryness and land-atmosphere coupling effects.

## 6.2 Lag Features
- `t2m_max_lag1`, `t2m_max_lag2`
- `t2m_min_lag1`
- `td2m_mean_lag1`
- `wind10_mean_lag1`
- `ssrd_sum_lag1`
- `soil1_mean_lag1`, `soil1_mean_lag7`
- rolling: `t2m_max_roll3_mean`, `t2m_max_roll7_mean`, `soil1_mean_roll7_mean`

Why these were engineered:
- heat risk is persistent across consecutive days,
- soil moisture evolves slowly and adds memory beyond same-day weather,
- rolling summaries stabilize noisy day-level variability and encode sustained heat conditions.

## 6.3 Categorical / Calendar Features
- `month`
- `day_of_year`
- `city` retained for metadata and label-threshold mapping, then excluded from model feature matrix.

Why:
- seasonal cycle strongly affects baseline heat probability,
- calendar covariates provide coarse phase-of-season context without using future information.

# 7. Models
- LightGBM binary classifier
- XGBoost binary classifier
- Class imbalance handling: `scale_pos_weight = negatives / positives` on train split
- Early stopping on validation split

## 7.1 Probability Calibration
Both models use **Platt scaling** on validation predictions:
- Step 1: train base model and produce raw validation probabilities.
- Step 2: fit a logistic regression calibrator on `(raw_val_prob -> true_val_label)`.
- Step 3: apply this sigmoid mapping to validation and test probabilities.

Interpretation:
- calibration does not primarily improve ranking,
- calibration improves probability realism (for example, predicted 0.30 should behave closer to a true ~30% event frequency).

# 8. Evaluation
Implemented in `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/models.py` and orchestrated by `/Users/girish/Projects/ERA5-heat-risk-ml/modeling/train.py`.

## 8.1 Why PR-AUC Matters
Extreme-heat positives are relatively rare, so PR-AUC is central:
- ROC-AUC can look strong even when positive-class precision is weak,
- PR-AUC directly evaluates quality of identifying rare positives.

## 8.2 Metrics Reported
Validation and test metrics:
- **PR-AUC**: ranking quality for rare-event retrieval.
- **ROC-AUC**: class separability across thresholds.
- **Brier score**: probability calibration quality (lower is better).
- **Precision**: fraction of alerts that are true events.
- **Recall**: fraction of true events successfully alerted.
- **F1**: balance between precision and recall.
- **Positive rate / sample count**: context for class imbalance and metric stability.

How to read values:
- higher PR-AUC/ROC-AUC is better,
- lower Brier is better,
- precision-recall tradeoff should be read jointly with threshold policy.

## 8.3 Threshold Policy (Operational Decision)
Both models use `target_recall` threshold mode with validation recall target `>= 0.5`.

Operational meaning:
- thresholds are chosen to prioritize catching at least half of true extreme-heat days,
- this intentionally accepts more false positives than a precision-only policy,
- aligns with early-warning use where missed events are high-cost.

# 9. Results
Current metrics are read from:
- `/Users/girish/Projects/ERA5-heat-risk-ml/artifacts/metrics.json`

## 9.1 Summary Table (Test)
| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Decision Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.3694 | 0.8781 | 0.0461 | 0.2597 | 0.5882 | 0.3604 | 0.0525 |
| XGBoost | 0.3221 | 0.8828 | 0.0460 | 0.2941 | 0.5882 | 0.3922 | 0.1160 |

Interpretation of these results:
- Both models satisfy the operational recall objective (~0.59 on test).
- XGBoost is more precise at that operating point (0.294 vs 0.260), giving better F1.
- LightGBM has higher PR-AUC here, indicating stronger global ranking in the positive class.
- ROC-AUC is high and similar for both (~0.88), suggesting strong separability.
- Brier scores are also similar (~0.046), indicating comparable calibrated probability quality.

Practical conclusion:
- if operating strictly at current threshold policy, XGBoost provides fewer false alerts for similar detection,
- if prioritizing overall rare-event ranking quality, LightGBM remains competitive.

# 10. Visualisations Produced
From `/Users/girish/Projects/ERA5-heat-risk-ml/scripts/make_visualizations.py`:
- `/Users/girish/Projects/ERA5-heat-risk-ml/Visualizations/daily_max_temperature_over_time_brisbane.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/Visualizations/daily_max_temperature_over_time_sydney.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/Visualizations/t2m_max_distribution_with_p95_threshold.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/Visualizations/key_interactions_extreme_heat.png`

Model diagnostics:
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/calibration_lgbm.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/calibration_xgb.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/fi_lgbm.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/fi_xgb.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/shap_lgbm.png`
- `/Users/girish/Projects/ERA5-heat-risk-ml/reports/figures/shap_xgb.png`


# 11. Project Structure
```text
/Users/girish/Projects/ERA5-heat-risk-ml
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
├── artifacts/
├── Visualizations/
├── reports/figures/
└── requirements.txt
```

# 12. Limitations and Future Work
- City coverage is limited; extending to more climates will test generalizability.
- Current setup is warm-season focused; year-round modeling may improve threshold stability.
- City is excluded from feature matrix; adding robust city embeddings/hierarchical methods may improve transfer across locations.
- Threshold policy is fixed to recall target `>= 0.5`; production use should tune to explicit cost matrix and alert capacity.
- Add rolling-origin backtesting across multiple temporal folds for robustness.
- Add richer covariates (urban form, population vulnerability, persistence indices) for better risk relevance.
