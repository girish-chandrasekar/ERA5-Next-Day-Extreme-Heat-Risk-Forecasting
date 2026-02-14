# ERA5 Heat Risk (Australia)

## Project Overview
This project predicts **next-day extreme heat events** for Sydney.
The target is a binary label: whether tomorrow's daily maximum temperature is unusually high.
We build city-level daily features from hourly ERA5 weather variables (temperature, dewpoint, wind, radiation, pressure, soil moisture).
The model predicts risk probabilities, not just hard labels, so outputs can be thresholded for different operational needs.
Thresholding is percentile-based and computed from the training period.
The current baseline uses gradient-boosted tree models with a leakage-aware time split.

## Data Source
- **ERA5 reanalysis** from the Copernicus Climate Data Store (CDS API).
- Download is configured in `configs/era5_request.yaml` and city regions in `configs/cities.yaml`.

## Steps To Run
1. Setup environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Configure CDS API key (`~/.cdsapirc`)
```yaml
url: https://cds.climate.copernicus.eu/api
key: <your_uid>:<your_api_key>
```

3. Download ERA5 for Sydney (city-year chunks)
```bash
PYTHONPATH=src python3 scripts/download_era5.py
```
Output files in `data/raw/` follow:
`era5_<city_key>_<year>_m01_03_warm_season.nc` and `era5_<city_key>_<year>_m11_12_warm_season.nc`
(`scripts/download_era5.py` now contains hardcoded city and request settings.)

4. Build daily table
```bash
PYTHONPATH=src python3 scripts/build_daily_table.py
```

5. Train model (LightGBM default; swap to XGBoost with `--model xgb`)
```bash
PYTHONPATH=src python3 scripts/train.py
PYTHONPATH=src python3 scripts/train.py --model xgb
```

## Project Design Choices
- **Why time split:** Weather is temporal; random splits leak future information into training. We train on earlier years and validate/test on later years.
- **Why thresholds from training only:** Prevents leakage from future periods into the label definition.
- **Why gradient boosting:** LightGBM/XGBoost are strong tabular baselines, handle nonlinear interactions well, and train quickly for iterative experiments.

## Sanity Check
- If download fails immediately, confirm `~/.cdsapirc` exists and is valid.
- If table build warns about missing NetCDF files, run the download step first and verify city-year files in `data/raw/`.
- During training, check printed positive rates for train/val/test; extremely low rates indicate severe class imbalance.
