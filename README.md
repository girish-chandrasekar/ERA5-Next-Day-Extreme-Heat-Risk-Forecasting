# ERA5 Heat Risk (Australia)

## Project Goal
Predict **next-day extreme heat risk** for selected Australian cities using ERA5 weather signals.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Pipeline
1. Download ERA5 (one NetCDF per city):
```bash
PYTHONPATH=src python3 scripts/download_era5.py --cities all --raw-dir data/raw --cities-config configs/cities.yaml --request-config configs/era5_request.yaml
```

### Switching to per-city-year downloads
Use `--split-by-year` to save one file per city-year:
```bash
PYTHONPATH=src python3 scripts/download_era5.py --cities all --split-by-year --raw-dir data/raw --cities-config configs/cities.yaml --request-config configs/era5_request.yaml
```
Output pattern becomes `data/raw/era5_<city_key>_<year>_warm_season.nc`.

2. Build a daily modeling table:
```bash
PYTHONPATH=src python3 scripts/build_daily_table.py
```

3. Train baseline models:
```bash
PYTHONPATH=src python3 scripts/train.py
```

## Notes
- City boxes and ERA5 request settings are in `configs/`.
- Download requires CDS credentials in `~/.cdsapirc`.
- Some parts are placeholders until your final label definition is fixed.
