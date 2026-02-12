"""Feature engineering from ERA5 NetCDF files to daily city tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


REQUIRED_VARS = ["t2m", "d2m", "u10", "v10", "ssrd", "sp", "swvl1"]


def city_key_from_label(label: str) -> str:
    """Convert a city label to a stable lowercase key."""
    return label.strip().lower().replace(" ", "_")


def find_city_files(raw_dir: Path, city_keys: list[str]) -> tuple[dict[str, list[Path]], list[str]]:
    """Find ERA5 files per city key and report missing cities."""
    by_city: dict[str, list[Path]] = {}
    missing: list[str] = []

    for city_key in city_keys:
        matches = sorted(raw_dir.glob(f"era5_{city_key}_*_warm_season.nc"))
        if not matches:
            missing.append(city_key)
            continue
        by_city[city_key] = matches

    return by_city, missing


def _hourly_city_series(nc_path: Path) -> pd.DataFrame:
    """Read one NetCDF file and return hourly city-aggregated weather rows."""
    with xr.open_dataset(nc_path) as ds:
        missing_vars = [v for v in REQUIRED_VARS if v not in ds.data_vars]
        if missing_vars:
            raise ValueError(f"{nc_path} missing required ERA5 variable(s): {', '.join(missing_vars)}")

        df = ds[REQUIRED_VARS].to_dataframe().reset_index()

    if "time" not in df.columns:
        raise ValueError(f"{nc_path} does not contain a 'time' dimension")

    hourly = df.groupby("time", as_index=False)[REQUIRED_VARS].mean(numeric_only=True)
    hourly["wind10"] = np.sqrt(hourly["u10"] ** 2 + hourly["v10"] ** 2)
    return hourly


def _daily_from_hourly(hourly: pd.DataFrame, city_key: str) -> pd.DataFrame:
    """Aggregate hourly weather rows into one row per city-date."""
    hourly = hourly.copy()
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()

    daily = (
        hourly.groupby("date", as_index=False)
        .agg(
            t2m_max=("t2m", "max"),
            t2m_min=("t2m", "min"),
            t2m_mean=("t2m", "mean"),
            td2m_mean=("d2m", "mean"),
            wind10_mean=("wind10", "mean"),
            ssrd_sum=("ssrd", "sum"),
            sp_mean=("sp", "mean"),
            soil1_mean=("swvl1", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily["city"] = city_key
    return daily


def _add_lags_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features and next-day targets by city."""
    out = df.sort_values(["city", "date"]).copy()

    out["t2m_max_lag1"] = out.groupby("city")["t2m_max"].shift(1)
    out["t2m_max_lag2"] = out.groupby("city")["t2m_max"].shift(2)
    out["td2m_mean_lag1"] = out.groupby("city")["td2m_mean"].shift(1)
    out["wind10_mean_lag1"] = out.groupby("city")["wind10_mean"].shift(1)

    out["next_day_t2m_max"] = out.groupby("city")["t2m_max"].shift(-1)

    # Placeholder: 95th percentile is computed from full city history for now.
    city_p95 = out.groupby("city")["t2m_max"].transform(lambda s: float(s.quantile(0.95)))
    out["extreme_heat_next_day"] = (out["next_day_t2m_max"] >= city_p95).astype("Int64")

    # Drop rows without a next-day target (last date per city).
    out = out[out["next_day_t2m_max"].notna()].reset_index(drop=True)
    return out


def build_daily_city_table(raw_dir: Path, city_keys: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Build a combined daily city table from available city NetCDF files."""
    city_files, missing = find_city_files(raw_dir=raw_dir, city_keys=city_keys)

    frames: list[pd.DataFrame] = []
    for city_key, files in city_files.items():
        hourly_parts = [_hourly_city_series(path) for path in files]
        hourly = pd.concat(hourly_parts, ignore_index=True).sort_values("time")
        hourly = hourly.drop_duplicates(subset=["time"], keep="last")
        frames.append(_daily_from_hourly(hourly=hourly, city_key=city_key))

    if not frames:
        raise FileNotFoundError(f"No city ERA5 files found in {raw_dir}")

    combined = pd.concat(frames, ignore_index=True)
    combined = _add_lags_and_targets(combined)
    return combined, missing


def save_daily_city_table(df: pd.DataFrame, out_path: Path) -> None:
    """Save daily city table to parquet using pyarrow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
