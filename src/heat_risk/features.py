"""Feature engineering from ERA5 NetCDF files to daily city tables."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr


REQUIRED_VARS = ["t2m", "d2m", "u10", "v10", "ssrd", "sp", "swvl1"]


def city_key_from_label(label: str) -> str:
    """Convert a city label to a stable lowercase key."""
    return label.strip().lower().replace(" ", "_")


def find_city_files(raw_dir: Path, city_keys: list[str]) -> tuple[dict[str, list[Path]], list[str]]:
    """Find ERA5 city-year files per city key and report missing cities."""
    by_city: dict[str, list[Path]] = {}
    missing: list[str] = []

    for city_key in city_keys:
        matches = sorted(raw_dir.glob(f"era5_{city_key}_[0-9][0-9][0-9][0-9]*_warm_season.nc"))
        if not matches:
            missing.append(city_key)
            continue
        by_city[city_key] = matches

    return by_city, missing


def _looks_like_zip(path: Path) -> bool:
    """Detect zip payload by magic bytes."""
    with path.open("rb") as f:
        sig = f.read(4)
    return sig == b"PK\x03\x04"


def _to_hourly_df_from_dataset(ds: xr.Dataset, source: Path) -> pd.DataFrame:
    """Convert an opened dataset into an hourly city-aggregated dataframe."""
    if "time" not in ds.coords and "time" not in ds.dims and "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})

    missing_vars = [v for v in REQUIRED_VARS if v not in ds.data_vars]
    if missing_vars:
        raise ValueError(f"{source} missing required ERA5 variable(s): {', '.join(missing_vars)}")

    df = ds[REQUIRED_VARS].to_dataframe().reset_index()
    if "time" not in df.columns:
        raise ValueError(f"{source} does not contain a 'time' dimension")

    hourly = df.groupby("time", as_index=False)[REQUIRED_VARS].mean(numeric_only=True)
    hourly["wind10"] = np.sqrt(hourly["u10"] ** 2 + hourly["v10"] ** 2)
    return hourly


def _hourly_city_series(nc_path: Path) -> pd.DataFrame:
    """Read one NetCDF file and return hourly city-aggregated weather rows."""
    if not _looks_like_zip(nc_path):
        with xr.open_dataset(nc_path, engine="netcdf4") as ds:
            return _to_hourly_df_from_dataset(ds, source=nc_path)

    # CDS may return a zip containing multiple NetCDF files (e.g., instant + accum streams).
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        with ZipFile(nc_path, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".nc")]
            if not members:
                raise ValueError(f"{nc_path} is a zip archive but contains no .nc files")
            zf.extractall(path=tmp_path, members=members)

        datasets: list[xr.Dataset] = []
        try:
            for member in members:
                datasets.append(xr.open_dataset(tmp_path / member, engine="netcdf4"))
            merged = xr.merge(datasets, compat="override", combine_attrs="drop_conflicts")
            try:
                return _to_hourly_df_from_dataset(merged, source=nc_path)
            finally:
                merged.close()
        finally:
            for ds in datasets:
                ds.close()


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
    """Add lag features and next-day regression target by city."""
    out = df.sort_values(["city", "date"]).copy()

    out["t2m_max_lag1"] = out.groupby("city")["t2m_max"].shift(1)
    out["t2m_max_lag2"] = out.groupby("city")["t2m_max"].shift(2)
    out["td2m_mean_lag1"] = out.groupby("city")["td2m_mean"].shift(1)
    out["wind10_mean_lag1"] = out.groupby("city")["wind10_mean"].shift(1)

    out["next_day_t2m_max"] = out.groupby("city")["t2m_max"].shift(-1)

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
