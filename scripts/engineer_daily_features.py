"""Engineer city-day features and next-day extreme heat label from ERA5 hourly files."""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import xarray as xr
except ImportError as exc:  # pragma: no cover - runtime dependency check
    raise ImportError(
        "Missing dependency: xarray. Install with `pip install xarray netCDF4`."
    ) from exc


FILE_RE = re.compile(r"^era5_(?P<city>[a-z0-9_]+)_(?P<year>\d{4})_(?P<block>m\d{2}_\d{2})_warm_season\.nc$")

INPUT_DIR = Path("data/raw")
OUTPUT_PATH = Path("data/processed/daily_city_features.csv")
THRESHOLDS_PATH = Path("data/processed/city_heat_thresholds.csv")
TRAIN_END_DATE = "2021-12-31"


@dataclass(frozen=True)
class ParsedFile:
    city: str
    year: int
    block: str
    path: Path


ALIASES: dict[str, tuple[str, ...]] = {
    "t2m": ("t2m", "2m_temperature"),
    "d2m": ("d2m", "2m_dewpoint_temperature"),
    "u10": ("u10", "10m_u_component_of_wind"),
    "v10": ("v10", "10m_v_component_of_wind"),
    "sp": ("sp", "surface_pressure"),
    "ssrd": ("ssrd", "surface_solar_radiation_downwards"),
    "swvl1": ("swvl1", "volumetric_soil_water_layer_1"),
}


def discover_files(input_dir: Path) -> list[ParsedFile]:
    files: list[ParsedFile] = []
    for path in sorted(input_dir.glob("*.nc")):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        files.append(
            ParsedFile(
                city=match.group("city"),
                year=int(match.group("year")),
                block=match.group("block"),
                path=path,
            )
        )
    if not files:
        raise FileNotFoundError(f"No matching ERA5 files found in {input_dir}")
    return files


def resolve_var_name(ds: xr.Dataset, canonical: str) -> str:
    for alias in ALIASES[canonical]:
        if alias in ds.data_vars:
            return alias
    raise KeyError(f"Could not find variable for '{canonical}'. Tried aliases: {ALIASES[canonical]}")


def open_dataset_with_fallback(path: Path) -> xr.Dataset:
    errors: list[str] = []
    for engine in ("netcdf4", "scipy"):
        try:
            return xr.open_dataset(path, engine=engine)
        except Exception as exc:  # pragma: no cover - backend-specific failure messages
            errors.append(f"{engine}: {exc}")
    raise ValueError(f"Could not open NetCDF file: {path}\n" + "\n".join(errors))


def open_era5_dataset(path: Path) -> xr.Dataset:
    if not zipfile.is_zipfile(path):
        return open_dataset_with_fallback(path)

    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".nc")]
        if not members:
            raise ValueError(f"ZIP archive has no NetCDF members: {path}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            extracted_paths: list[Path] = []
            for member in members:
                target = Path(tmp_dir) / Path(member).name
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_paths.append(target)

            parts = [open_dataset_with_fallback(extracted) for extracted in extracted_paths]
            try:
                merged = xr.merge(parts, compat="override")
                merged.load()
            finally:
                for part in parts:
                    part.close()

    return merged


def resolve_time_name(ds: xr.Dataset) -> str:
    if "time" in ds.coords:
        return "time"
    if "valid_time" in ds.coords:
        return "valid_time"

    for coord_name, coord in ds.coords.items():
        if np.issubdtype(coord.dtype, np.datetime64):
            return coord_name
    raise KeyError("Could not find datetime coordinate (`time`/`valid_time`).")


def reduce_to_time_series(da: xr.DataArray, time_name: str) -> xr.DataArray:
    non_time_dims = [dim for dim in da.dims if dim != time_name]
    if non_time_dims:
        da = da.mean(dim=non_time_dims, skipna=True)
    return da


def hourly_city_dataframe(ds: xr.Dataset) -> pd.DataFrame:
    time_name = resolve_time_name(ds)
    var_names = {k: resolve_var_name(ds, k) for k in ALIASES}

    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(ds[time_name].values),
            "t2m": reduce_to_time_series(ds[var_names["t2m"]], time_name).values,
            "d2m": reduce_to_time_series(ds[var_names["d2m"]], time_name).values,
            "u10": reduce_to_time_series(ds[var_names["u10"]], time_name).values,
            "v10": reduce_to_time_series(ds[var_names["v10"]], time_name).values,
            "sp": reduce_to_time_series(ds[var_names["sp"]], time_name).values,
            "ssrd": reduce_to_time_series(ds[var_names["ssrd"]], time_name).values,
            "swvl1": reduce_to_time_series(ds[var_names["swvl1"]], time_name).values,
        }
    )

    frame["t2m"] = frame["t2m"] - 273.15
    frame["d2m"] = frame["d2m"] - 273.15
    frame["wind10"] = np.sqrt(frame["u10"] ** 2 + frame["v10"] ** 2)
    return frame


def daily_aggregate(hourly: pd.DataFrame) -> pd.DataFrame:
    day = (
        hourly.set_index("time")
        .sort_index()
        .resample("D")
        .agg(
            t2m_max=("t2m", "max"),
            t2m_min=("t2m", "min"),
            t2m_mean=("t2m", "mean"),
            td2m_mean=("d2m", "mean"),
            td2m_max=("d2m", "max"),
            wind10_mean=("wind10", "mean"),
            wind10_max=("wind10", "max"),
            sp_mean=("sp", "mean"),
            sp_min=("sp", "min"),
            sp_max=("sp", "max"),
            ssrd_sum=("ssrd", "sum"),
            soil1_mean=("swvl1", "mean"),
            soil1_min=("swvl1", "min"),
        )
        .reset_index()
        .rename(columns={"time": "date"})
    )
    return day


def add_lags_and_rollings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "date"]).copy()
    g = df.groupby("city", sort=False)

    df["t2m_max_lag1"] = g["t2m_max"].shift(1)
    df["t2m_max_lag2"] = g["t2m_max"].shift(2)
    df["t2m_min_lag1"] = g["t2m_min"].shift(1)
    df["td2m_mean_lag1"] = g["td2m_mean"].shift(1)
    df["wind10_mean_lag1"] = g["wind10_mean"].shift(1)
    df["ssrd_sum_lag1"] = g["ssrd_sum"].shift(1)
    df["soil1_mean_lag1"] = g["soil1_mean"].shift(1)
    df["soil1_mean_lag7"] = g["soil1_mean"].shift(7)

    df["t2m_max_roll3_mean"] = g["t2m_max"].transform(lambda s: s.rolling(window=3, min_periods=3).mean())
    df["t2m_max_roll7_mean"] = g["t2m_max"].transform(lambda s: s.rolling(window=7, min_periods=7).mean())
    df["soil1_mean_roll7_mean"] = g["soil1_mean"].transform(lambda s: s.rolling(window=7, min_periods=7).mean())
    return df


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    return df


def add_target_and_label(df: pd.DataFrame, train_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["city", "date"]).copy()
    g = df.groupby("city", sort=False)
    df["next_day_t2m_max"] = g["t2m_max"].shift(-1)

    train_mask = df["date"] <= train_end
    thresholds = (
        df.loc[train_mask]
        .groupby("city", as_index=False)["t2m_max"]
        .quantile(0.95)
        .rename(columns={"t2m_max": "threshold_t2m_max_p95_train"})
    )

    df = df.merge(thresholds, on="city", how="left")
    condition = df["next_day_t2m_max"] >= df["threshold_t2m_max_p95_train"]
    df["extreme_heat_next_day"] = np.where(df["next_day_t2m_max"].isna(), np.nan, condition.astype(int))
    return df, thresholds


def process_file(meta: ParsedFile) -> pd.DataFrame:
    ds = open_era5_dataset(meta.path)
    try:
        hourly = hourly_city_dataframe(ds)
    finally:
        ds.close()

    daily = daily_aggregate(hourly)
    daily["city"] = meta.city
    return daily


def main() -> None:
    files = discover_files(INPUT_DIR)
    train_end = pd.Timestamp(TRAIN_END_DATE)

    per_file = [process_file(meta) for meta in files]
    daily = pd.concat(per_file, ignore_index=True)
    daily = daily.drop_duplicates(subset=["city", "date"]).sort_values(["city", "date"]).reset_index(drop=True)

    daily = add_lags_and_rollings(daily)
    daily = add_calendar(daily)
    final_df, thresholds = add_target_and_label(daily, train_end=train_end)
    if "city" not in final_df.columns:
        raise ValueError("Expected `city` column is missing from engineered features.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)
    thresholds.to_csv(THRESHOLDS_PATH, index=False)

    print(f"Wrote features: {OUTPUT_PATH} ({len(final_df)} rows)")
    print(f"Wrote city thresholds: {THRESHOLDS_PATH} ({len(thresholds)} rows)")


if __name__ == "__main__":
    main()
