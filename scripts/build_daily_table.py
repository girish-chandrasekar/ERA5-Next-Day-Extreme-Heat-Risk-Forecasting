"""Build a daily city-level feature table from ERA5 NetCDF files."""

from __future__ import annotations

from pathlib import Path

from heat_risk.config import load_cities
from heat_risk.features import (
    build_daily_city_table,
    city_key_from_label,
    save_daily_city_table,
)
from heat_risk.splits import TRAIN_END_DATE_DEFAULT, VAL_END_DATE_DEFAULT, time_split

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/daily_city_table.parquet")
CITIES_CONFIG = Path("configs/cities.yaml")
THRESH_TRAIN_END_DATE = TRAIN_END_DATE_DEFAULT
THRESH_VAL_END_DATE = VAL_END_DATE_DEFAULT


def main() -> None:
    """Load city config, build features, and save one combined parquet."""
    nc_files = list(RAW_DIR.glob("era5_*_[0-9][0-9][0-9][0-9]*_warm_season.nc"))
    if not nc_files:
        print(f"Warning: no NetCDF files found in {RAW_DIR}")
        raise FileNotFoundError(
            "No city-year ERA5 NetCDF files found. Run scripts/download_era5.py first."
        )

    cities_cfg = load_cities(CITIES_CONFIG)
    city_keys = [city_key_from_label(c["label"]) for c in cities_cfg["cities"]]

    df, missing = build_daily_city_table(raw_dir=RAW_DIR, city_keys=city_keys)

    if missing:
        print("Missing ERA5 files for city key(s): " + ", ".join(missing))

    # Leakage-safe thresholding: compute per-city p95 from train split only.
    train_end_date = THRESH_TRAIN_END_DATE
    val_end_date = THRESH_VAL_END_DATE
    train_mask, _, _ = time_split(
        df,
        train_end_date=train_end_date,
        val_end_date=val_end_date,
    )
    train_df = df.loc[train_mask].copy()
    if train_df.empty:
        raise ValueError("Train split is empty; cannot compute per-city thresholds.")

    thresholds = (
        train_df.groupby("city", as_index=False)["t2m_max"]
        .quantile(0.95)
        .rename(columns={"t2m_max": "t2m_max_p95_train"})
    )
    threshold_map = dict(zip(thresholds["city"], thresholds["t2m_max_p95_train"]))

    missing_threshold_cities = sorted(set(df["city"]) - set(threshold_map))
    if missing_threshold_cities:
        raise ValueError(
            "No train-period threshold available for city key(s): " + ", ".join(missing_threshold_cities)
        )

    df["extreme_heat_next_day"] = (
        df["next_day_t2m_max"] >= df["city"].map(threshold_map)
    ).astype("Int64")

    save_daily_city_table(df, OUT_PATH)

    thresholds_path = OUT_PATH.parent / "thresholds.csv"
    thresholds.to_csv(thresholds_path, index=False)

    print(
        "Leakage-safe threshold split: "
        f"train<= {train_end_date}, val<= {val_end_date}, test> {val_end_date}"
    )
    print(f"Saved daily city table with {len(df)} rows -> {OUT_PATH}")
    print(f"Saved city train thresholds -> {thresholds_path}")


if __name__ == "__main__":
    main()
