"""Build a daily city-level feature table from ERA5 NetCDF files."""

from __future__ import annotations

import argparse
from pathlib import Path

from heat_risk.config import load_cities
from heat_risk.features import (
    build_daily_city_table,
    city_key_from_label,
    save_daily_city_table,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for daily table generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw", help="Directory containing ERA5 NetCDF files.")
    parser.add_argument(
        "--out-path",
        default="data/processed/daily_city_table.parquet",
        help="Output parquet file path.",
    )
    parser.add_argument(
        "--cities-config",
        default="configs/cities.yaml",
        help="Path to city configuration YAML.",
    )
    return parser.parse_args()


def main() -> None:
    """Load city config, build features, and save one combined parquet."""
    args = parse_args()

    cities_cfg = load_cities(args.cities_config)
    city_keys = [city_key_from_label(c["label"]) for c in cities_cfg["cities"]]

    df, missing = build_daily_city_table(raw_dir=Path(args.raw_dir), city_keys=city_keys)

    if missing:
        print("Missing ERA5 files for city key(s): " + ", ".join(missing))

    save_daily_city_table(df, Path(args.out_path))
    print(f"Saved daily city table with {len(df)} rows -> {args.out_path}")


if __name__ == "__main__":
    main()
