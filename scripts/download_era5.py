"""CLI to download ERA5 files per configured city."""

from __future__ import annotations

import argparse
from pathlib import Path

from heat_risk.config import load_cities, load_era5_request
from heat_risk.era5_download import download_city_era5, request_for_single_year


def city_key_from_label(label: str) -> str:
    """Create a stable city key for filenames from a city label."""
    return label.strip().lower().replace(" ", "_")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for ERA5 city downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cities",
        default="all",
        help="Comma-separated city keys to download (e.g. sydney,melbourne) or 'all'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NetCDF files if they already exist.",
    )
    parser.add_argument(
        "--split-by-year",
        action="store_true",
        help="Download one file per city-year instead of one file per city.",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory for downloaded NetCDF files.",
    )
    parser.add_argument(
        "--cities-config",
        default="configs/cities.yaml",
        help="Path to cities config YAML.",
    )
    parser.add_argument(
        "--request-config",
        default="configs/era5_request.yaml",
        help="Path to ERA5 request config YAML.",
    )
    return parser.parse_args()


def parse_city_selection(value: str) -> set[str] | None:
    """Convert city selection argument into a normalized key set."""
    selected = value.strip().lower()
    if selected == "all":
        return None

    keys = {token.strip().lower() for token in selected.split(",") if token.strip()}
    if not keys:
        raise ValueError("--cities must be 'all' or a comma-separated list of city keys")
    return keys


def main() -> None:
    """Run city-by-city ERA5 downloads using config-driven settings."""
    args = parse_args()

    cities_cfg = load_cities(args.cities_config)
    req = load_era5_request(args.request_config)

    selected_keys = parse_city_selection(args.cities)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    years = req["years"]
    year_start = min(years)
    year_end = max(years)

    downloaded = 0
    for city in cities_cfg["cities"]:
        label = city["label"]
        area = city["area"]
        city_key = city_key_from_label(label)

        if selected_keys is not None and city_key not in selected_keys:
            continue

        if not args.split_by_year:
            out_name = f"era5_{city_key}_{year_start}_{year_end}_warm_season.nc"
            out_path = raw_dir / out_name

            download_city_era5(
                city_key=city_key,
                city_label=label,
                area=area,
                req=req,
                out_path=str(out_path),
                overwrite=args.overwrite,
            )
            downloaded += 1
            continue

        for year in years:
            out_name = f"era5_{city_key}_{year}_warm_season.nc"
            out_path = raw_dir / out_name
            req_one_year = request_for_single_year(req, year)

            download_city_era5(
                city_key=city_key,
                city_label=f"{label} ({year})",
                area=area,
                req=req_one_year,
                out_path=str(out_path),
                overwrite=args.overwrite,
            )
            downloaded += 1

    if downloaded == 0:
        raise ValueError("No cities matched --cities selection. Check city keys in configs/cities.yaml.")


if __name__ == "__main__":
    main()
