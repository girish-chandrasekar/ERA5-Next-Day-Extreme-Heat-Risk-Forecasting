"""Download ERA5 data with hardcoded config, split into two month blocks per year."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cdsapi

RAW_DIR = Path("data/raw")

DATASET = "reanalysis-era5-single-levels"
PRODUCT_TYPE = "reanalysis"
FILE_FORMAT = "netcdf"
YEARS = [2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
TIMES = [f"{h:02d}:00" for h in range(24)]
VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_solar_radiation_downwards",
    "volumetric_soil_water_layer_1",
]

# area format: [north, west, south, east]
CITIES = [
    {"label": "Brisbane", "city_key": "brisbane", "area": [-27.20, 152.80, -27.70, 153.30]},
#    {"label": "Melbourne", "city_key": "melbourne", "area": [-37.50, 144.50, -38.30, 145.50]},
    {"label": "Sydney", "city_key": "sydney", "area": [-33.60, 150.80, -34.20, 151.40]},
]

# two downloads per year: Jan-Mar and Nov-Dec
MONTH_BLOCKS = [
    ("m01_03", ["01", "02", "03"]),
    ("m11_12", ["11", "12"]),
]


def _days_1_to_31() -> list[str]:
    return [f"{d:02d}" for d in range(1, 32)]


def _build_request(area: list[float], year: int, months: list[str]) -> dict:
    return {
        "product_type": PRODUCT_TYPE,
        "format": FILE_FORMAT,
        "variable": VARIABLES,
        "year": [str(year)],
        "month": months,
        "day": _days_1_to_31(),
        "time": TIMES,
        "area": area,
    }


def _download_one(city: dict, year: int, block_name: str, months: list[str]) -> None:
    city_key = city["city_key"]
    label = city["label"]
    area = city["area"]

    out_name = f"era5_{city_key}_{year}_{block_name}_warm_season.nc"
    out_path = RAW_DIR / out_name

    request = _build_request(area=area, year=year, months=months)
    print(f"[{city_key}] Request {label} year={year} months={','.join(months)} -> {out_path}")
    client = cdsapi.Client()
    client.retrieve(DATASET, request, str(out_path))
    print(f"[{city_key}] Done {year} {block_name}")


def main() -> None:
    cdsapirc = Path.home() / ".cdsapirc"
    if not cdsapirc.exists():
        raise FileNotFoundError(
            "Missing CDS credentials file: ~/.cdsapirc\n"
            "Create it with:\n"
            "  url: https://cds.climate.copernicus.eu/api\n"
            "  key: <your_api_key>"
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    total_requests = len(CITIES) * len(YEARS) * len(MONTH_BLOCKS)
    print(
        f"Submitting {total_requests} CDS requests grouped by year. "
        "For each city-year, m01_03 and m11_12 run simultaneously."
    )

    for city in CITIES:
        city_key = city["city_key"]
        for year in YEARS:
            print(f"[{city_key}] Year {year}: submitting both month-block requests")
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(_download_one, city=city, year=year, block_name=block_name, months=months)
                    for block_name, months in MONTH_BLOCKS
                ]
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        print(f"Request failed: {exc}")

            if year != YEARS[-1]:
                print(f"[{city_key}] Year {year} complete. ")


if __name__ == "__main__":
    main()
