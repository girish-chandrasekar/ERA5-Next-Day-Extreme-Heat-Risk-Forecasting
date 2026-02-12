"""ERA5 download routines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cdsapi
from tqdm import tqdm


def _city_slug(label: str) -> str:
    return label.strip().lower().replace(" ", "_")


def build_cds_city_request(req: dict[str, Any], area: list[float]) -> dict[str, Any]:
    """Convert validated config + city area into a complete CDS request mapping.

    Returns a mapping that includes ``dataset`` plus all payload fields needed by
    ``cdsapi.Client().retrieve(...)``.
    """
    required = ["dataset", "product_type", "format", "years", "months", "times", "variables"]
    missing = [k for k in required if k not in req]
    if missing:
        raise KeyError(f"ERA5 request config missing key(s): {', '.join(missing)}")
    if len(area) != 4:
        raise ValueError("city area must have 4 values: [north, west, south, east]")

    raw_days = req.get("days", [f"{d:02d}" for d in range(1, 32)])
    days = [f"{int(d):02d}" for d in raw_days]

    return {
        "dataset": str(req["dataset"]),
        "product_type": req["product_type"],
        "format": req["format"],
        "variable": req["variables"],
        "year": [str(y) for y in req["years"]],
        "month": req["months"],
        "day": days,
        "time": req["times"],
        "area": area,
    }


def request_for_single_year(req: dict[str, Any], year: int) -> dict[str, Any]:
    """Return a copy of request config narrowed to one year only."""
    if year not in req.get("years", []):
        raise ValueError(f"Year {year} is not present in request config years")
    req_one_year = dict(req)
    req_one_year["years"] = [int(year)]
    return req_one_year


def download_city_era5(
    city_key: str,
    city_label: str,
    area: list[float],
    req: dict[str, Any],
    out_path: str,
    overwrite: bool = False,
) -> None:
    """Download ERA5 for one city as a NetCDF file.

    The file is skipped when already present unless ``overwrite=True``.
    """
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not overwrite:
        print(f"[{city_key}] Skip {city_label}: already exists -> {target}")
        return

    request = build_cds_city_request(req=req, area=area)
    dataset = request["dataset"]
    payload = {k: v for k, v in request.items() if k != "dataset"}

    print(f"[{city_key}] Download {city_label} -> {target}")
    client = cdsapi.Client()
    client.retrieve(dataset, payload, str(target))
    print(f"[{city_key}] Done {city_label}")


def download_by_city(
    cities: list[dict[str, Any]], req: dict[str, Any], out_dir: Path, force: bool = False
) -> list[Path]:
    """Download one ERA5 file per city."""
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for city in tqdm(cities, desc="Downloading ERA5", unit="city"):
        file_name = (
            f"era5_{_city_slug(str(city['label']))}_{min(req['years'])}_{max(req['years'])}_warm_season.nc"
        )
        out_path = out_dir / file_name
        outputs.append(out_path)

        if out_path.exists() and not force:
            print(f"Skipping existing file: {out_path}")
            continue

        download_city_era5(
            city_key=_city_slug(str(city["label"])),
            city_label=str(city["label"]),
            area=list(city["area"]),
            req=req,
            out_path=str(out_path),
            overwrite=force,
        )

    return outputs
