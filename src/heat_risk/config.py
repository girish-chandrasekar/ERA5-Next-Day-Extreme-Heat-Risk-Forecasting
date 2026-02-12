"""Configuration loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file safely and return a mapping."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML must be a mapping: {cfg_path}")
    return data


def _require_keys(payload: dict[str, Any], required: list[str], file_label: str) -> None:
    """Raise a helpful error if required keys are missing."""
    missing = [k for k in required if k not in payload]
    if missing:
        raise KeyError(f"{file_label} missing required key(s): {', '.join(missing)}")


def load_cities(path: str | Path) -> dict[str, Any]:
    """Load and validate city configuration."""
    payload = load_yaml(path)
    _require_keys(payload, ["cities"], "cities config")
    cities_raw = payload["cities"]
    if not isinstance(cities_raw, list):
        raise ValueError("'cities' must be a list")

    validated: list[dict[str, Any]] = []
    for idx, c in enumerate(cities_raw):
        if not isinstance(c, dict):
            raise ValueError(f"cities[{idx}] must be a mapping")

        _require_keys(c, ["label", "area"], f"cities[{idx}]")
        label = c.get("label")
        area = c.get("area")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"cities[{idx}].label must be a non-empty string")
        if not isinstance(area, list) or len(area) != 4:
            raise ValueError(f"cities[{idx}].area must be [north, west, south, east]")
        if not all(isinstance(v, (int, float)) for v in area):
            raise ValueError(f"cities[{idx}].area values must be numeric")

        validated.append({"label": label.strip(), "area": [float(v) for v in area]})

    return {"cities": validated}


def load_era5_request(path: str | Path) -> dict[str, Any]:
    """Load and validate ERA5 request configuration."""
    payload = load_yaml(path)
    required = ["dataset", "product_type", "format", "years", "months", "times", "variables"]
    _require_keys(payload, required, "era5 request config")

    dataset = payload["dataset"]
    product_type = payload["product_type"]
    file_format = payload["format"]
    years = payload["years"]
    months = payload["months"]
    times = payload["times"]
    variables = payload["variables"]

    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("'dataset' must be a non-empty string")
    if not isinstance(product_type, str) or not product_type.strip():
        raise ValueError("'product_type' must be a non-empty string")
    if not isinstance(file_format, str) or not file_format.strip():
        raise ValueError("'format' must be a non-empty string")
    if not isinstance(years, list) or not all(isinstance(y, int) for y in years):
        raise ValueError("'years' must be a list of integers")
    if not isinstance(months, list) or not all(isinstance(m, str) for m in months):
        raise ValueError("'months' must be a list of strings")
    if not isinstance(times, list) or not all(isinstance(t, str) for t in times):
        raise ValueError("'times' must be a list of strings in HH:MM format")
    if not isinstance(variables, list) or not all(isinstance(v, str) and v for v in variables):
        raise ValueError("'variables' must be a list of non-empty strings")

    month_re = re.compile(r"^(0[1-9]|1[0-2])$")
    if not all(month_re.match(m) for m in months):
        raise ValueError("All 'months' entries must use MM format, e.g. '01'")

    time_re = re.compile(r"^([01][0-9]|2[0-3]):[0-5][0-9]$")
    if not all(time_re.match(t) for t in times):
        raise ValueError("All 'times' entries must use HH:MM format, e.g. '13:00'")

    return {
        "dataset": dataset.strip(),
        "product_type": product_type.strip(),
        "format": file_format.strip(),
        "years": [int(y) for y in years],
        "months": [str(m) for m in months],
        "times": [str(t) for t in times],
        "variables": [str(v) for v in variables],
    }


def project_root() -> Path:
    """Return project root path."""
    return Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    root = project_root()
    cities_cfg = root / "configs" / "cities.yaml"
    request_cfg = root / "configs" / "era5_request.yaml"

    cities = load_cities(cities_cfg)
    req = load_era5_request(request_cfg)

    # Minimal self-checks (intentionally lightweight, no test framework).
    assert "cities" in cities and isinstance(cities["cities"], list)
    assert len(cities["cities"]) > 0
    assert req["dataset"] == "reanalysis-era5-single-levels"
    assert len(req["years"]) > 0
    assert len(req["variables"]) > 0

    print(f"Config self-check passed: {len(cities['cities'])} cities, {len(req['years'])} years.")
