"""Record Open-Meteo responses as committed test fixtures.

    uv run python scripts/record_openmeteo_fixtures.py

Same policy as the UK recorder: captured once, committed, replayed with respx, so
no test touches the network (CONVENTIONS §5).

Facts established by probing (2026-08-05), each of which the adapter and its tests
depend on:

* **`wind_speed_10m` is km/h by default.** `wind_speed_unit=ms` is mandatory — the
  domain field is `wind_mps`, and a silent 3.6x error in a model feature is the
  kind of bug that produces a plausible-looking but wrong forecast.
* **The archive's upper bound is TODAY, not "5 days ago".** Asking beyond it
  returns 400 naming the allowed range (`1940-01-01 to <today>`). The harness
  assumed a ~5-day lag; the real seam is the current UTC date. Recorded in D-014.
* Both endpoints accept explicit `start_date`/`end_date`, which is used in
  preference to `past_days`/`forecast_days` so a request is reproducible rather
  than relative to when it ran.
* The forecast endpoint will also serve past days, so an archive+forecast stitch
  can overlap and must de-duplicate by hour.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "openmeteo"

# UK centroid, matching the region mapping in the adapter.
LAT, LON = 54.0, -2.0

HOURLY = "wind_speed_10m,shortwave_radiation,temperature_2m"
COMMON = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": HOURLY,
    "timezone": "UTC",
    "wind_speed_unit": "ms",
}

# The tests freeze "now" at 2026-08-05T04:30Z, so these ranges sit either side of
# that seam deterministically.
REQUESTS: list[tuple[str, str, dict[str, Any]]] = [
    # A wholly historical range — the plain archive path.
    (
        "archive_range.json",
        ARCHIVE_URL,
        {**COMMON, "start_date": "2026-07-01", "end_date": "2026-07-03"},
    ),
    # The archive half of a range that spans the seam: up to and including today.
    (
        "seam_archive.json",
        ARCHIVE_URL,
        {**COMMON, "start_date": "2026-08-04", "end_date": "2026-08-05"},
    ),
    # The forecast half of that same range, deliberately overlapping the archive
    # by one day so the de-duplication path is exercised.
    (
        "seam_forecast.json",
        FORECAST_URL,
        {**COMMON, "start_date": "2026-08-05", "end_date": "2026-08-07"},
    ),
    # A wholly future range — the plain forecast path.
    (
        "forecast_range.json",
        FORECAST_URL,
        {**COMMON, "start_date": "2026-08-06", "end_date": "2026-08-07"},
    ),
]


def record(name: str, url: str, params: dict[str, Any], client: httpx.Client) -> None:
    response = client.get(url, params=params)
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    target = OUT / name
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    hours = len(payload.get("hourly", {}).get("time", []))
    units = payload.get("hourly_units", {}).get("wind_speed_10m")
    print(f"{name}: {hours} hours, wind unit {units!r}, {target.stat().st_size // 1024} KiB")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, headers={"Accept": "application/json"}) as client:
        for name, url, params in REQUESTS:
            record(name, url, params, client)
    print(f"\nwrote {len(REQUESTS)} fixtures to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
