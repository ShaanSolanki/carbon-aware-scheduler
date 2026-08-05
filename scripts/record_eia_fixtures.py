"""Record EIA responses as committed test fixtures — **when a key exists**.

    CAS_SOURCES__EIA_API_KEY=<key> uv run python scripts/record_eia_fixtures.py

Unlike the UK and Open-Meteo recorders, this one has **never been run**: no EIA
key was available when the adapter was written (blocker B8), so the fixtures in
`tests/fixtures/eia/` were hand-authored from the published documentation instead
(D-016). This script exists so that stops being true the moment a key arrives.

Run it and **review the diff**. On the two adapters that were recorded, probing
contradicted the written assumptions four times (D-013, D-014, D-015). The two
things to look at hardest:

1. **`period` timezone.** `eia.py` assumes UTC, from documentation alone. If the
   real periods are local to the respondent, every US series is shifted by that
   offset and the model still trains happily.
2. **The `fueltype` set.** Any code absent from `EMISSION_FACTORS_G_PER_KWH` is
   excluded from the derived intensity, so a new code silently shrinks the share
   of the mix being attributed. Update `RESULTS-CONTRACT.md` §4 if the set differs.

The key is read from the environment and **stripped from every recorded URL**
before anything is written, so no fixture can carry a credential (CONVENTIONS §4).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "eia"

#: Matches the fixture windows the tests assert against, so a re-recording lands
#: on the same hours rather than quietly changing every expectation.
RESPONDENT = "CISO"

#: Rows CISO reports per hour: COL, GEO, NG, NUC, OIL, OTH, SUN, WAT, WND.
#: Recording confirmed nine, including `GEO`, which the first factor table missed.
ROWS_PER_HOUR = 9

REQUESTS: list[tuple[str, dict[str, Any]]] = [
    # One hour, full mix — the weighted-mean fixture.
    ("fuel_mix_hour.json", {"start": "2026-07-01T00", "end": "2026-07-01T00", "length": 5000}),
    # Three hours — the inclusive-`end` and sorting fixture.
    ("three_hours.json", {"start": "2026-07-01T00", "end": "2026-07-01T02", "length": 5000}),
    # The same three hours, one hour per page. `length=ROWS_PER_HOUR` forces
    # pagination over a window a single page could hold, which is the only way to
    # exercise the 5000-row cap without recording 26 days of data. One hour per page
    # also makes the page boundaries legible: each page is exactly one period, so a
    # dropped or duplicated page is visible as a missing or repeated hour rather than
    # as a partial fuel mix.
    (
        "page1.json",
        {"start": "2026-07-01T00", "end": "2026-07-01T02", "length": ROWS_PER_HOUR, "offset": 0},
    ),
    (
        "page2.json",
        {
            "start": "2026-07-01T00",
            "end": "2026-07-01T02",
            "length": ROWS_PER_HOUR,
            "offset": ROWS_PER_HOUR,
        },
    ),
    (
        "page3.json",
        {
            "start": "2026-07-01T00",
            "end": "2026-07-01T02",
            "length": ROWS_PER_HOUR,
            "offset": ROWS_PER_HOUR * 2,
        },
    ),
]


def _params(api_key: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": RESPONDENT,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        **extra,
    }


def _redact(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Remove anything that could echo the key back into a committed file.

    The EIA echoes the request in its response. A recorded fixture is committed
    and pushed, so this is not defensive — it is the difference between a fixture
    and a leaked credential.
    """
    text = json.dumps(payload)
    if api_key and api_key in text:
        text = text.replace(api_key, "REDACTED")
    cleaned: dict[str, Any] = json.loads(text)
    request = cleaned.get("request")
    if isinstance(request, dict):
        params = request.get("params")
        if isinstance(params, dict):
            params.pop("api_key", None)
    return cleaned


def record(name: str, extra: dict[str, Any], api_key: str, client: httpx.Client) -> None:
    response = client.get(BASE_URL, params=_params(api_key, extra))
    response.raise_for_status()
    payload: dict[str, Any] = _redact(response.json(), api_key)

    target = OUT / name
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    body = payload.get("response", {})
    rows = body.get("data", []) if isinstance(body, dict) else []
    periods = sorted({row.get("period") for row in rows if isinstance(row, dict)})
    fuels = sorted({row.get("fueltype") for row in rows if isinstance(row, dict)})
    print(
        f"{name}: {len(rows)} rows, total={body.get('total')!r}, "
        f"frequency={body.get('frequency')!r}, periods={periods}, fuels={fuels}"
    )


def main() -> int:
    api_key = os.environ.get("CAS_SOURCES__EIA_API_KEY", "").strip()
    if not api_key:
        print(
            "CAS_SOURCES__EIA_API_KEY is not set.\n"
            "Get a free key at https://www.eia.gov/opendata/register.php, then re-run.\n"
            "Until then the fixtures in tests/fixtures/eia/ stay hand-authored (D-016).",
            file=sys.stderr,
        )
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, headers={"Accept": "application/json"}) as client:
        for name, extra in REQUESTS:
            record(name, extra, api_key, client)

    print(
        f"\nwrote {len(REQUESTS)} fixtures to {OUT}\n"
        "Now: review the diff, check `period` for a timezone shift, check the fuel "
        "set against RESULTS-CONTRACT §4, and update D-016 with what you found."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
