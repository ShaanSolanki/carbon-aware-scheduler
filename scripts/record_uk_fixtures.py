"""Record UK National Grid API responses as committed test fixtures.

CONVENTIONS §5: no test ever touches the network. Real responses are captured
once, committed, and replayed with respx. This script is how they were captured —
kept in the repo so the fixtures are reproducible rather than the product of a
shell command nobody wrote down.

    uv run python scripts/record_uk_fixtures.py

Re-recording changes the data the tests assert against, so do it deliberately and
review the diff.

Facts about the API, established by probing it (2026-08-05):

* The maximum range per request is **31 days**; a longer one returns 400 with an
  explicit message. The adapter chunks at 14 days, comfortably under that.
* A request returns the settlement period **containing** `from`, so asking for
  `00:00Z` also yields the period starting `23:30Z` the previous day. A 14-day
  window therefore returns 673 periods, not 672. Stitching chunks without
  filtering to the requested half-open range would duplicate rows at every chunk
  boundary.
* `intensity.actual` is **null** for periods the operator has not settled yet;
  only `forecast` is present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

BASE = "https://api.carbonintensity.org.uk"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "uk"

# A fixed 40-day span, split the way the adapter splits it, so the chunking and
# stitching tests replay real chunk boundaries rather than invented ones.
CHUNKS = [
    ("2026-06-01T00:00Z", "2026-06-15T00:00Z"),
    ("2026-06-15T00:00Z", "2026-06-29T00:00Z"),
    ("2026-06-29T00:00Z", "2026-07-11T00:00Z"),
]

REQUESTS: list[tuple[str, str]] = [
    # Small window, for straightforward parsing tests.
    ("intensity_short.json", f"{BASE}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"),
    # The forward forecast the thesis uses as its strongest baseline (D-002).
    # Contains null actuals for unsettled periods.
    ("forecast_fw48h.json", f"{BASE}/intensity/2026-08-05T03:00Z/fw48h"),
    # Regional breakdown.
    ("regional_short.json", f"{BASE}/regional/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"),
]
REQUESTS += [
    (f"intensity_chunk_{i}.json", f"{BASE}/intensity/{start}/{end}")
    for i, (start, end) in enumerate(CHUNKS, start=1)
]


def record(name: str, url: str, client: httpx.Client) -> None:
    response = client.get(url)
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    target = OUT / name
    # Sorted keys and a trailing newline so re-recording produces a reviewable
    # diff rather than a reshuffled blob.
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    count = len(payload.get("data", []))
    print(f"{name}: {count} records, {target.stat().st_size // 1024} KiB")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, headers={"Accept": "application/json"}) as client:
        for name, url in REQUESTS:
            record(name, url, client)
    print(f"\nwrote {len(REQUESTS)} fixtures to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
