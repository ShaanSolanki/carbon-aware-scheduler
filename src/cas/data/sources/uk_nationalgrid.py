"""UK National Grid ESO carbon intensity adapter (T1.1).

`api.carbonintensity.org.uk`, no API key. Primary source for the whole project
because it is the only keyless provider with enough history to train a model and
replay a week for evaluation (D-001).

Four properties of this API were established by probing it, and each one is a
correctness trap the tests pin down:

1. **A request returns the settlement period *containing* `from`.** Asking for
   `00:00Z` also yields the period starting `23:30Z` the previous day, so a
   14-day window returns 673 periods rather than 672. Stitching chunks without
   filtering to the requested half-open range duplicates a row at every chunk
   boundary — three spurious rows in a 40-day backfill, enough to skew a mean
   without ever looking obviously wrong.
2. **The maximum range per request is 31 days**, returning an explicit 400 beyond
   that. Chunking at 14 days stays comfortably inside it.
3. **`intensity.actual` is null for unsettled periods**, leaving only `forecast`.
4. **The regional endpoint has no `actual` at all** — regional values are always
   the operator's forecast. See D-013: this is why regional series are marked
   estimated unconditionally and must not back a counterfactual.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Final

import httpx
from tenacity.wait import WaitBaseT

from cas.core.errors import SourceUnavailableError
from cas.core.logging import get_logger
from cas.core.models import IntensityForecast, IntensityObservation
from cas.core.timeutil import ensure_utc, utcnow
from cas.data.sources.http import JsonFetcher

log = get_logger(__name__)

BASE_URL: Final = "https://api.carbonintensity.org.uk"

#: The API rejects ranges over 31 days. 14 leaves headroom and keeps any single
#: response small enough to parse without strain.
CHUNK_DAYS: Final = 14
API_MAX_RANGE_DAYS: Final = 31

#: Native settlement period length. Storage granularity for the whole project
#: (ARCHITECTURE §4).
PERIOD_MINUTES: Final = 30

#: `region` value that selects the national (GB) series.
NATIONAL_REGION: Final = "UK"

_API_TIME_FORMAT: Final = "%Y-%m-%dT%H:%MZ"


class UKNationalGridSource:
    """Implements `CarbonSource` against the UK National Grid ESO API."""

    name = "uk_nationalgrid"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        max_retries: int = 4,
        chunk_days: int = CHUNK_DAYS,
        retry_wait: WaitBaseT | None = None,
    ) -> None:
        if chunk_days < 1 or chunk_days > API_MAX_RANGE_DAYS:
            raise ValueError(
                f"chunk_days must be between 1 and the API's {API_MAX_RANGE_DAYS}-day "
                f"limit, got {chunk_days}"
            )
        self._chunk_days = chunk_days
        self._http = JsonFetcher(
            client, source_name=self.name, max_retries=max_retries, retry_wait=retry_wait
        )

    @property
    def supports_history(self) -> bool:
        """History reaches back to 2018 — the reason this source is primary."""
        return True

    def supports_region(self, region: str) -> bool:
        return region == NATIONAL_REGION or _regional_shortname(region) is not None

    # -- observations ------------------------------------------------------

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        """Observations over `[start, end)`, chunked and stitched.

        The result is sorted, de-duplicated, and contains nothing outside the
        requested range.
        """
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        if end <= start:
            return []
        if not self.supports_region(region):
            raise SourceUnavailableError(
                f"region {region!r} is not served by {self.name}",
                transient=False,
                region=region,
            )

        regional = region != NATIONAL_REGION
        # Keyed by timestamp so a boundary period returned by two adjacent chunks
        # collapses instead of being stored twice.
        by_ts: dict[datetime, IntensityObservation] = {}

        for chunk_start, chunk_end in self._chunks(start, end):
            payload = await self._get(self._range_path(chunk_start, chunk_end, regional=regional))
            for record in payload.get("data", []):
                observation = (
                    _parse_regional_record(record, region)
                    if regional
                    else _parse_national_record(record, self.name)
                )
                if observation is None:
                    continue
                # The API hands back the period containing `from`; drop anything
                # outside the caller's half-open range.
                if not start <= observation.ts < end:
                    continue
                by_ts[observation.ts] = observation

        series = [by_ts[ts] for ts in sorted(by_ts)]
        log.debug(
            "uk_nationalgrid.fetch_range",
            region=region,
            start=start.isoformat(),
            end=end.isoformat(),
            periods=len(series),
            chunks=len(self._chunks(start, end)),
        )
        return series

    # -- forecast ----------------------------------------------------------

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        """The operator's published forward 48h forecast.

        `ts_issued` is stamped now. Recording *when* a forecast was published is
        what makes the T2.2 baseline comparison leakage-free; without it the
        comparison is invalid and so is the results chapter (RESULTS-CONTRACT §2).
        """
        if region != NATIONAL_REGION:
            # The regional endpoint publishes forecasts too, but only for the
            # current window, not a forward series. Returning None is honest;
            # inventing one would corrupt a baseline.
            return None

        issued = utcnow()
        payload = await self._get(f"/intensity/{_fmt(issued)}/fw48h")

        forecasts: list[IntensityForecast] = []
        for record in payload.get("data", []):
            period_start = _period_start(record)
            value = _intensity(record).get("forecast")
            if period_start is None or value is None:
                continue
            if period_start < issued:
                # The leading period containing `issued` is already in the past.
                continue
            forecasts.append(
                IntensityForecast(
                    region=region,
                    ts_issued=issued,
                    ts_target=period_start,
                    intensity_gco2_kwh=float(value),
                    source=self.name,
                )
            )
        return forecasts

    # -- internals ---------------------------------------------------------

    def _chunks(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        width = timedelta(days=self._chunk_days)
        chunks: list[tuple[datetime, datetime]] = []
        cursor = start
        while cursor < end:
            chunks.append((cursor, min(cursor + width, end)))
            cursor += width
        return chunks

    @staticmethod
    def _range_path(start: datetime, end: datetime, *, regional: bool) -> str:
        prefix = "/regional/intensity" if regional else "/intensity"
        return f"{prefix}/{_fmt(start)}/{_fmt(end)}"

    async def _get(self, path: str) -> dict[str, Any]:
        """GET with exponential backoff and jitter on transient failures only."""
        return await self._http.get_json(f"{BASE_URL}{path}", label=path, require_key="data")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _fmt(moment: datetime) -> str:
    return ensure_utc(moment).strftime(_API_TIME_FORMAT)


def _intensity(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("intensity")
    return value if isinstance(value, dict) else {}


def _period_start(record: dict[str, Any]) -> datetime | None:
    raw = record.get("from")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.strptime(raw, _API_TIME_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None


def _parse_national_record(record: dict[str, Any], source: str) -> IntensityObservation | None:
    """Parse one national settlement period.

    `actual` is preferred; when the operator has not settled the period yet only
    `forecast` is present, and the row is marked estimated. Substituting the
    forecast keeps the series gap-free for the scheduler, which needs *a* value
    for every slot, while training and evaluation filter on `is_estimated` so the
    substitution never contaminates a reported number (D-013).
    """
    period_start = _period_start(record)
    if period_start is None:
        return None

    intensity = _intensity(record)
    actual = intensity.get("actual")
    if actual is not None:
        return IntensityObservation(
            region=NATIONAL_REGION,
            ts=period_start,
            intensity_gco2_kwh=float(actual),
            source=source,
            is_estimated=False,
        )

    forecast = intensity.get("forecast")
    if forecast is None:
        return None
    return IntensityObservation(
        region=NATIONAL_REGION,
        ts=period_start,
        intensity_gco2_kwh=float(forecast),
        source=source,
        is_estimated=True,
    )


def _parse_regional_record(record: dict[str, Any], region: str) -> IntensityObservation | None:
    """Parse one regional settlement period.

    Always `is_estimated=True`: the regional endpoint publishes no `actual` at
    all, so every regional value is the operator's own forecast (D-013).
    """
    period_start = _period_start(record)
    if period_start is None:
        return None

    wanted = _regional_shortname(region)
    for entry in record.get("regions", []):
        if not isinstance(entry, dict):
            continue
        shortname = entry.get("shortname")
        if not isinstance(shortname, str) or shortname.casefold() != wanted:
            continue
        value = _intensity(entry).get("forecast")
        if value is None:
            return None
        return IntensityObservation(
            region=region,
            ts=period_start,
            intensity_gco2_kwh=float(value),
            source=f"{UKNationalGridSource.name}:regional",
            is_estimated=True,
        )
    return None


#: Regions the API exposes, keyed by the case-folded `shortname` it returns.
#: Configured regions address them as `UK-<shortname>`, e.g. `UK-Scotland`.
_REGIONAL_PREFIX: Final = "UK-"


def _regional_shortname(region: str) -> str | None:
    if not region.startswith(_REGIONAL_PREFIX):
        return None
    shortname = region[len(_REGIONAL_PREFIX) :].strip()
    return shortname.casefold() or None
