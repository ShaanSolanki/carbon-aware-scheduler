"""Open-Meteo weather adapter (T1.2).

Keyless, and the reason leakage-free training is possible at all: it serves both
a historical archive and a forward forecast, so a feature computed for time `t`
can use only what was actually knowable at `t`.

Three things established by probing the API (2026-08-05), each one a trap:

1. **`wind_speed_10m` is km/h by default.** The domain field is `wind_mps`, so
   `wind_speed_unit=ms` is sent on every request. A silent 3.6x error in a model
   feature produces a forecast that looks plausible and is wrong — the worst
   failure mode available here.
2. **The archive's upper bound is TODAY, not "five days ago."** Asking beyond it
   returns 400 naming the allowed range. The build harness assumed a ~5-day lag;
   the real seam is the current UTC date (D-014). Getting this wrong in the other
   direction would leave a five-day hole in the most recent data — exactly the
   data the live scheduler runs on.
3. **The forecast endpoint also serves past days,** so an archive+forecast stitch
   overlaps. The seam is de-duplicated by hour rather than assumed disjoint.

Weather is a model *feature*, never an input to the counterfactual, so a gap here
degrades accuracy rather than corrupting a reported saving. The model has a
calendar-only fallback variant for exactly that reason (ARCHITECTURE §11).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import WaitBaseT

from cas.core.errors import SourceUnavailableError
from cas.core.logging import get_logger
from cas.core.models import WeatherObservation
from cas.core.timeutil import ensure_utc, utcnow

log = get_logger(__name__)

ARCHIVE_URL: Final = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL: Final = "https://api.open-meteo.com/v1/forecast"

#: Requested hourly variables. `shortwave_radiation` stands in for solar output;
#: Open-Meteo publishes no direct PV figure and this is the standard proxy.
HOURLY_VARIABLES: Final = ("wind_speed_10m", "shortwave_radiation", "temperature_2m")

#: Mandatory. See the module docstring — the default is km/h.
WIND_SPEED_UNIT: Final = "ms"

RETRYABLE_STATUS: Final = frozenset({429, 500, 502, 503, 504})

#: Default region centroids, used when configuration supplies none. Overridable
#: via `CAS_SOURCES__REGION_CENTROIDS`; a single point per region is a documented
#: simplification for a region-wide grid.
DEFAULT_CENTROIDS: Final[dict[str, tuple[float, float]]] = {
    "UK": (54.0, -2.0),
    "IN": (22.0, 79.0),
}


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, SourceUnavailableError):
        return exc.transient
    return isinstance(exc, httpx.TransportError)


class OpenMeteoSource:
    """Implements `WeatherSource`, stitching the archive and forecast endpoints."""

    name = "open-meteo"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        centroids: dict[str, tuple[float, float]] | None = None,
        max_retries: int = 4,
        retry_wait: WaitBaseT | None = None,
    ) -> None:
        self._client = client
        self._centroids = dict(centroids) if centroids else dict(DEFAULT_CENTROIDS)
        self._max_retries = max_retries
        self._retry_wait: WaitBaseT = (
            retry_wait if retry_wait is not None else wait_exponential_jitter(initial=0.5, max=10.0)
        )

    def supports_region(self, region: str) -> bool:
        return region in self._centroids

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[WeatherObservation]:
        """Hourly weather over `[start, end)`, stitched across the archive seam.

        Requests whole days from the upstream (both endpoints are day-granular)
        and then trims to the requested half-open interval.
        """
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        if end <= start:
            return []

        centroid = self._centroids.get(region)
        if centroid is None:
            raise SourceUnavailableError(
                f"no centroid configured for region {region!r}; set CAS_SOURCES__REGION_CENTROIDS",
                transient=False,
                region=region,
            )

        # Both endpoints are inclusive of end_date, so the last day we need is the
        # day containing the final instant *before* `end` — a range ending exactly
        # at midnight must not pull in the following day.
        first_day = start.date()
        last_day = (end - timedelta(microseconds=1)).date()
        seam = utcnow().date()

        by_ts: dict[datetime, WeatherObservation] = {}
        for url, from_day, to_day in self._plan(first_day, last_day, seam):
            payload = await self._get(url, centroid, from_day, to_day)
            for observation in _parse(payload, region):
                if start <= observation.ts < end:
                    by_ts[observation.ts] = observation

        series = [by_ts[ts] for ts in sorted(by_ts)]
        log.debug(
            "open_meteo.fetch_range",
            region=region,
            start=start.isoformat(),
            end=end.isoformat(),
            hours=len(series),
            seam=seam.isoformat(),
        )
        return series

    @staticmethod
    def _plan(first_day: date, last_day: date, seam: date) -> list[tuple[str, date, date]]:
        """Which endpoints to call, and for which day ranges.

        The archive covers days up to and including `seam` (today); the forecast
        covers the rest. A range straddling the seam produces both calls, and they
        may overlap — `fetch_range` de-duplicates.
        """
        plan: list[tuple[str, date, date]] = []
        if first_day <= seam:
            plan.append((ARCHIVE_URL, first_day, min(last_day, seam)))
        if last_day > seam:
            plan.append((FORECAST_URL, max(first_day, seam), last_day))
        return plan

    async def _get(
        self, url: str, centroid: tuple[float, float], from_day: date, to_day: date
    ) -> dict[str, Any]:
        latitude, longitude = centroid
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(HOURLY_VARIABLES),
            "timezone": "UTC",
            "wind_speed_unit": WIND_SPEED_UNIT,
            "start_date": from_day.isoformat(),
            "end_date": to_day.isoformat(),
        }

        attempts = self._max_retries + 1
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=self._retry_wait,
            retry=retry_if_exception(_is_transient),
            reraise=True,
        ):
            with attempt:
                return await self._request(url, params)
        raise AssertionError("unreachable: AsyncRetrying either returns or raises")

    async def _request(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.get(url, params=params)
        except httpx.TransportError as exc:
            raise SourceUnavailableError(
                f"transport failure calling {url}: {exc}", transient=True, url=url
            ) from exc

        if response.status_code in RETRYABLE_STATUS:
            raise SourceUnavailableError(
                f"{self.name} returned {response.status_code}",
                transient=True,
                status=response.status_code,
                url=url,
            )
        if response.status_code >= 400:
            raise SourceUnavailableError(
                f"{self.name} returned {response.status_code}: {response.text[:200]}",
                transient=False,
                status=response.status_code,
                url=url,
            )

        payload: Any = response.json()
        if not isinstance(payload, dict) or "hourly" not in payload:
            raise SourceUnavailableError(
                f"unexpected response shape from {url}", transient=False, url=url
            )
        _assert_units(payload, url)
        return payload


def _assert_units(payload: dict[str, Any], url: str) -> None:
    """Fail loudly if the upstream ever stops honouring `wind_speed_unit=ms`.

    Silently ingesting km/h as m/s would inflate every wind feature by 3.6x and
    the model would still train, still validate, and still be wrong. Cheap check,
    expensive failure.
    """
    units = payload.get("hourly_units")
    if not isinstance(units, dict):
        return
    wind_unit = units.get("wind_speed_10m")
    if wind_unit is not None and wind_unit != "m/s":
        raise SourceUnavailableError(
            f"expected wind speed in m/s but upstream reported {wind_unit!r}; "
            "refusing to ingest a mis-scaled feature",
            transient=False,
            url=url,
            wind_unit=wind_unit,
        )


def _parse(payload: dict[str, Any], region: str) -> list[WeatherObservation]:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        return []

    times = hourly.get("time")
    if not isinstance(times, list):
        return []

    winds = _column(hourly, "wind_speed_10m", len(times))
    solar = _column(hourly, "shortwave_radiation", len(times))
    temps = _column(hourly, "temperature_2m", len(times))

    observations: list[WeatherObservation] = []
    for index, raw_time in enumerate(times):
        moment = _parse_hour(raw_time)
        if moment is None:
            continue
        observations.append(
            WeatherObservation(
                region=region,
                ts=moment,
                # Individually optional: a partial record is more useful than
                # none, and the model tolerates missing drivers.
                wind_mps=_number(winds[index]),
                solar_irradiance_wm2=_number(solar[index]),
                temp_c=_number(temps[index]),
                source=OpenMeteoSource.name,
            )
        )
    return observations


def _column(hourly: dict[str, Any], key: str, length: int) -> list[Any]:
    """A variable's values, padded so a short or absent column cannot IndexError."""
    values = hourly.get(key)
    if not isinstance(values, list):
        return [None] * length
    if len(values) < length:
        return [*values, *([None] * (length - len(values)))]
    return values


def _parse_hour(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        # Open-Meteo emits naive local time; `timezone=UTC` is requested, so the
        # values are UTC and are labelled as such here rather than assumed later.
        return datetime.fromisoformat(raw).replace(tzinfo=UTC)
    except ValueError:
        return None


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
