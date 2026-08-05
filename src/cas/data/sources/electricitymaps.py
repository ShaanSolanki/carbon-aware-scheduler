"""Electricity Maps adapter (T1.3) — optional, never a hard dependency.

`api.electricitymap.org/v3`, key-gated (blocker B9). Its appeal is coverage: it
serves ~200 zones where the UK operator serves one country, which is what would
make a multi-region claim cheap. Its problem is the licence — historical access
(`past-range`) is a paid feature, and history is what training and evaluation
need (D-001).

So this adapter is deliberately built to be **optional in a way the type system
and the tests can see**:

* `supports_history` is **False until a paid tier is confirmed** by an explicit
  probe. Backfill and evaluation refuse a source whose history support is False,
  which means a free-tier key can never quietly produce the short series behind a
  results table.
* The probe is an `async` method, not a property. A property that made a network
  call would be a landmine — `if source.supports_history:` in a loop would issue
  requests nobody can see at a call site that looks free.
* Nothing in the build imports this module by necessity. The registry only
  constructs it when a region is explicitly mapped to it *and* a key exists.

`isEstimated` comes straight from the upstream, which is better than the UK
adapter's situation — there, estimated-ness had to be inferred from a null field.

⚠️ **Unverified against the live API.** No key was available when this was written
(B9 open), so fixtures are hand-authored from the published v3 documentation
rather than recorded (D-016). Treat as unvalidated until a real key exists.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Final

import httpx
from pydantic import SecretStr
from tenacity.wait import WaitBaseT

from cas.core.errors import ConfigError, SourceUnavailableError
from cas.core.logging import get_logger
from cas.core.models import IntensityForecast, IntensityObservation
from cas.core.timeutil import ensure_utc, utcnow
from cas.data.sources.http import JsonFetcher

log = get_logger(__name__)

BASE_URL: Final = "https://api.electricitymap.org/v3"

LATEST_PATH: Final = "/carbon-intensity/latest"
HISTORY_PATH: Final = "/carbon-intensity/history"
PAST_RANGE_PATH: Final = "/carbon-intensity/past-range"
FORECAST_PATH: Final = "/carbon-intensity/forecast"

#: Statuses the upstream uses to say "your key does not cover this endpoint".
#: Distinguishing them from a real outage is the whole tier-detection mechanism:
#: a 403 must downgrade capability, not trigger four retries.
_TIER_DENIED_STATUS: Final = frozenset({401, 402, 403})

#: `/history` is documented as the most recent 24 hours. Named so the free-tier
#: path cannot be mistaken for arbitrary history.
HISTORY_WINDOW_H: Final = 24

#: Region → Electricity Maps zone. The zone codes are theirs, not ours: the UK's
#: national grid is `GB`, not `UK`. Overridable, and documented as a mapping
#: rather than hidden in string manipulation.
DEFAULT_ZONES: Final[dict[str, str]] = {"UK": "GB", "IN": "IN"}

#: Our UK and EIA intensities are both lifecycle figures. Ingesting direct-only
#: (combustion) factors alongside them would make a cross-region results table
#: compare two different quantities while every number still looked reasonable.
DEFAULT_REQUIRED_FACTOR_TYPE: Final = "lifecycle"


class ElectricityMapsSource:
    """Implements `CarbonSource` against Electricity Maps v3."""

    name = "electricitymaps"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        *,
        max_retries: int = 4,
        retry_wait: WaitBaseT | None = None,
        zones: dict[str, str] | None = None,
        required_factor_type: str | None = DEFAULT_REQUIRED_FACTOR_TYPE,
    ) -> None:
        if not api_key.get_secret_value().strip():
            raise ConfigError(
                "electricitymaps source requires CAS_SOURCES__ELECTRICITYMAPS_API_KEY",
                source=self.name,
            )
        self._api_key = api_key
        # `is not None`, not truthiness: an explicitly empty mapping means "no
        # zones", and silently substituting the defaults for it would make a
        # deliberate restriction look like it had been ignored.
        self._zones = dict(zones) if zones is not None else dict(DEFAULT_ZONES)
        self._required_factor_type = required_factor_type
        # None = not probed yet. Kept tri-state so "we have not asked" is never
        # confused with "we asked and the answer was no".
        self._paid_tier: bool | None = None
        self._http = JsonFetcher(
            client, source_name=self.name, max_retries=max_retries, retry_wait=retry_wait
        )

    @property
    def supports_history(self) -> bool:
        """False until `detect_history_support()` confirms a paid tier.

        Defaulting to False is the safe direction: an unprobed source is treated
        as live-only, so nothing that needs history can pick it up by accident.
        """
        return self._paid_tier is True

    def supports_region(self, region: str) -> bool:
        return region in self._zones

    async def detect_history_support(self) -> bool:
        """Probe `past-range` once and cache the answer.

        Deliberately explicit: capability detection costs a request, so it happens
        where a caller can see it (registry startup, or a collector's first tick),
        not behind an attribute access.
        """
        if self._paid_tier is not None:
            return self._paid_tier

        zone = next(iter(self._zones.values()), None)
        if zone is None:
            self._paid_tier = False
            return False

        now = utcnow()
        try:
            await self._get(
                PAST_RANGE_PATH,
                {"zone": zone, "start": _fmt(now), "end": _fmt(now)},
                require_key=None,
            )
        except SourceUnavailableError as exc:
            if _is_tier_denied(exc):
                self._paid_tier = False
                log.info(
                    "electricitymaps.tier_detected",
                    tier="free",
                    zone=zone,
                    effect="history unavailable; live-only, cannot back training or evaluation",
                )
                return False
            raise

        self._paid_tier = True
        log.info("electricitymaps.tier_detected", tier="paid", zone=zone)
        return True

    # -- observations ------------------------------------------------------

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        """Observations over `[start, end)` — paid tier only.

        Never returns a partial series. A free-tier key raises instead, because a
        short series that looks complete is the failure mode that reaches the
        thesis (CONVENTIONS §10.5).
        """
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        if end <= start:
            return []
        zone = self._zone(region)

        try:
            payload = await self._get(
                PAST_RANGE_PATH,
                {"zone": zone, "start": _fmt(start), "end": _fmt(end)},
                require_key=None,
            )
        except SourceUnavailableError as exc:
            if _is_tier_denied(exc):
                self._paid_tier = False
                raise SourceUnavailableError(
                    f"{self.name} history requires a paid tier (upstream refused "
                    f"past-range for zone {zone}); this source is live-only, use "
                    "uk_nationalgrid or eia for history",
                    transient=False,
                    region=region,
                    zone=zone,
                ) from exc
            raise

        self._paid_tier = True
        observations = self._parse_series(payload, region, zone)
        return [obs for obs in sorted(observations, key=lambda o: o.ts) if start <= obs.ts < end]

    async def fetch_recent(self, region: str) -> list[IntensityObservation]:
        """The most recent `HISTORY_WINDOW_H` hours — available on the free tier.

        Separate from `fetch_range` on purpose. This is what a free-tier key can
        honestly serve, and naming the window in the method's contract stops it
        from being mistaken for arbitrary history.
        """
        zone = self._zone(region)
        payload = await self._get(HISTORY_PATH, {"zone": zone}, require_key=None)
        return sorted(self._parse_series(payload, region, zone), key=lambda o: o.ts)

    async def fetch_latest(self, region: str) -> IntensityObservation | None:
        """The single most recent value. The free tier's core capability."""
        zone = self._zone(region)
        payload = await self._get(LATEST_PATH, {"zone": zone}, require_key=None)
        return self._parse_point(payload, region, zone)

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        """The upstream's forward forecast, or None when the tier excludes it.

        None rather than an exception: a missing baseline degrades the evaluation
        chapter, it does not break the scheduler, and `fetch_forecast` is
        documented as optional for every source.
        """
        zone = self._zone(region)
        issued = utcnow()
        try:
            payload = await self._get(FORECAST_PATH, {"zone": zone}, require_key=None)
        except SourceUnavailableError as exc:
            if _is_tier_denied(exc):
                log.info(
                    "electricitymaps.forecast_unavailable",
                    zone=zone,
                    reason="tier does not include the forecast endpoint",
                )
                return None
            raise

        forecasts: list[IntensityForecast] = []
        for record in _records(payload, ("forecast", "data", "history")):
            ts = _parse_dt(record.get("datetime"))
            value = _number(record.get("carbonIntensity"))
            if ts is None or value is None or ts < issued:
                continue
            forecasts.append(
                IntensityForecast(
                    region=region,
                    ts_issued=issued,
                    ts_target=ts,
                    intensity_gco2_kwh=value,
                    source=self.name,
                )
            )
        return forecasts

    # -- internals ---------------------------------------------------------

    def _zone(self, region: str) -> str:
        zone = self._zones.get(region)
        if zone is None:
            raise SourceUnavailableError(
                f"no Electricity Maps zone configured for region {region!r}",
                transient=False,
                region=region,
            )
        return zone

    async def _get(
        self, path: str, params: dict[str, Any], *, require_key: str | None
    ) -> dict[str, Any]:
        # The token goes in a header, never a query parameter — a URL ends up in
        # logs, error messages and proxy access logs (CONVENTIONS §4).
        return await self._http.get_json(
            f"{BASE_URL}{path}",
            params=params,
            headers={"auth-token": self._api_key.get_secret_value()},
            label=f"{path} zone={params.get('zone')}",
            require_key=require_key,
        )

    def _parse_series(
        self, payload: dict[str, Any], region: str, zone: str
    ) -> list[IntensityObservation]:
        observations: list[IntensityObservation] = []
        for record in _records(payload, ("data", "history")):
            observation = self._parse_point(record, region, zone)
            if observation is not None:
                observations.append(observation)
        return observations

    def _parse_point(
        self, record: dict[str, Any], region: str, zone: str
    ) -> IntensityObservation | None:
        ts = _parse_dt(record.get("datetime"))
        value = _number(record.get("carbonIntensity"))
        if ts is None or value is None:
            return None
        self._assert_factor_type(record, zone)
        return IntensityObservation(
            region=region,
            ts=ts,
            intensity_gco2_kwh=value,
            source=self.name,
            # The upstream states this outright, which is better than inferring it.
            is_estimated=bool(record.get("isEstimated", False)),
        )

    def _assert_factor_type(self, record: dict[str, Any], zone: str) -> None:
        if self._required_factor_type is None:
            return
        reported = record.get("emissionFactorType")
        if reported is not None and reported != self._required_factor_type:
            raise SourceUnavailableError(
                f"expected {self._required_factor_type} emission factors but zone {zone} "
                f"reports {reported!r}; mixing bases would make cross-region intensities "
                "incomparable",
                transient=False,
                zone=zone,
                emission_factor_type=reported,
            )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _is_tier_denied(exc: SourceUnavailableError) -> bool:
    """Whether the upstream refused because of the key's tier, not an outage.

    These statuses are outside `RETRYABLE_STATUS`, so they arrive here already
    classified non-transient — no retry budget is spent discovering a licence
    boundary.
    """
    return exc.context.get("status") in _TIER_DENIED_STATUS


def _records(payload: dict[str, Any], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Series records from whichever documented key the endpoint uses.

    `latest` returns a bare object, `history` uses `history`, `past-range` uses
    `data`. Accepting all three keeps one parser instead of three near-copies.
    """
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return [record for record in value if isinstance(record, dict)]
    return []


def _fmt(moment: datetime) -> str:
    return ensure_utc(moment).isoformat().replace("+00:00", "Z")


def _parse_dt(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return ensure_utc(parsed)


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None
