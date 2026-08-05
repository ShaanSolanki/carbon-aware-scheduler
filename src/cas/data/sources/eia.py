"""US EIA fuel-mix carbon intensity adapter (T1.3).

`api.eia.gov/v2/electricity/rto/fuel-type-data`, needs a free API key (blocker
B8). The EIA publishes **generation by fuel type**, not carbon intensity, so this
adapter *derives* intensity as the generation-weighted mean of per-fuel lifecycle
emission factors:

    intensity = sum(generation_f * factor_f) / sum(generation_f)

That derivation is the important thing to be honest about, and it drives three
design decisions:

1. **Every observation is `is_estimated=True`.** The UK API reports a settled
   intensity that the operator stands behind; this number is our arithmetic over
   published emission factors. Labelling it as measured would put an assumption
   into the thesis dressed as an observation (CONVENTIONS §10.4).
2. **The factors are stated assumptions**, recorded in `RESULTS-CONTRACT.md` §4
   with their source, and they carry the T6.5 sensitivity analysis. They are not
   tuning knobs.
3. **Fuel types we cannot attribute are excluded from the mean, not guessed.**
   Assigning `OTH` a gas-like factor would silently invent emissions; excluding it
   makes the number "the intensity of the generation we can attribute", which is a
   claim that survives being questioned. When too much of a period is
   unattributable the period is dropped rather than reported.

Two upstream mechanics are correctness traps, both pinned by tests:

* **The page cap.** `length` maxes at 5000 rows. Hourly data with ~8 fuel types is
  ~8 rows per hour, so a single page covers only ~26 days — a 3-month backfill
  that ignores `total` returns a quietly truncated series that looks like real
  data. This adapter paginates on `total`.
* **`end` is inclusive.** Asking for `end=T` returns the hour starting at `T`,
  which is outside the half-open `[start, end)` this codebase uses everywhere
  (ARCHITECTURE §4). The request asks for one hour less *and* the result is
  filtered — the same belt-and-braces the UK adapter needs at chunk boundaries.

⚠️ **Unverified against the live API.** No EIA key was available when this was
written (B8 open), so the fixtures are hand-authored from the published API
documentation rather than recorded from a real response (D-016). Two earlier
adapters had documented assumptions turn out wrong under probing (D-013, D-014,
D-015), so treat this adapter as unvalidated until `scripts/record_eia_fixtures.py`
has been run with a real key. In particular the **UTC period assumption** below is
documentation-derived and cannot be checked by any fixture test.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Final

import httpx
from pydantic import SecretStr
from tenacity.wait import WaitBaseT

from cas.core.errors import ConfigError, SourceUnavailableError
from cas.core.logging import get_logger
from cas.core.models import IntensityForecast, IntensityObservation
from cas.core.timeutil import ensure_utc
from cas.data.sources.http import JsonFetcher

log = get_logger(__name__)

BASE_URL: Final = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"

#: Regions this source serves are addressed as `US-<respondent>`, e.g.
#: `US-CISO`. The respondent code is passed straight through as a facet.
REGION_PREFIX: Final = "US-"

#: Rows per request. The API's documented maximum; also the reason pagination is
#: mandatory rather than optional.
MAX_PAGE_SIZE: Final = 5000

#: Refuses to loop forever if `total` and the returned rows ever disagree.
_MAX_PAGES: Final = 500

_API_TIME_FORMAT: Final = "%Y-%m-%dT%H"

#: **Documented assumption, not verified by probing.** The v2 `fuel-type-data`
#: endpoint is documented as publishing hourly periods in UTC (the local-time
#: series is a separate dataset). If this is wrong, every US series is shifted by
#: the respondent's UTC offset — which would still train a plausible-looking model.
#: Re-check the moment a key exists (D-016).
PERIOD_TZ: Final = UTC

#: Lifecycle emission factors in gCO₂eq/kWh, IPCC AR5 Annex III medians unless
#: noted. **Stated thesis assumptions** — recorded in RESULTS-CONTRACT §4, with a
#: sensitivity analysis at T6.5. Keyed by the EIA fuel-type code.
EMISSION_FACTORS_G_PER_KWH: Final[dict[str, float]] = {
    "COL": 820.0,  # coal, AR5 median
    "NG": 490.0,  # natural gas combined cycle, AR5 median
    "OIL": 650.0,  # petroleum — not in AR5; commonly cited lifecycle figure
    "NUC": 12.0,  # nuclear, AR5 median
    "WAT": 24.0,  # hydro, AR5 median
    "SUN": 48.0,  # utility-scale PV, AR5 median
    "WND": 11.0,  # onshore wind, AR5 median
    # Added after recording the real API (D-016): CISO reports ~700 MWh/h of
    # geothermal, roughly 3% of its mix. The first table, written from
    # documentation, had no `GEO` at all — so every US hour would have had 3% of
    # its generation silently unattributed.
    "GEO": 38.0,  # geothermal, AR5 median
}

#: Storage is not generation. Its emissions belong to whatever charged it, and its
#: reported value goes negative while charging, so including it would both
#: double-count and corrupt the weighted mean's denominator.
STORAGE_FUEL_TYPES: Final = frozenset({"PS", "BAT"})

#: Published as a genuine mixture with no attributable factor. Excluded rather
#: than guessed — see the module docstring.
UNATTRIBUTABLE_FUEL_TYPES: Final = frozenset({"OTH"})

#: Above this share of unattributable generation, the derived intensity stops
#: being a statement about the period and becomes a statement about the fuels that
#: happened to be labelled. Such periods are dropped, loudly.
DEFAULT_MAX_UNATTRIBUTED_SHARE: Final = 0.20


class EIASource:
    """Implements `CarbonSource` against the EIA v2 RTO fuel-mix dataset."""

    name = "eia"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        *,
        max_retries: int = 4,
        retry_wait: WaitBaseT | None = None,
        page_size: int = MAX_PAGE_SIZE,
        max_unattributed_share: float = DEFAULT_MAX_UNATTRIBUTED_SHARE,
        emission_factors: dict[str, float] | None = None,
    ) -> None:
        if not api_key.get_secret_value().strip():
            # Constructing a source that cannot authenticate would defer the
            # failure to the first poll, i.e. to production (CONVENTIONS §4).
            raise ConfigError(
                "eia source requires CAS_SOURCES__EIA_API_KEY; "
                "get a free key at https://www.eia.gov/opendata/register.php",
                source=self.name,
            )
        if not 1 <= page_size <= MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and the API's {MAX_PAGE_SIZE}-row limit, "
                f"got {page_size}"
            )
        if not 0.0 <= max_unattributed_share <= 1.0:
            raise ValueError(f"max_unattributed_share is a fraction, got {max_unattributed_share}")
        self._api_key = api_key
        self._page_size = page_size
        self._max_unattributed_share = max_unattributed_share
        # `is not None`, not truthiness — see the same note in electricitymaps.py.
        self._factors = (
            dict(emission_factors)
            if emission_factors is not None
            else dict(EMISSION_FACTORS_G_PER_KWH)
        )
        self._http = JsonFetcher(
            client, source_name=self.name, max_retries=max_retries, retry_wait=retry_wait
        )

    @property
    def supports_history(self) -> bool:
        """Hourly fuel-mix history reaches back to mid-2018."""
        return True

    def supports_region(self, region: str) -> bool:
        return _respondent(region) is not None

    # -- observations ------------------------------------------------------

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        """Derived intensity over `[start, end)`, one observation per hour."""
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        if end <= start:
            return []

        respondent = _respondent(region)
        if respondent is None:
            raise SourceUnavailableError(
                f"region {region!r} is not served by {self.name}; "
                f"US regions are addressed as {REGION_PREFIX}<respondent>",
                transient=False,
                region=region,
            )

        rows = await self._fetch_rows(respondent, start, end)

        # Generation per fuel, per hour. A dict keyed by timestamp collapses the
        # duplicate rows a page boundary can hand back.
        by_hour: dict[datetime, dict[str, float]] = {}
        for row in rows:
            period = _parse_period(row.get("period"))
            fuel = row.get("fueltype")
            value = _number(row.get("value"))
            if period is None or not isinstance(fuel, str) or value is None:
                continue
            if not start <= period < end:
                # `end` is inclusive upstream; drop what falls outside the
                # caller's half-open range.
                continue
            by_hour.setdefault(period, {})[fuel] = value

        series: list[IntensityObservation] = []
        dropped = 0
        for period in sorted(by_hour):
            observation = self._derive(region, period, by_hour[period])
            if observation is None:
                dropped += 1
                continue
            series.append(observation)

        if dropped:
            log.warning(
                "eia.periods_dropped",
                region=region,
                dropped=dropped,
                kept=len(series),
                reason="unattributable generation share above limit, or no attributable fuel",
                max_unattributed_share=self._max_unattributed_share,
            )
        log.debug(
            "eia.fetch_range",
            region=region,
            start=start.isoformat(),
            end=end.isoformat(),
            hours=len(series),
            rows=len(rows),
        )
        return series

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        """None — the EIA publishes no forward carbon-intensity forecast.

        Returning None is the honest answer. Deriving a "forecast" from a
        persistence rule here would make it look like an independent operator
        baseline in the T2.2 comparison, which it is not (RESULTS-CONTRACT §5).
        """
        return None

    # -- internals ---------------------------------------------------------

    async def _fetch_rows(
        self, respondent: str, start: datetime, end: datetime
    ) -> list[dict[str, Any]]:
        """Every row for the window, paginating on the API's `total`.

        Ignoring `total` is the trap: a request wider than ~26 days silently
        returns only its first 5000 rows and every downstream number is computed
        over a truncated series.
        """
        rows: list[dict[str, Any]] = []
        offset = 0
        for page in range(_MAX_PAGES):
            payload = await self._get(respondent, start, end, offset)
            response = payload.get("response")
            if not isinstance(response, dict):
                raise SourceUnavailableError(
                    f"{self.name} response has no 'response' object",
                    transient=False,
                    respondent=respondent,
                )
            _assert_hourly(response, respondent)

            data = response.get("data")
            if not isinstance(data, list):
                # A malformed `data` is a changed contract, not a short page.
                # Letting it fall through to the pagination check below would
                # report it as a transient stall and retry it forever.
                raise SourceUnavailableError(
                    f"unexpected response shape from {self.name}: 'data' is "
                    f"{type(data).__name__}, not a list",
                    transient=False,
                    respondent=respondent,
                )
            page_rows = [row for row in data if isinstance(row, dict)]
            rows.extend(page_rows)

            total = _number(response.get("total"))
            if not page_rows or total is None or len(rows) >= total:
                if total is not None and len(rows) < total:
                    # An empty page before `total` is reached means the upstream
                    # stopped short. Reporting a short series as complete is how a
                    # backfill gap becomes a plausible-looking flat spell.
                    raise SourceUnavailableError(
                        f"{self.name} returned {len(rows)} of {int(total)} rows for "
                        f"{respondent} then stopped paginating",
                        transient=True,
                        respondent=respondent,
                        rows=len(rows),
                        total=int(total),
                    )
                return rows
            offset += len(page_rows)
            log.debug(
                "eia.paginating",
                respondent=respondent,
                page=page + 1,
                fetched=len(rows),
                total=int(total),
            )

        raise SourceUnavailableError(
            f"{self.name} pagination exceeded {_MAX_PAGES} pages for {respondent}",
            transient=False,
            respondent=respondent,
        )

    async def _get(
        self, respondent: str, start: datetime, end: datetime, offset: int
    ) -> dict[str, Any]:
        params = {
            "api_key": self._api_key.get_secret_value(),
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": respondent,
            "start": _fmt(start),
            # Upstream `end` is inclusive, so ask for the last hour *inside* the
            # half-open range.
            "end": _fmt(end - timedelta(hours=1)),
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": self._page_size,
        }
        # `label` deliberately omits the query string: the URL carries the API key
        # and error messages are logged (CONVENTIONS §4).
        return await self._http.get_json(
            BASE_URL,
            params=params,
            label=f"eia fuel-type-data respondent={respondent} offset={offset}",
            require_key="response",
        )

    def _derive(
        self, region: str, period: datetime, generation: dict[str, float]
    ) -> IntensityObservation | None:
        """Generation-weighted intensity for one hour, or None if unattributable."""
        attributed_mwh = 0.0
        emissions = 0.0
        unattributed_mwh = 0.0

        for fuel, value in generation.items():
            if fuel in STORAGE_FUEL_TYPES:
                # Excluded entirely — not generation, and negative while charging.
                continue
            factor = self._factors.get(fuel)
            if factor is None:
                if fuel not in UNATTRIBUTABLE_FUEL_TYPES:
                    log.warning(
                        "eia.unknown_fuel_type",
                        region=region,
                        fueltype=fuel,
                        ts=period.isoformat(),
                        action="excluded from the weighted mean",
                    )
                unattributed_mwh += max(value, 0.0)
                continue
            if value < 0.0:
                # Negative output from a generating fuel is a data error, not
                # charging. Dropping it beats clamping it to zero, which would
                # quietly pull the mean toward the remaining fuels.
                log.warning(
                    "eia.negative_generation",
                    region=region,
                    fueltype=fuel,
                    value=value,
                    ts=period.isoformat(),
                )
                continue
            attributed_mwh += value
            emissions += value * factor

        total_mwh = attributed_mwh + unattributed_mwh
        if attributed_mwh <= 0.0 or total_mwh <= 0.0:
            return None
        if unattributed_mwh / total_mwh > self._max_unattributed_share:
            return None

        return IntensityObservation(
            region=region,
            ts=period,
            intensity_gco2_kwh=emissions / attributed_mwh,
            source=self.name,
            # Derived from published factors, never reported by an operator.
            is_estimated=True,
        )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _respondent(region: str) -> str | None:
    """`US-CISO` → `CISO`; anything else → None."""
    if not region.startswith(REGION_PREFIX):
        return None
    respondent = region[len(REGION_PREFIX) :].strip()
    return respondent.upper() or None


def _fmt(moment: datetime) -> str:
    return ensure_utc(moment).strftime(_API_TIME_FORMAT)


def _parse_period(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        return datetime.strptime(raw, _API_TIME_FORMAT).replace(tzinfo=PERIOD_TZ)
    except ValueError:
        return None


def _number(value: object) -> float | None:
    """EIA sends numbers as JSON strings; `total` too."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _assert_hourly(response: dict[str, Any], respondent: str) -> None:
    """Fail loudly if the upstream ever serves a different granularity.

    Daily rows parsed as hourly would put a day's generation on one hour and
    leave 23 hours missing — a shape the scheduler would happily optimise over.
    """
    frequency = response.get("frequency")
    if frequency is not None and frequency != "hourly":
        raise SourceUnavailableError(
            f"expected hourly data but upstream reported {frequency!r}; "
            "refusing to ingest a mis-aligned series",
            transient=False,
            respondent=respondent,
            frequency=frequency,
        )
