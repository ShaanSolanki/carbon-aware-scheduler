"""The collector service (T1.4, M1).

An async loop that polls every configured region and stores what it finds. The
whole design follows from one rule in ARCHITECTURE §11: **a source being down must
never stop the collector.** Everything else is a consequence.

* Each poll re-reads `[now - lookback, now)` rather than only new periods. That
  overlap is deliberate — the UK operator replaces an unsettled `forecast` with an
  `actual` hours later, so re-reading is how an estimated row becomes settled. It
  only works because the repository corrects rather than duplicates (CONVENTIONS §7).
* A per-source breaker stops the loop from spending a retry budget rediscovering a
  known outage on every tick.
* A failure in one region is logged and the loop moves on. Nothing raises out of
  `poll_once`; the report it returns is what the caller inspects.

**One distinction worth reading the code for:** a breaker failure is recorded only
when the *source* failed. A database error is logged loudly but does not count
against the source, because crediting a Postgres outage to the UK API would open
every breaker and leave the collector refusing to poll for a cooldown after the
database came back — an outage extended by its own recovery mechanism.

Serving stale data during an outage belongs to the read side, not here: this
service only writes. `IntensityProvider` (T1.6) is what resolves live → cache →
seasonal profile for readers.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.errors import CASError
from cas.core.logging import correlation_scope, get_logger
from cas.core.metrics import (
    COLLECTOR_LAG,
    COLLECTOR_POLLS,
    COLLECTOR_ROWS,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_SOURCE_FAILED,
    STATUS_STORE_FAILED,
)
from cas.core.models import IntensityForecast, IntensityObservation, WeatherObservation
from cas.core.settings import Settings
from cas.core.timeutil import utcnow
from cas.data.breaker import BreakerRegistry
from cas.data.repository import ObservationRepository
from cas.data.sources.base import CarbonSource, WeatherSource
from cas.data.sources.registry import SourceRegistry

log = get_logger(__name__)


@dataclass(frozen=True)
class RegionPollResult:
    """What happened for one region in one poll."""

    region: str
    source: str
    status: str
    intensity_rows: int = 0
    weather_rows: int = 0
    forecast_rows: int = 0
    lag_s: float | None = None
    detail: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


@dataclass(frozen=True)
class PollReport:
    """The outcome of one full tick.

    Returned rather than raised so a caller — a test, the CLI, a future health
    endpoint — can see partial success. "Three regions stored, one source down" is
    the normal state of a system like this, and an exception cannot express it.
    """

    started_at: datetime
    results: list[RegionPollResult] = field(default_factory=list)

    @property
    def all_ok(self) -> bool:
        return bool(self.results) and all(result.ok for result in self.results)

    @property
    def failures(self) -> list[RegionPollResult]:
        return [result for result in self.results if not result.ok]

    @property
    def rows_written(self) -> int:
        return sum(
            result.intensity_rows + result.weather_rows + result.forecast_rows
            for result in self.results
        )


class Collector:
    """Polls every configured region and stores observations idempotently."""

    def __init__(
        self,
        *,
        sources: SourceRegistry,
        weather: WeatherSource | None,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        breakers: BreakerRegistry | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._sources = sources
        self._weather = weather
        self._session_factory = session_factory
        self._settings = settings
        self._clock = clock
        self._breakers = breakers or BreakerRegistry(
            fail_threshold=settings.sources.breaker_fail_threshold,
            cooldown_s=settings.sources.breaker_cooldown_s,
            clock=clock,
        )

    @property
    def breakers(self) -> BreakerRegistry:
        """Exposed so a health endpoint can report which sources are shut off."""
        return self._breakers

    # -- one tick ----------------------------------------------------------

    async def poll_once(self) -> PollReport:
        """Poll every region once. Never raises.

        Each region is independent: one failing does not prevent the others from
        being stored, because a single bad source must not cost a whole tick.
        """
        started = self._clock()
        report = PollReport(started_at=started)

        with correlation_scope() as correlation_id:
            log.info(
                "collector.tick_start",
                regions=self._sources.regions,
                lookback_h=self._settings.sources.collect_lookback_h,
            )
            for region in self._sources.regions:
                report.results.append(await self._poll_region(region, started))

            log.info(
                "collector.tick_done",
                correlation_id=correlation_id,
                ok=len(report.results) - len(report.failures),
                failed=len(report.failures),
                rows=report.rows_written,
                breakers=dict(self._breakers.snapshot()),
            )
        return report

    async def _poll_region(self, region: str, now: datetime) -> RegionPollResult:
        source = self._sources.for_region(region)
        breaker = self._breakers.for_source(source.name)

        if not breaker.allow():
            log.warning(
                "collector.skipped",
                region=region,
                source=source.name,
                breaker=str(breaker.state),
                note="source is shut off; readers fall back to cache or profile (T1.6)",
            )
            COLLECTOR_POLLS.labels(source=source.name, status=STATUS_SKIPPED).inc()
            return RegionPollResult(
                region=region, source=source.name, status=STATUS_SKIPPED, detail="breaker open"
            )

        start = now - timedelta(hours=self._settings.sources.collect_lookback_h)

        try:
            observations = await source.fetch_range(region, start, now)
            forecasts = await source.fetch_forecast(region)
            weather = await self._fetch_weather(region, start, now)
        except CASError as exc:
            # The source failed, so the source's breaker takes the hit. WARNING,
            # not ERROR: expected, handled, and the loop continues (CONVENTIONS §6).
            breaker.record_failure()
            log.warning(
                "collector.source_failed",
                region=region,
                source=source.name,
                error=exc.detail,
                consecutive_failures=breaker.consecutive_failures,
                breaker=str(breaker.state),
            )
            COLLECTOR_POLLS.labels(source=source.name, status=STATUS_SOURCE_FAILED).inc()
            return RegionPollResult(
                region=region, source=source.name, status=STATUS_SOURCE_FAILED, detail=exc.detail
            )
        except Exception as exc:
            # Deliberately broad. An unexpected error in one adapter must not end
            # the loop, or a parsing bug in a secondary source takes down carbon
            # collection for every region. Logged at ERROR with a traceback
            # because unlike the branch above, this one means a human should look.
            breaker.record_failure()
            log.exception(
                "collector.source_crashed",
                region=region,
                source=source.name,
                error=str(exc),
            )
            COLLECTOR_POLLS.labels(source=source.name, status=STATUS_SOURCE_FAILED).inc()
            return RegionPollResult(
                region=region, source=source.name, status=STATUS_SOURCE_FAILED, detail=str(exc)
            )

        try:
            written = await self._store(region, source, observations, weather, forecasts)
        except SQLAlchemyError as exc:
            # **No breaker failure here.** The source did its job. Opening its
            # breaker for a database problem would leave the collector refusing to
            # poll for a whole cooldown after the database recovered.
            log.error(
                "collector.store_failed",
                region=region,
                source=source.name,
                error=str(exc),
                note="source is healthy; the breaker is deliberately not charged",
            )
            COLLECTOR_POLLS.labels(source=source.name, status=STATUS_STORE_FAILED).inc()
            return RegionPollResult(
                region=region, source=source.name, status=STATUS_STORE_FAILED, detail=str(exc)
            )

        breaker.record_success()
        COLLECTOR_POLLS.labels(source=source.name, status=STATUS_OK).inc()
        lag_s = written.lag_s
        if lag_s is not None:
            COLLECTOR_LAG.labels(region=region, source=source.name).set(lag_s)

        log.info(
            "collector.stored",
            region=region,
            source=source.name,
            intensity_rows=written.intensity_rows,
            weather_rows=written.weather_rows,
            forecast_rows=written.forecast_rows,
            fetched=len(observations),
            lag_s=lag_s,
        )
        return RegionPollResult(
            region=region,
            source=source.name,
            status=STATUS_OK,
            intensity_rows=written.intensity_rows,
            weather_rows=written.weather_rows,
            forecast_rows=written.forecast_rows,
            lag_s=lag_s,
        )

    async def _fetch_weather(
        self, region: str, start: datetime, end: datetime
    ) -> list[WeatherObservation]:
        """Weather for the same window, or nothing if it is unavailable here.

        A weather gap is recoverable — the forecast model has a calendar-only
        variant (ARCHITECTURE §11) — so an unserved region is a debug line, not a
        failure that costs the carbon series for that region.
        """
        if self._weather is None or not self._weather.supports_region(region):
            log.debug("collector.weather_unavailable", region=region)
            return []
        breaker = self._breakers.for_source(self._weather.name)
        if not breaker.allow():
            log.warning("collector.weather_skipped", region=region, source=self._weather.name)
            return []
        try:
            observations = await self._weather.fetch_range(region, start, end)
        except CASError as exc:
            breaker.record_failure()
            log.warning(
                "collector.weather_failed",
                region=region,
                source=self._weather.name,
                error=exc.detail,
            )
            return []
        breaker.record_success()
        return observations

    async def _store(
        self,
        region: str,
        source: CarbonSource,
        observations: list[IntensityObservation],
        weather: list[WeatherObservation],
        forecasts: list[IntensityForecast] | None,
    ) -> _StoreResult:
        """Write everything for one region in **one** transaction.

        Carbon and forecast committing separately would leave a window in which a
        reader sees a forecast issued for periods whose observations are missing,
        and no reader can tell that apart from a genuine gap (CONVENTIONS §7).
        """
        async with session_scope(self._session_factory) as session:
            repo = ObservationRepository(session)
            intensity_rows = await repo.upsert_intensity(observations)
            weather_rows = await repo.upsert_weather(weather)
            forecast_rows = await repo.upsert_official_forecast(forecasts or [])
            latest = await repo.latest_intensity_ts(region, source.name)

        for table, count in (
            ("carbon_intensity", intensity_rows),
            ("weather", weather_rows),
            ("official_forecast", forecast_rows),
        ):
            if count:
                COLLECTOR_ROWS.labels(table=table).inc(count)

        lag_s = None if latest is None else (self._clock() - latest).total_seconds()
        return _StoreResult(
            intensity_rows=intensity_rows,
            weather_rows=weather_rows,
            forecast_rows=forecast_rows,
            lag_s=lag_s,
        )

    # -- the loop ----------------------------------------------------------

    async def run_forever(self, stop: asyncio.Event | None = None) -> None:
        """Poll every `collect_interval_s` until `stop` is set.

        The wait is `stop.wait()` with a timeout rather than `asyncio.sleep`, so a
        shutdown signal is acted on immediately instead of after up to half an
        hour. A collector that ignores SIGTERM for 30 minutes gets killed instead
        of stopped, mid-transaction.
        """
        stop = stop or asyncio.Event()
        interval = self._settings.sources.collect_interval_s
        log.info("collector.starting", interval_s=interval, regions=self._sources.regions)

        while not stop.is_set():
            await self.poll_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                continue

        log.info("collector.stopped", breakers=dict(self._breakers.snapshot()))


@dataclass(frozen=True)
class _StoreResult:
    intensity_rows: int
    weather_rows: int
    forecast_rows: int
    lag_s: float | None
