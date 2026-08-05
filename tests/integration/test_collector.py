"""The collector against real Postgres (T1.4).

The DoD case is `test_polling_the_same_window_twice_changes_nothing`: the poll
window overlaps by design, so the second tick has to be a no-op at the row level.

Sources are fakes rather than respx-replayed HTTP, deliberately. What is under test
here is the collector's *decision* logic — breaker transitions, what counts as a
failure, which failures charge which breaker — and driving that through a real
adapter would only add a layer between the test and the behaviour. The adapters
have their own fixture suites. The **database is real**, because idempotency is a
property of Postgres, not of our code (CONVENTIONS §5).
"""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.errors import SourceUnavailableError
from cas.core.metrics import STATUS_OK, STATUS_SKIPPED, STATUS_SOURCE_FAILED, STATUS_STORE_FAILED
from cas.core.models import IntensityForecast, IntensityObservation, WeatherObservation
from cas.core.settings import Settings, load_settings
from cas.core.tables import CarbonIntensityRow, OfficialForecastRow, WeatherRow
from cas.data.breaker import BreakerRegistry, BreakerState
from cas.data.collector import Collector
from cas.data.repository import ObservationRepository
from cas.data.sources.registry import SourceRegistry

pytestmark = pytest.mark.integration

REGION = "TEST-COLLECT"
NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)


class FakeClock:
    def __init__(self, start: datetime = NOW) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class FakeCarbonSource:
    """A `CarbonSource` whose behaviour the test dictates."""

    name = "fake-carbon"

    def __init__(
        self,
        observations: list[IntensityObservation] | None = None,
        forecasts: list[IntensityForecast] | None = None,
        *,
        failures: int = 0,
        crash: Exception | None = None,
    ) -> None:
        self.observations = observations or []
        self.forecasts = forecasts
        #: Number of leading calls that fail before the source starts working.
        self.failures = failures
        self.crash = crash
        self.range_calls = 0

    @property
    def supports_history(self) -> bool:
        return True

    def supports_region(self, region: str) -> bool:
        return region == REGION

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        self.range_calls += 1
        if self.crash is not None:
            raise self.crash
        if self.failures > 0:
            self.failures -= 1
            raise SourceUnavailableError("upstream is down", transient=True, region=region)
        return [obs for obs in self.observations if start <= obs.ts < end]

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        return self.forecasts


class FakeWeatherSource:
    name = "fake-weather"

    def __init__(
        self, observations: list[WeatherObservation] | None = None, *, failures: int = 0
    ) -> None:
        self.observations = observations or []
        self.failures = failures
        self.range_calls = 0

    def supports_region(self, region: str) -> bool:
        return region == REGION

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[WeatherObservation]:
        self.range_calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise SourceUnavailableError("weather is down", transient=True, region=region)
        return [obs for obs in self.observations if start <= obs.ts < end]


def observations(*hours_back: int) -> list[IntensityObservation]:
    return [
        IntensityObservation(
            region=REGION,
            ts=NOW - timedelta(hours=hours),
            intensity_gco2_kwh=100.0 + hours,
            source=FakeCarbonSource.name,
            is_estimated=hours < 2,
        )
        for hours in hours_back
    ]


def weather(*hours_back: int) -> list[WeatherObservation]:
    return [
        WeatherObservation(
            region=REGION,
            ts=NOW - timedelta(hours=hours),
            source=FakeWeatherSource.name,
            wind_mps=5.0 + hours,
            temp_c=18.0,
        )
        for hours in hours_back
    ]


def forecasts(*hours_ahead: int) -> list[IntensityForecast]:
    return [
        IntensityForecast(
            region=REGION,
            ts_issued=NOW,
            ts_target=NOW + timedelta(hours=hours),
            intensity_gco2_kwh=90.0 + hours,
            source=FakeCarbonSource.name,
        )
        for hours in hours_ahead
    ]


@pytest.fixture
def settings() -> Settings:
    # `_env_file=None`: a developer's real .env must not decide the poll window.
    return load_settings(_env_file=None)


@pytest.fixture
async def clean(session_factory: async_sessionmaker[AsyncSession]):
    """Remove this test's rows before and after.

    The collector commits — that transaction boundary is what is under test — so the
    rolling-back `session` fixture cannot be used. `REGION` is a name no real poll
    produces, so these deletes cannot touch collected data.
    """

    async def purge() -> None:
        async with session_factory() as session, session.begin():
            for table in (CarbonIntensityRow, WeatherRow, OfficialForecastRow):
                await session.execute(delete(table).where(table.region == REGION))

    await purge()
    yield
    await purge()


def make_collector(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    source: FakeCarbonSource,
    *,
    weather_source: FakeWeatherSource | None = None,
    clock: FakeClock | None = None,
    fail_threshold: int = 2,
    cooldown_s: int = 60,
) -> tuple[Collector, FakeClock]:
    the_clock = clock or FakeClock()
    return (
        Collector(
            sources=SourceRegistry({REGION: source}),
            weather=weather_source,
            session_factory=session_factory,
            settings=settings,
            breakers=BreakerRegistry(
                fail_threshold=fail_threshold, cooldown_s=cooldown_s, clock=the_clock
            ),
            clock=the_clock,
        ),
        the_clock,
    )


def polls_metric(status: str, source: str = FakeCarbonSource.name) -> float:
    value = REGISTRY.get_sample_value(
        "cas_collector_polls_total", {"source": source, "status": status}
    )
    return value or 0.0


async def stored(session_factory: async_sessionmaker[AsyncSession]) -> list[CarbonIntensityRow]:
    async with session_factory() as session:
        stmt = (
            select(CarbonIntensityRow)
            .where(CarbonIntensityRow.region == REGION)
            .order_by(CarbonIntensityRow.ts)
        )
        return list((await session.execute(stmt)).scalars())


@pytest.mark.usefixtures("clean")
class TestHappyPath:
    async def test_a_poll_stores_observations_weather_and_forecast(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        source = FakeCarbonSource(observations(1, 2, 3), forecasts(1, 2))
        collector, _ = make_collector(
            session_factory, settings, source, weather_source=FakeWeatherSource(weather(1, 2))
        )

        report = await collector.poll_once()

        assert report.all_ok
        result = report.results[0]
        assert (result.intensity_rows, result.weather_rows, result.forecast_rows) == (3, 2, 2)
        assert len(await stored(session_factory)) == 3

    async def test_only_the_lookback_window_is_requested(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        # 30 hours back is outside a 6-hour lookback and must not be stored.
        source = FakeCarbonSource(observations(1, 30))
        collector, _ = make_collector(session_factory, settings, source)

        await collector.poll_once()

        assert [row.ts for row in await stored(session_factory)] == [NOW - timedelta(hours=1)]

    async def test_polling_the_same_window_twice_changes_nothing(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """The DoD case.

        Consecutive windows overlap on purpose — that overlap is how an unsettled
        period becomes a settled one — so the second tick must correct nothing and
        duplicate nothing.
        """
        source = FakeCarbonSource(observations(1, 2, 3), forecasts(1))
        collector, _ = make_collector(session_factory, settings, source)

        first = await collector.poll_once()
        before = await stored(session_factory)

        second = await collector.poll_once()
        after = await stored(session_factory)

        assert first.rows_written == 4
        assert second.rows_written == 0
        assert len(after) == len(before) == 3
        assert [(row.ts, row.intensity_gco2_kwh) for row in after] == [
            (row.ts, row.intensity_gco2_kwh) for row in before
        ]
        assert [row.ingested_at for row in after] == [row.ingested_at for row in before]

    async def test_a_settled_correction_arriving_later_is_applied(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        # The scenario the overlap exists for: the same period, now settled.
        source = FakeCarbonSource(observations(1))
        collector, _ = make_collector(session_factory, settings, source)
        await collector.poll_once()

        source.observations = [
            IntensityObservation(
                region=REGION,
                ts=NOW - timedelta(hours=1),
                intensity_gco2_kwh=97.5,
                source=FakeCarbonSource.name,
                is_estimated=False,
            )
        ]
        report = await collector.poll_once()

        rows = await stored(session_factory)
        assert report.rows_written == 1
        assert len(rows) == 1
        assert (rows[0].intensity_gco2_kwh, rows[0].is_estimated) == (97.5, False)

    async def test_ingestion_lag_is_reported(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        # The number that reveals a source which is up but no longer publishing.
        source = FakeCarbonSource(observations(2, 3))
        collector, _ = make_collector(session_factory, settings, source)

        report = await collector.poll_once()

        assert report.results[0].lag_s == pytest.approx(7200, abs=1)

    async def test_a_region_with_no_data_is_still_a_successful_poll(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        # An empty window is not a failure — and it must not issue a malformed
        # zero-row INSERT either.
        collector, _ = make_collector(session_factory, settings, FakeCarbonSource([]))

        report = await collector.poll_once()

        assert report.all_ok
        assert report.rows_written == 0


@pytest.mark.usefixtures("clean")
class TestSourceFailure:
    async def test_a_failing_source_does_not_raise_out_of_the_poll(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        collector, _ = make_collector(session_factory, settings, FakeCarbonSource(failures=1))

        report = await collector.poll_once()

        assert report.failures
        assert report.results[0].status == STATUS_SOURCE_FAILED

    async def test_repeated_failures_open_the_breaker(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        source = FakeCarbonSource(observations(1), failures=5)
        collector, _ = make_collector(session_factory, settings, source, fail_threshold=2)

        await collector.poll_once()
        await collector.poll_once()

        assert collector.breakers.for_source(source.name).state is BreakerState.OPEN

    async def test_an_open_breaker_stops_the_source_being_called_at_all(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """The point of the breaker.

        Without it every tick would spend a full retry budget rediscovering an
        outage — latency inside the loop, and load on a service already struggling.
        """
        source = FakeCarbonSource(observations(1), failures=5)
        collector, _ = make_collector(session_factory, settings, source, fail_threshold=2)
        await collector.poll_once()
        await collector.poll_once()
        calls_when_opened = source.range_calls

        report = await collector.poll_once()

        assert source.range_calls == calls_when_opened
        assert report.results[0].status == STATUS_SKIPPED

    async def test_the_half_open_probe_recovers_the_source(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """The other half of the DoD case.

        Two failures open the breaker; after the cooldown one probe is released, it
        succeeds, and normal polling resumes.
        """
        source = FakeCarbonSource(observations(1, 2), failures=2)
        collector, clock = make_collector(
            session_factory, settings, source, fail_threshold=2, cooldown_s=60
        )
        await collector.poll_once()
        await collector.poll_once()
        assert collector.breakers.for_source(source.name).state is BreakerState.OPEN

        clock.advance(60)
        report = await collector.poll_once()

        assert report.all_ok
        assert collector.breakers.for_source(source.name).state is BreakerState.CLOSED
        assert len(await stored(session_factory)) == 2

    async def test_an_unexpected_crash_is_contained(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        # A parsing bug in one adapter must not end the loop for every region.
        source = FakeCarbonSource(crash=KeyError("unexpected payload shape"))
        collector, _ = make_collector(session_factory, settings, source)

        report = await collector.poll_once()

        assert report.results[0].status == STATUS_SOURCE_FAILED


@pytest.mark.usefixtures("clean")
class TestStoreFailure:
    async def test_a_database_failure_does_not_charge_the_source_breaker(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The attribution that matters.

        Crediting a Postgres outage to the carbon API would open its breaker, and
        the collector would then refuse to poll for a full cooldown *after* the
        database came back — an outage extended by its own recovery mechanism.
        """
        source = FakeCarbonSource(observations(1))
        collector, _ = make_collector(session_factory, settings, source, fail_threshold=1)

        async def explode(*_args: object, **_kwargs: object) -> int:
            raise OperationalError("INSERT", {}, Exception("connection reset"))

        monkeypatch.setattr(ObservationRepository, "upsert_intensity", explode)

        report = await collector.poll_once()

        assert report.results[0].status == STATUS_STORE_FAILED
        assert collector.breakers.for_source(source.name).state is BreakerState.CLOSED


@pytest.mark.usefixtures("clean")
class TestWeatherIsNotFatal:
    async def test_a_weather_outage_does_not_cost_the_carbon_series(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """A weather gap is recoverable, a carbon gap is not.

        The forecast model has a calendar-only variant (ARCHITECTURE §11), so
        weather failing must not stop the observation that the scheduler needs.
        """
        source = FakeCarbonSource(observations(1, 2))
        collector, _ = make_collector(
            session_factory,
            settings,
            source,
            weather_source=FakeWeatherSource(weather(1), failures=5),
        )

        report = await collector.poll_once()

        assert report.all_ok
        assert report.results[0].intensity_rows == 2
        assert report.results[0].weather_rows == 0

    async def test_the_weather_breaker_opens_independently_of_the_carbon_one(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """Two upstreams, two breakers.

        Weather being shut off must leave carbon collection completely untouched —
        the two are separate services and only one of them is load-bearing.
        """
        weather_source = FakeWeatherSource(weather(1), failures=9)
        collector, _ = make_collector(
            session_factory,
            settings,
            FakeCarbonSource(observations(1, 2)),
            weather_source=weather_source,
            fail_threshold=2,
        )

        await collector.poll_once()
        await collector.poll_once()
        assert collector.breakers.for_source(weather_source.name).state is BreakerState.OPEN
        calls_when_opened = weather_source.range_calls

        report = await collector.poll_once()

        assert weather_source.range_calls == calls_when_opened  # no longer even asked
        assert collector.breakers.for_source(FakeCarbonSource.name).state is BreakerState.CLOSED
        assert report.all_ok

    async def test_a_region_without_weather_support_is_skipped_quietly(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        weather_source = FakeWeatherSource(weather(1))
        weather_source.supports_region = lambda region: False  # type: ignore[method-assign]
        collector, _ = make_collector(
            session_factory,
            settings,
            FakeCarbonSource(observations(1)),
            weather_source=weather_source,
        )

        report = await collector.poll_once()

        assert report.all_ok
        assert weather_source.range_calls == 0


@pytest.mark.usefixtures("clean")
class TestTheLoop:
    async def test_a_stop_event_ends_the_loop_without_waiting_out_the_interval(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """Shutdown must be immediate, not up to 30 minutes away.

        The wait between polls is `stop.wait()` with a timeout rather than
        `asyncio.sleep`, precisely so a SIGTERM is acted on now. A collector that
        ignored one for half an hour would be killed instead of stopped, in the
        middle of a transaction.
        """
        polled = asyncio.Event()
        source = FakeCarbonSource(observations(1))
        original = source.fetch_range

        async def fetch_and_signal(
            region: str, start: datetime, end: datetime
        ) -> list[IntensityObservation]:
            result = await original(region, start, end)
            polled.set()
            return result

        source.fetch_range = fetch_and_signal  # type: ignore[method-assign]
        collector, _ = make_collector(session_factory, settings, source)

        stop = asyncio.Event()
        task = asyncio.create_task(collector.run_forever(stop))
        await asyncio.wait_for(polled.wait(), timeout=10)
        stop.set()

        # Would time out if the loop were sleeping out `collect_interval_s` (1800s).
        await asyncio.wait_for(task, timeout=10)
        assert source.range_calls >= 1


@pytest.mark.usefixtures("clean")
class TestMetrics:
    async def test_a_successful_poll_is_counted(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        before = polls_metric(STATUS_OK)
        collector, _ = make_collector(session_factory, settings, FakeCarbonSource(observations(1)))

        await collector.poll_once()

        assert polls_metric(STATUS_OK) == before + 1

    async def test_a_skipped_poll_is_counted_separately_from_a_failed_one(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        """ "The source is down" and "we stopped asking" are different situations.

        A dashboard that could not tell them apart would show a recovering source
        as still failing for the length of the cooldown.
        """
        failed_before = polls_metric(STATUS_SOURCE_FAILED)
        skipped_before = polls_metric(STATUS_SKIPPED)
        source = FakeCarbonSource(observations(1), failures=5)
        collector, _ = make_collector(session_factory, settings, source, fail_threshold=2)

        await collector.poll_once()
        await collector.poll_once()
        await collector.poll_once()

        assert polls_metric(STATUS_SOURCE_FAILED) == failed_before + 2
        assert polls_metric(STATUS_SKIPPED) == skipped_before + 1

    async def test_lag_is_published_as_a_gauge(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ):
        collector, _ = make_collector(session_factory, settings, FakeCarbonSource(observations(3)))

        await collector.poll_once()

        value = REGISTRY.get_sample_value(
            "cas_collector_lag_seconds", {"region": REGION, "source": FakeCarbonSource.name}
        )
        assert value == pytest.approx(10800, abs=1)
