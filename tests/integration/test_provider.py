"""The degradation ladder against real Postgres (T1.6, ARCHITECTURE §11).

The DoD test is `test_a_dead_source_and_an_expired_cache_still_yield_a_full_series`:
source hard down, cache empty, and the provider still answers — every point flagged
estimated, with a WARNING on the record.

Profiles are built here by aggregating real rows rather than by inserting profile
rows directly, because the aggregation is half of what T1.6 is: a profile that looks
right but was grouped wrongly (local time, or Postgres' Sunday-is-0 convention) would
serve confident nonsense.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from structlog.testing import capture_logs

from cas.core.errors import SourceUnavailableError
from cas.core.models import IntensityForecast, IntensityObservation
from cas.core.tables import CarbonIntensityRow, SeasonalProfileRow
from cas.data.cache import CachedSeries, IntensityCache, NullIntensityCache
from cas.data.profile import WEEKDAY, WEEKEND, load_profile, refresh_profile
from cas.data.provider import IntensityProvider, Tier
from cas.data.repository import ObservationRepository

pytestmark = pytest.mark.integration

REGION = "TEST-PROVIDER"
SOURCE = "test-source"
#: A Wednesday, so the first days of the window are weekdays.
BASE = datetime(2026, 7, 1, tzinfo=UTC)
PERIOD = timedelta(minutes=30)


class FakeSource:
    """A carbon source the test switches on and off."""

    name = SOURCE

    def __init__(self, *, down: bool = False, series: list[IntensityObservation] | None = None):
        self.down = down
        self.series = series or []
        self.calls = 0

    @property
    def supports_history(self) -> bool:
        return True

    def supports_region(self, region: str) -> bool:
        return region == REGION

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        self.calls += 1
        if self.down:
            raise SourceUnavailableError("hard down", transient=True, region=region)
        return [o for o in self.series if start <= o.ts < end]

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        return None


class MemoryCache:
    """An in-memory stand-in for Redis.

    The Redis implementation has its own integration test. Here the cache needs to
    be *emptied on demand* to model TTL expiry, which a real TTL cannot do quickly.
    """

    def __init__(self) -> None:
        self.entry: CachedSeries | None = None
        self.puts = 0

    async def get(self, region: str) -> CachedSeries | None:
        return self.entry

    async def put(self, region: str, observations) -> None:  # type: ignore[no-untyped-def]
        self.puts += 1
        if observations:
            self.entry = CachedSeries(stored_at=BASE, observations=list(observations))

    def expire(self) -> None:
        self.entry = None


def observations(hours: int, *, value: float = 200.0) -> list[IntensityObservation]:
    """A contiguous half-hourly series starting at BASE."""
    return [
        IntensityObservation(
            region=REGION,
            ts=BASE + index * PERIOD,
            intensity_gco2_kwh=value,
            source=SOURCE,
        )
        for index in range(hours * 2)
    ]


async def seed_history(session_factory: async_sessionmaker[AsyncSession]) -> None:
    """Four weeks of July history so every hour bucket has enough samples.

    Weekday and weekend values are deliberately far apart, so a mis-grouped day type
    is visible in the served value rather than only in a count.
    """
    rows: list[IntensityObservation] = []
    for day in range(28):
        moment = BASE + timedelta(days=day)
        weekend = moment.weekday() >= 5
        for slot in range(48):
            ts = moment + slot * PERIOD
            rows.append(
                IntensityObservation(
                    region=REGION,
                    ts=ts,
                    intensity_gco2_kwh=(50.0 if weekend else 300.0) + ts.hour,
                    source=SOURCE,
                    is_estimated=False,
                )
            )
    async with session_factory() as session, session.begin():
        await ObservationRepository(session).upsert_intensity(rows)


@pytest.fixture
async def clean(session_factory: async_sessionmaker[AsyncSession]):
    async def purge() -> None:
        async with session_factory() as session, session.begin():
            for table in (CarbonIntensityRow, SeasonalProfileRow):
                await session.execute(delete(table).where(table.region == REGION))

    await purge()
    yield
    await purge()


def make_provider(
    session_factory: async_sessionmaker[AsyncSession],
    source: FakeSource,
    cache: IntensityCache | None = None,
) -> IntensityProvider:
    return IntensityProvider(
        source=source,  # type: ignore[arg-type]  # structural stand-in
        cache=cache or NullIntensityCache(),
        session_factory=session_factory,
    )


@pytest.mark.usefixtures("clean")
class TestTheDoD:
    async def test_a_dead_source_and_an_expired_cache_still_yield_a_full_series(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**The mandatory test.** Everything above the profile is gone.

        An outage must cost accuracy, not availability: with no intensity at all the
        solver has nothing to optimise against and every job reverts to
        first-come-first-served — which is the baseline the thesis argues against, so
        an outage would erase the result rather than merely degrade it.
        """
        await seed_history(session_factory)
        async with session_factory() as session, session.begin():
            assert await refresh_profile(session, REGION) > 0

        cache = MemoryCache()
        cache.expire()  # TTL has passed
        provider = make_provider(session_factory, FakeSource(down=True), cache)

        window_hours = 24
        # `capture_logs` rather than `caplog`: structlog writes straight to a stream
        # and never reaches the stdlib logging module, so caplog would silently see
        # nothing — and an assertion on an empty capture always passes.
        with capture_logs() as logs:
            result = await provider.get_range(REGION, BASE, BASE + timedelta(hours=window_hours))

        assert result.tier is Tier.PROFILE
        assert result.degraded
        # A full series: every half-hourly slot in the window.
        assert len(result.observations) == window_hours * 2
        # Every single point marked modelled — this is what keeps a fallback out of
        # a results table.
        assert result.all_estimated

        # The DoD asks for a WARNING specifically: degraded but handled, not an
        # outage needing a human (CONVENTIONS §6).
        served = [entry for entry in logs if entry["event"] == "provider.served_from_profile"]
        assert len(served) == 1
        assert served[0]["log_level"] == "warning"
        assert served[0]["complete"] is True
        # And the descent through the ladder is on the record, not just its landing.
        assert [entry["event"] for entry in logs] == [
            "provider.live_failed",
            "provider.cache_miss",
            "provider.served_from_profile",
        ]

    async def test_the_profile_values_reflect_the_real_daily_shape(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A fallback that answers with the wrong shape is worse than none.

        History has weekday hours at 300+hour and weekend hours at 50+hour. If the
        aggregation grouped day types wrongly — Postgres counts Sunday as 0, not 6 —
        the served value would be a blend of the two and the guard would not notice.
        """
        await seed_history(session_factory)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)
        provider = make_provider(session_factory, FakeSource(down=True))

        # BASE is a Wednesday; BASE + 3 days is a Saturday.
        weekday = await provider.get_range(
            REGION, BASE + timedelta(hours=10), BASE + timedelta(hours=11)
        )
        weekend = await provider.get_range(
            REGION, BASE + timedelta(days=3, hours=10), BASE + timedelta(days=3, hours=11)
        )

        assert weekday.observations[0].intensity_gco2_kwh == pytest.approx(310.0)
        assert weekend.observations[0].intensity_gco2_kwh == pytest.approx(60.0)


@pytest.mark.usefixtures("clean")
class TestTierOrder:
    async def test_a_healthy_source_serves_live_and_populates_the_cache(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        cache = MemoryCache()
        source = FakeSource(series=observations(6))
        provider = make_provider(session_factory, source, cache)

        result = await provider.get_range(REGION, BASE, BASE + timedelta(hours=6))

        assert result.tier is Tier.LIVE
        assert not result.degraded
        assert len(result.observations) == 12
        assert cache.puts == 1  # the next outage has something to fall back on

    async def test_the_cache_answers_before_the_profile(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Cached data from ten minutes ago is still true; a profile mean is not.

        Getting this order wrong would substitute a modelled value for a real one
        that was sitting right there.
        """
        await seed_history(session_factory)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)

        cache = MemoryCache()
        source = FakeSource(series=observations(6, value=123.0))
        provider = make_provider(session_factory, source, cache)
        await provider.get_range(REGION, BASE, BASE + timedelta(hours=6))  # warms the cache

        source.down = True
        result = await provider.get_range(REGION, BASE, BASE + timedelta(hours=6))

        assert result.tier is Tier.CACHE
        assert all(o.intensity_gco2_kwh == 123.0 for o in result.observations)
        # Real observations, so not flagged estimated — the cache does not degrade
        # the data, only its freshness.
        assert not result.all_estimated

    async def test_a_partially_covering_cache_falls_through_to_the_profile(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Deliberate: no half-real, half-modelled stitching.

        The cache holds 6 hours and the caller asks for 24. Serving 6 real hours and
        calling it an answer would understate the window; stitching the rest from
        the profile would produce a series nothing downstream finds easier to reason
        about than "this came from the profile".
        """
        await seed_history(session_factory)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)

        cache = MemoryCache()
        source = FakeSource(series=observations(6))
        provider = make_provider(session_factory, source, cache)
        await provider.get_range(REGION, BASE, BASE + timedelta(hours=6))

        source.down = True
        result = await provider.get_range(REGION, BASE, BASE + timedelta(hours=24))

        assert result.tier is Tier.PROFILE
        assert result.all_estimated

    async def test_with_no_tier_left_the_result_is_empty_and_says_so(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # No history, so no profile. Distinct from an empty live response, which is
        # a legitimate "the grid has no data for that window".
        provider = make_provider(session_factory, FakeSource(down=True))

        result = await provider.get_range(REGION, BASE, BASE + timedelta(hours=6))

        assert result.tier is Tier.NONE
        assert result.observations == []

    async def test_an_empty_range_asks_nothing(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        source = FakeSource(series=observations(6))
        provider = make_provider(session_factory, source)

        result = await provider.get_range(REGION, BASE, BASE)

        assert result.observations == []
        assert source.calls == 0


@pytest.mark.usefixtures("clean")
class TestProfileBuilding:
    async def test_buckets_cover_every_hour_and_day_type_seen(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await seed_history(session_factory)

        async with session_factory() as session, session.begin():
            buckets = await refresh_profile(session, REGION)
            profile = await load_profile(session, REGION)

        # One month of history: July only, both day types, all 24 hours.
        assert buckets == 48
        assert {key[0] for key in profile.points} == {7}
        assert {key[1] for key in profile.points} == {WEEKDAY, WEEKEND}
        assert {key[2] for key in profile.points} == set(range(24))
        assert not profile.built_from_estimated

    async def test_thin_buckets_are_left_out_rather_than_served(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Two days of history cannot support a weekend bucket at all, and a mean of
        # one sample is not a profile.
        rows = [
            IntensityObservation(
                region=REGION,
                ts=BASE + index * PERIOD,
                intensity_gco2_kwh=200.0,
                source=SOURCE,
            )
            for index in range(48)  # a single day
        ]
        async with session_factory() as session, session.begin():
            await ObservationRepository(session).upsert_intensity(rows)
            buckets = await refresh_profile(session, REGION, min_samples=3)

        # Each hour has only 2 samples in one day, below the threshold.
        assert buckets == 0

    async def test_a_refresh_replaces_rather_than_merges(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A bucket that no longer qualifies must disappear.

        Merging would leave it at a value nothing supports any more — and it would
        keep being served, indefinitely, as though it were current.
        """
        await seed_history(session_factory)
        async with session_factory() as session, session.begin():
            assert await refresh_profile(session, REGION, min_samples=3) == 48

        async with session_factory() as session, session.begin():
            # An impossible threshold: every bucket should now vanish.
            assert await refresh_profile(session, REGION, min_samples=10_000) == 0

        async with session_factory() as session:
            stmt = select(SeasonalProfileRow).where(SeasonalProfileRow.region == REGION)
            assert (await session.execute(stmt)).scalars().all() == []

    async def test_estimated_rows_are_excluded_when_settled_ones_exist(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """No feedback loop.

        If the profile were built from rows the profile itself produced, an outage
        would bend the fallback toward the fallback — each round drifting further
        from anything anyone observed.
        """
        settled = [
            IntensityObservation(
                region=REGION,
                ts=BASE + timedelta(days=day) + timedelta(hours=1),
                intensity_gco2_kwh=100.0,
                source=SOURCE,
                is_estimated=False,
            )
            for day in range(0, 21, 7)  # three Wednesdays at 01:00
        ]
        estimated = [
            IntensityObservation(
                region=REGION,
                ts=BASE + timedelta(days=day) + timedelta(hours=1, minutes=30),
                intensity_gco2_kwh=900.0,
                source=f"{SOURCE}:profile",
                is_estimated=True,
            )
            for day in range(0, 21, 7)
        ]
        async with session_factory() as session, session.begin():
            await ObservationRepository(session).upsert_intensity(settled + estimated)
            await refresh_profile(session, REGION, min_samples=3)
            profile = await load_profile(session, REGION)

        # 900 would drag the mean to 500 if estimated rows counted.
        assert profile.points[(7, WEEKDAY, 1)].mean_gco2_kwh == pytest.approx(100.0)
        assert not profile.built_from_estimated

    async def test_a_derived_only_region_still_gets_a_profile_and_it_is_labelled(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """An EIA-only region has no settled rows at all, by construction (D-017).

        Returning an empty profile there would leave it with no fallback tier. So the
        profile is built from derived values and **records that it was**, because a
        profile of estimates is not the same claim as a profile of measurements.
        """
        rows = [
            IntensityObservation(
                region=REGION,
                ts=BASE + timedelta(days=day) + timedelta(hours=2),
                intensity_gco2_kwh=66.0,
                source="eia",
                is_estimated=True,
            )
            for day in range(0, 28, 7)  # four Wednesdays
        ]
        async with session_factory() as session, session.begin():
            await ObservationRepository(session).upsert_intensity(rows)
            buckets = await refresh_profile(session, REGION, min_samples=3)
            profile = await load_profile(session, REGION)

        assert buckets == 1
        assert profile.built_from_estimated is True
        assert profile.points[(7, WEEKDAY, 2)].mean_gco2_kwh == pytest.approx(66.0)
