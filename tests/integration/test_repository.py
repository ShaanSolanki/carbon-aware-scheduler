"""Idempotent observation writes against real Postgres (T1.4).

Real database, no mocking (CONVENTIONS §5) — the whole point is `ON CONFLICT DO
UPDATE` behaviour on a TimescaleDB hypertable, which nothing but Postgres can tell
us about.

The strongest assertion here is not the row count. It is that a re-poll of unchanged
data leaves **`ingested_at` untouched**: a blind `DO UPDATE` would satisfy every
count check while rewriting every row on every poll, which would make `ingested_at`
mean "when we last looked" instead of "when this value last changed" and quietly
destroy the correction history the forecast baseline depends on.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.models import IntensityForecast, IntensityObservation, WeatherObservation
from cas.core.tables import CarbonIntensityRow, OfficialForecastRow, WeatherRow
from cas.data.repository import CHUNK_ROWS, ObservationRepository

pytestmark = pytest.mark.integration

REGION = "TEST-REPO"
SOURCE = "test-source"
BASE = datetime(2026, 7, 1, tzinfo=UTC)


def intensity(hour: int, value: float, *, estimated: bool = False) -> IntensityObservation:
    return IntensityObservation(
        region=REGION,
        ts=BASE + timedelta(hours=hour),
        intensity_gco2_kwh=value,
        source=SOURCE,
        is_estimated=estimated,
    )


def weather(hour: int, **fields: float | None) -> WeatherObservation:
    return WeatherObservation(
        region=REGION, ts=BASE + timedelta(hours=hour), source=SOURCE, **fields
    )


def forecast(issued_hour: int, target_hour: int, value: float) -> IntensityForecast:
    return IntensityForecast(
        region=REGION,
        ts_issued=BASE + timedelta(hours=issued_hour),
        ts_target=BASE + timedelta(hours=target_hour),
        intensity_gco2_kwh=value,
        source=SOURCE,
    )


@pytest.fixture
def repo(session: AsyncSession) -> ObservationRepository:
    """Bound to the rolling-back session, so no cleanup is needed."""
    return ObservationRepository(session)


async def stored_intensity(session: AsyncSession) -> list[CarbonIntensityRow]:
    stmt = (
        select(CarbonIntensityRow)
        .where(CarbonIntensityRow.region == REGION)
        .order_by(CarbonIntensityRow.ts)
    )
    return list((await session.execute(stmt)).scalars())


class TestIntensityIdempotency:
    async def test_a_first_write_inserts_every_observation(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        written = await repo.upsert_intensity([intensity(0, 100.0), intensity(1, 110.0)])

        assert written == 2
        assert [row.intensity_gco2_kwh for row in await stored_intensity(session)] == [100.0, 110.0]

    async def test_re_polling_identical_data_writes_nothing(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """The DoD case: poll the same window twice.

        Row count unchanged, values identical — and `written` is 0, which is the
        signal that the second statement really did nothing rather than rewriting
        the same values.
        """
        observations = [intensity(0, 100.0), intensity(1, 110.0)]
        await repo.upsert_intensity(observations)
        before = await stored_intensity(session)

        written = await repo.upsert_intensity(observations)
        after = await stored_intensity(session)

        assert written == 0
        assert len(after) == len(before) == 2
        assert [row.intensity_gco2_kwh for row in after] == [100.0, 110.0]

    async def test_an_unchanged_re_poll_leaves_ingested_at_alone(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """This is what a row-count check cannot catch.

        `ingested_at` has to mean "when this value last changed". A blind
        `DO UPDATE` would move it on every poll — passing every count assertion
        while making the column useless.
        """
        await repo.upsert_intensity([intensity(0, 100.0)])
        first = (await stored_intensity(session))[0].ingested_at

        await repo.upsert_intensity([intensity(0, 100.0)])
        second = (await stored_intensity(session))[0].ingested_at

        assert first == second

    async def test_a_corrected_value_updates_in_place(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        await repo.upsert_intensity([intensity(0, 100.0)])

        written = await repo.upsert_intensity([intensity(0, 250.0)])
        rows = await stored_intensity(session)

        assert written == 1
        assert len(rows) == 1  # corrected, not duplicated
        assert rows[0].intensity_gco2_kwh == 250.0

    async def test_a_settled_value_replaces_an_estimated_one(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """The reason the collector re-reads a window at all.

        The UK operator publishes `forecast` for a period it has not settled and
        replaces it with `actual` hours later (T1.1). If `is_estimated` did not flip
        here, training and evaluation would keep filtering out a row that is now a
        real observation.
        """
        await repo.upsert_intensity([intensity(0, 180.0, estimated=True)])

        written = await repo.upsert_intensity([intensity(0, 172.0, estimated=False)])
        rows = await stored_intensity(session)

        assert written == 1
        assert rows[0].is_estimated is False
        assert rows[0].intensity_gco2_kwh == 172.0

    async def test_a_flag_change_alone_is_still_a_change(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        # Same number, now settled. Comparing only the value would miss it.
        await repo.upsert_intensity([intensity(0, 180.0, estimated=True)])

        written = await repo.upsert_intensity([intensity(0, 180.0, estimated=False)])

        assert written == 1
        assert (await stored_intensity(session))[0].is_estimated is False

    async def test_two_sources_for_one_period_coexist(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """`source` is part of the key on purpose.

        Comparing two providers for the same region and hour is a thesis
        requirement; a key without `source` would make them overwrite each other.
        """
        await repo.upsert_intensity([intensity(0, 100.0)])
        other = IntensityObservation(
            region=REGION, ts=BASE, intensity_gco2_kwh=140.0, source="other-source"
        )

        await repo.upsert_intensity([other])

        assert len(await stored_intensity(session)) == 2

    async def test_an_empty_write_is_a_no_op(self, repo: ObservationRepository):
        # An INSERT ... VALUES with no rows is a syntax error, so a poll that found
        # nothing must issue no statement at all.
        assert await repo.upsert_intensity([]) == 0

    async def test_more_rows_than_one_chunk_all_arrive(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        count = CHUNK_ROWS + 250
        observations = [intensity(hour, 100.0 + hour) for hour in range(count)]

        written = await repo.upsert_intensity(observations)

        assert written == count
        assert len(await stored_intensity(session)) == count


class TestWeatherIdempotency:
    async def test_identical_weather_writes_nothing(self, repo: ObservationRepository):
        observations = [weather(0, wind_mps=5.0, solar_irradiance_wm2=300.0, temp_c=18.0)]
        await repo.upsert_weather(observations)

        assert await repo.upsert_weather(observations) == 0

    async def test_a_value_arriving_where_there_was_none_is_applied(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """The `is_distinct_from` case.

        Every weather column is nullable, and `NULL != NULL` is NULL rather than
        true — a plain `!=` comparison would treat a null column as unchanged and
        silently stop applying corrections to it.
        """
        await repo.upsert_weather([weather(0, wind_mps=5.0, temp_c=None)])

        written = await repo.upsert_weather([weather(0, wind_mps=5.0, temp_c=19.5)])

        assert written == 1
        stmt = select(WeatherRow).where(WeatherRow.region == REGION)
        row = (await session.execute(stmt)).scalars().one()
        assert row.temp_c == 19.5

    async def test_a_value_being_withdrawn_is_also_applied(self, repo: ObservationRepository):
        # The other direction of the same trap: value → NULL.
        await repo.upsert_weather([weather(0, temp_c=19.5)])

        assert await repo.upsert_weather([weather(0, temp_c=None)]) == 1


class TestOfficialForecast:
    async def test_successive_issues_accumulate(
        self, repo: ObservationRepository, session: AsyncSession
    ):
        """Not deduplicated across `ts_issued`, deliberately.

        Every issue is kept because the T2.2 baseline compares what the operator
        predicted *at the time* against what happened. Collapsing issues into "the
        latest forecast" would leak future information into the comparison and
        invalidate the results chapter (RESULTS-CONTRACT §2).
        """
        await repo.upsert_official_forecast([forecast(0, 5, 200.0), forecast(0, 6, 210.0)])

        written = await repo.upsert_official_forecast(
            [forecast(1, 5, 190.0), forecast(1, 6, 205.0)]
        )

        assert written == 2
        stmt = select(OfficialForecastRow).where(OfficialForecastRow.region == REGION)
        assert len((await session.execute(stmt)).scalars().all()) == 4

    async def test_re_writing_the_same_issue_writes_nothing(self, repo: ObservationRepository):
        # Only a retry produces this, and updating is the harmless resolution.
        issue = [forecast(0, 5, 200.0)]
        await repo.upsert_official_forecast(issue)

        assert await repo.upsert_official_forecast(issue) == 0

    async def test_a_revised_value_within_one_issue_is_corrected(self, repo: ObservationRepository):
        await repo.upsert_official_forecast([forecast(0, 5, 200.0)])

        assert await repo.upsert_official_forecast([forecast(0, 5, 204.0)]) == 1


class TestLag:
    async def test_the_latest_timestamp_is_reported(self, repo: ObservationRepository):
        await repo.upsert_intensity([intensity(0, 100.0), intensity(5, 120.0), intensity(2, 110.0)])

        assert await repo.latest_intensity_ts(REGION, SOURCE) == BASE + timedelta(hours=5)

    async def test_an_empty_series_reports_none(self, repo: ObservationRepository):
        # None rather than an epoch default: "we have nothing" and "we have
        # something from 1970" call for different operational responses.
        assert await repo.latest_intensity_ts(REGION, SOURCE) is None

    async def test_the_latest_timestamp_is_per_source(self, repo: ObservationRepository):
        await repo.upsert_intensity([intensity(0, 100.0)])
        await repo.upsert_intensity(
            [
                IntensityObservation(
                    region=REGION,
                    ts=BASE + timedelta(hours=9),
                    intensity_gco2_kwh=90.0,
                    source="other-source",
                )
            ]
        )

        # A healthy second source must not hide the fact that the first has stalled.
        assert await repo.latest_intensity_ts(REGION, SOURCE) == BASE
