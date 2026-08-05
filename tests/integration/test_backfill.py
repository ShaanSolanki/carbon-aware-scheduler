"""Resumable backfill against real Postgres (T1.5).

The mandatory DoD test is `test_an_interrupted_run_resumes_with_no_gaps_and_no_duplicates`.
It is the only test in this suite that models the thing the command actually exists
for: the process dies half way through, and what matters is the state of the
database afterwards.

The interruption is a `KeyboardInterrupt` raised from inside a fetch. That is what a
real Ctrl-C does — it propagates through `run()` without being caught, exactly like a
signal, and it leaves whatever was committed committed. Anything gentler (a handled
exception) would test the error path instead of the crash path, which is the easier
of the two and not the one the DoD asks about.
"""

from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.errors import SourceUnavailableError
from cas.core.models import IntensityObservation, WeatherObservation
from cas.core.tables import (
    BackfillChunkStatus,
    BackfillProgressRow,
    CarbonIntensityRow,
    WeatherRow,
)
from cas.data.backfill import Backfiller, BackfillReport

pytestmark = pytest.mark.integration

REGION = "TEST-BACKFILL"
START = datetime(2026, 6, 1, tzinfo=UTC)
END = datetime(2026, 7, 1, tzinfo=UTC)  # 30 days
PERIOD = timedelta(minutes=30)
EXPECTED_PERIODS = 30 * 48  # 30 days of half-hourly settlement periods


class SyntheticCarbonSource:
    """Generates a contiguous half-hourly series for any requested window.

    Synthetic rather than replayed so the test can assert **exact** contiguity over
    the whole range — the property the DoD is about. A recorded fixture would only
    let us check the shape of one window.
    """

    name = "synthetic"

    def __init__(self, *, interrupt_on: int | None = None, fail_on: set[int] | None = None) -> None:
        self.calls = 0
        self.windows: list[tuple[datetime, datetime]] = []
        self._interrupt_on = interrupt_on
        self._fail_on = fail_on or set()

    @property
    def supports_history(self) -> bool:
        return True

    def supports_region(self, region: str) -> bool:
        return region == REGION

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        self.calls += 1
        self.windows.append((start, end))
        if self._interrupt_on == self.calls:
            # What a Ctrl-C looks like from inside the fetch.
            raise KeyboardInterrupt("simulated interruption")
        if self.calls in self._fail_on:
            raise SourceUnavailableError("upstream is down", transient=True, region=region)

        series: list[IntensityObservation] = []
        ts = start
        while ts < end:
            series.append(
                IntensityObservation(
                    region=region,
                    ts=ts,
                    # Deterministic and period-dependent, so a duplicated or
                    # mis-stitched period is visible in the value too.
                    intensity_gco2_kwh=100.0 + (ts - START).total_seconds() % 97,
                    source=self.name,
                )
            )
            ts += PERIOD
        return series

    async def fetch_forecast(self, region: str) -> None:
        return None


class SyntheticWeatherSource:
    name = "synthetic-weather"

    def __init__(self) -> None:
        self.calls = 0

    def supports_region(self, region: str) -> bool:
        return region == REGION

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[WeatherObservation]:
        self.calls += 1
        series: list[WeatherObservation] = []
        ts = start
        while ts < end:
            series.append(WeatherObservation(region=region, ts=ts, source=self.name, wind_mps=5.0))
            ts += timedelta(hours=1)
        return series


@pytest.fixture
async def clean(session_factory: async_sessionmaker[AsyncSession]):
    """Purge this test's rows before and after.

    The backfiller commits per chunk — that is the property under test — so the
    rolling-back `session` fixture cannot be used.
    """

    async def purge() -> None:
        async with session_factory() as session, session.begin():
            for table in (CarbonIntensityRow, WeatherRow, BackfillProgressRow):
                await session.execute(delete(table).where(table.region == REGION))

    await purge()
    yield
    await purge()


def make_backfiller(
    session_factory: async_sessionmaker[AsyncSession],
    source: SyntheticCarbonSource,
    *,
    weather: SyntheticWeatherSource | None = None,
    chunk_days: int = 7,
) -> tuple[Backfiller, list[float]]:
    """Returns the backfiller and the list the injected sleep records into."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    return (
        Backfiller(
            region=REGION,
            carbon=source,  # type: ignore[arg-type]  # structural stand-in
            weather=weather,  # type: ignore[arg-type]
            session_factory=session_factory,
            chunk_days=chunk_days,
            delay_s=0.5,
            sleep=fake_sleep,
        ),
        slept,
    )


async def stored_timestamps(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[datetime]:
    async with session_factory() as session:
        stmt = (
            select(CarbonIntensityRow.ts)
            .where(CarbonIntensityRow.region == REGION)
            .order_by(CarbonIntensityRow.ts)
        )
        return [ts.replace(tzinfo=UTC) for ts in (await session.execute(stmt)).scalars()]


async def checkpoints(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[BackfillProgressRow]:
    async with session_factory() as session:
        stmt = (
            select(BackfillProgressRow)
            .where(BackfillProgressRow.region == REGION)
            .order_by(BackfillProgressRow.kind, BackfillProgressRow.chunk_start)
        )
        return list((await session.execute(stmt)).scalars())


def assert_contiguous(timestamps: list[datetime]) -> None:
    """No gaps, no duplicates, exactly the expected grid."""
    assert len(timestamps) == EXPECTED_PERIODS, (
        f"expected {EXPECTED_PERIODS}, got {len(timestamps)}"
    )
    assert len(set(timestamps)) == len(timestamps), "duplicate periods present"
    assert timestamps[0] == START
    assert timestamps[-1] == END - PERIOD
    for earlier, later in pairwise(timestamps):
        assert later - earlier == PERIOD, f"gap between {earlier} and {later}"


@pytest.mark.usefixtures("clean")
class TestTheDoD:
    async def test_an_interrupted_run_resumes_with_no_gaps_and_no_duplicates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**The mandatory test.** Kill the run mid-way, resume, verify the series.

        Five 7-day chunks cover the month. The third fetch raises
        `KeyboardInterrupt`, which propagates out of `run()` uncaught — the process
        is gone. A fresh `Backfiller` then resumes: chunks 1 and 2 are `DONE` and
        skipped, chunk 3 is `PENDING` (attempted, unfinished) and **redone**, and
        4 and 5 are fetched for the first time.

        The assertion is on the database, not on the report: 1,440 half-hourly
        periods, contiguous, no duplicates, covering exactly `[START, END)`.
        """
        first_source = SyntheticCarbonSource(interrupt_on=3)
        first, _ = make_backfiller(session_factory, first_source)

        with pytest.raises(KeyboardInterrupt):
            await first.run(START, END)

        # Two chunks stored, the third left mid-flight.
        marks = {
            row.chunk_start.replace(tzinfo=UTC): row.status
            for row in await checkpoints(session_factory)
        }
        assert list(marks.values()).count(BackfillChunkStatus.DONE) == 2
        assert list(marks.values()).count(BackfillChunkStatus.PENDING) == 1
        assert len(await stored_timestamps(session_factory)) == 2 * 7 * 48

        second_source = SyntheticCarbonSource()
        second, _ = make_backfiller(session_factory, second_source)
        report = await second.run(START, END, resume=True)

        assert_contiguous(await stored_timestamps(session_factory))
        assert report.all_done
        assert report.skipped == 2  # the two completed chunks were not refetched
        # Three fetches: the interrupted chunk redone, plus the two never attempted.
        assert second_source.calls == 3
        assert all(
            row.status is BackfillChunkStatus.DONE for row in await checkpoints(session_factory)
        )

    async def test_a_rerun_without_resume_also_ends_contiguous(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """`--resume` is an optimisation, not a correctness requirement.

        Redoing every chunk has to be safe, because that safety is what makes the
        flag optional — and it comes from the idempotent upsert (T1.4), not from the
        backfiller.
        """
        source = SyntheticCarbonSource(interrupt_on=3)
        first, _ = make_backfiller(session_factory, source)
        with pytest.raises(KeyboardInterrupt):
            await first.run(START, END)

        again, _ = make_backfiller(session_factory, SyntheticCarbonSource())
        report = await again.run(START, END, resume=False)

        assert_contiguous(await stored_timestamps(session_factory))
        assert report.skipped == 0  # nothing skipped without --resume
        assert report.all_done


@pytest.mark.usefixtures("clean")
class TestCheckpoints:
    async def test_a_completed_run_marks_every_chunk_done(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        backfiller, _ = make_backfiller(session_factory, SyntheticCarbonSource())

        report = await backfiller.run(START, END)

        rows = await checkpoints(session_factory)
        assert len(rows) == 5
        assert all(row.status is BackfillChunkStatus.DONE for row in rows)
        assert all(row.finished_at is not None for row in rows)
        assert sum(row.rows_written for row in rows) == report.rows_written == EXPECTED_PERIODS

    async def test_chunk_boundaries_are_recorded_not_just_a_high_water_mark(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Per-chunk rows, because a high-water mark cannot express a hole.

        A run that failed on chunk 3 while 4 and 5 succeeded is a real state, and
        "we reached chunk 2" would describe it wrongly in a way that silently
        refetches good data or skips bad.
        """
        backfiller, _ = make_backfiller(session_factory, SyntheticCarbonSource(fail_on={3}))

        await backfiller.run(START, END)

        rows = await checkpoints(session_factory)
        statuses = [row.status for row in rows]
        assert statuses.count(BackfillChunkStatus.FAILED) == 1
        assert statuses.count(BackfillChunkStatus.DONE) == 4
        # The failure is chunk 3, and chunks 4 and 5 completed after it.
        assert rows[2].status is BackfillChunkStatus.FAILED
        assert rows[3].status is BackfillChunkStatus.DONE

    async def test_a_failed_chunk_records_why_and_is_retried_on_resume(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        first, _ = make_backfiller(session_factory, SyntheticCarbonSource(fail_on={2}))
        report = await first.run(START, END)
        assert report.failed == 1

        failed = [
            r for r in await checkpoints(session_factory) if r.status is BackfillChunkStatus.FAILED
        ]
        assert failed[0].last_error is not None
        assert "down" in failed[0].last_error

        healthy = SyntheticCarbonSource()
        second, _ = make_backfiller(session_factory, healthy)
        resumed = await second.run(START, END, resume=True)

        assert resumed.all_done
        assert healthy.calls == 1  # only the previously failed chunk
        assert_contiguous(await stored_timestamps(session_factory))

    async def test_attempts_accumulate_across_runs(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # So a chunk that keeps failing reads as a pattern rather than as one bad
        # afternoon.
        first, _ = make_backfiller(session_factory, SyntheticCarbonSource(fail_on={1, 2, 3, 4, 5}))
        await first.run(START, END)
        second, _ = make_backfiller(session_factory, SyntheticCarbonSource(fail_on={1, 2, 3, 4, 5}))
        await second.run(START, END, resume=True)

        rows = await checkpoints(session_factory)
        # PENDING then FAILED in run one, PENDING then FAILED in run two.
        assert all(row.attempts >= 4 for row in rows)

    async def test_an_interrupted_chunk_is_not_mistaken_for_a_finished_one(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """`PENDING` must not be skipped by `--resume`.

        Only `DONE` is skipped. Treating "we started this" as "we finished this"
        would leave a partial chunk in place forever, and the gap would look like a
        quiet period on the grid.
        """
        source = SyntheticCarbonSource(interrupt_on=2)
        first, _ = make_backfiller(session_factory, source)
        with pytest.raises(KeyboardInterrupt):
            await first.run(START, END)

        pending = [
            r for r in await checkpoints(session_factory) if r.status is BackfillChunkStatus.PENDING
        ]
        assert len(pending) == 1
        interrupted_start = pending[0].chunk_start.replace(tzinfo=UTC)

        healthy = SyntheticCarbonSource()
        second, _ = make_backfiller(session_factory, healthy)
        await second.run(START, END, resume=True)

        assert interrupted_start in [w[0] for w in healthy.windows], "interrupted chunk not redone"
        assert_contiguous(await stored_timestamps(session_factory))


@pytest.mark.usefixtures("clean")
class TestPacing:
    async def test_a_delay_separates_chunks_but_not_the_last_one(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Sequential with a pause, on purpose.

        Concurrency here would buy a few minutes and risk a rate-limit backoff
        measured in hours, against a free public API whose budget is not ours.
        """
        backfiller, slept = make_backfiller(session_factory, SyntheticCarbonSource())

        await backfiller.run(START, END)

        # Five chunks, four gaps — a trailing sleep would slow the command for
        # nothing.
        assert slept == [0.5, 0.5, 0.5, 0.5]

    async def test_weather_is_backfilled_over_the_same_range(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        weather = SyntheticWeatherSource()
        backfiller, _ = make_backfiller(session_factory, SyntheticCarbonSource(), weather=weather)

        report = await backfiller.run(START, END)

        assert weather.calls == 5
        async with session_factory() as session:
            stmt = select(WeatherRow.ts).where(WeatherRow.region == REGION)
            hours = list((await session.execute(stmt)).scalars())
        assert len(hours) == 30 * 24
        assert report.all_done
        # Carbon and weather checkpoints are separate rows, or one would mark the
        # other complete.
        kinds = {row.kind for row in await checkpoints(session_factory)}
        assert kinds == {"carbon", "weather"}

    async def test_an_empty_range_does_nothing_at_all(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        source = SyntheticCarbonSource()
        backfiller, slept = make_backfiller(session_factory, source)

        report = await backfiller.run(START, START)

        assert isinstance(report, BackfillReport)
        assert report.outcomes == []
        assert source.calls == 0
        assert slept == []
