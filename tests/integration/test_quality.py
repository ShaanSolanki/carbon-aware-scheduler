"""Data quality checks against real Postgres (T1.7).

The DoD is two injections: a **gap** and an **outlier**, both of which must be
detected. Both are built on top of an otherwise clean synthetic series so the
detection is unambiguous — a check that fires on real data might be right or might
be reacting to something else.

The gate semantics matter as much as the detection. `passed` is what a CI step keys
off, so the tests below pin what makes it false: coverage under the floor, any
duplicate key, and staleness. An empty series fails too, which is the case a naive
implementation gets wrong — zero coverage over zero expectation is arithmetically
100%.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import IntensityObservation
from cas.core.tables import CarbonIntensityRow
from cas.data.quality import PERIOD_MINUTES, assess
from cas.data.repository import ObservationRepository

pytestmark = pytest.mark.integration

REGION = "TEST-QUALITY"
SOURCE = "test-source"
BASE = datetime(2026, 7, 1, tzinfo=UTC)
PERIOD = timedelta(minutes=PERIOD_MINUTES)
DAYS = 7
TOTAL = DAYS * 48


def clean_series(
    *, skip: set[int] | None = None, spikes: dict[int, float] | None = None
) -> list[IntensityObservation]:
    """A week of half-hourly data with a mild daily shape.

    The shape matters for the outlier check: a perfectly flat series has zero
    standard deviation, so nothing could ever be an outlier and the test would pass
    for the wrong reason.
    """
    skip = skip or set()
    spikes = spikes or {}
    series: list[IntensityObservation] = []
    for index in range(TOTAL):
        if index in skip:
            continue
        ts = BASE + index * PERIOD
        value = spikes.get(index, 200.0 + 20.0 * ((ts.hour % 6) - 3))
        series.append(
            IntensityObservation(
                region=REGION, ts=ts, intensity_gco2_kwh=value, source=SOURCE, is_estimated=False
            )
        )
    return series


async def store(
    session_factory: async_sessionmaker[AsyncSession], series: list[IntensityObservation]
) -> None:
    async with session_factory() as session, session.begin():
        await ObservationRepository(session).upsert_intensity(series)


@pytest.fixture
async def clean(session_factory: async_sessionmaker[AsyncSession]):
    async def purge() -> None:
        async with session_factory() as session, session.begin():
            await session.execute(
                delete(CarbonIntensityRow).where(CarbonIntensityRow.region == REGION)
            )

    await purge()
    yield
    await purge()


async def assess_region(session_factory: async_sessionmaker[AsyncSession], **kwargs: object):  # type: ignore[no-untyped-def]
    async with session_factory() as session:
        return await assess(session, REGION, **kwargs)  # type: ignore[arg-type]


@pytest.mark.usefixtures("clean")
class TestTheDoD:
    async def test_an_injected_gap_is_detected_with_its_duration(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**Mandatory.** Six consecutive periods removed — a three-hour hole.

        Reported as one gap with a duration, not six missing counts: 48 missing
        periods spread as 48 single holes is a flaky collector, and the same 48 in
        one block is a day the source was down. Those need different responses.
        """
        removed = {100, 101, 102, 103, 104, 105}
        await store(session_factory, clean_series(skip=removed))

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        assert len(report.gaps) == 1
        gap = report.gaps[0]
        assert gap.missing_periods == len(removed)
        assert gap.duration_h == pytest.approx(3.0)
        assert gap.start == (BASE + 100 * PERIOD).isoformat()
        assert report.actual_periods == TOTAL - len(removed)
        assert report.coverage == pytest.approx((TOTAL - len(removed)) / TOTAL)

    async def test_an_injected_outlier_is_detected(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**Mandatory.** One period at 900 gCO₂/kWh in a ~200 series."""
        await store(session_factory, clean_series(spikes={150: 900.0}))

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        flagged = {outlier.ts for outlier in report.outliers}
        assert (BASE + 150 * PERIOD).isoformat() in flagged
        assert any(outlier.value == 900.0 and outlier.z > 4 for outlier in report.outliers)

    async def test_outliers_are_reported_and_not_removed(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """CONVENTIONS §7: never delete raw observations.

        A 700 gCO₂/kWh half-hour in a UK winter evening is real. The check exists to
        make a human look, not to quietly delete inconvenient data — so the row is
        still there afterwards and coverage is untouched.
        """
        await store(session_factory, clean_series(spikes={150: 900.0}))

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        assert report.outliers
        assert report.actual_periods == TOTAL
        assert report.coverage == pytest.approx(1.0)
        assert report.max_intensity == 900.0  # still in the series

    async def test_a_clean_series_reports_no_gaps_or_outliers(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # The control. Without it, a check that flags everything would pass both
        # tests above.
        await store(session_factory, clean_series())

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        assert report.gaps == []
        assert report.outliers == []
        assert report.coverage == pytest.approx(1.0)
        assert report.passed


@pytest.mark.usefixtures("clean")
class TestTheGate:
    async def test_coverage_below_the_floor_fails(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # A tenth of the week missing.
        await store(session_factory, clean_series(skip=set(range(0, TOTAL, 10))))

        report = await assess_region(
            session_factory, min_coverage=0.98, now=BASE + timedelta(days=DAYS)
        )

        assert not report.passed
        assert any("coverage" in reason for reason in report.failures)

    async def test_the_floor_is_configurable(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(session_factory, clean_series(skip=set(range(0, TOTAL, 10))))

        lenient = await assess_region(
            session_factory, min_coverage=0.5, now=BASE + timedelta(days=DAYS)
        )

        assert lenient.passed

    async def test_a_stale_series_fails_even_at_full_coverage(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A complete series that stopped updating is the dangerous case.

        Coverage over its own extent is 100%, so a coverage check alone would call a
        dead collector healthy.
        """
        await store(session_factory, clean_series())

        report = await assess_region(
            session_factory,
            # A week after the last stored period.
            now=BASE + timedelta(days=DAYS + 7),
            max_staleness_h=3.0,
        )

        assert report.coverage == pytest.approx(1.0)
        assert report.stale
        assert not report.passed
        assert any("old" in reason for reason in report.failures)

    async def test_an_empty_series_fails_rather_than_passing_vacuously(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Zero over zero is arithmetically 100%.

        Reporting that would let an empty database sail through the gate it exists to
        guard — the single most important thing this check must not do.
        """
        report = await assess_region(session_factory)

        assert report.actual_periods == 0
        assert report.coverage == 0.0
        assert not report.passed

    async def test_the_no_data_reason_is_renderable(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Regression: `failures` used to crash on the empty report.

        `staleness_h` is None when there is no data, and the reason string formatted
        it with `:.1f`. The gate detected the failure correctly and then died trying
        to explain it — found by running the command for real, because the test above
        asserted `not passed` without ever reading `failures`.

        It also says something useful now: one sentence naming the actual condition,
        rather than three symptoms of it.
        """
        report = await assess_region(session_factory)

        assert report.failures == [
            "no observations stored for this region and range — run `cas backfill`"
        ]

    async def test_duplicate_keys_are_zero_and_that_is_a_real_check(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The primary key makes duplicates impossible, which is the point.

        A non-zero count would mean the schema is not what the code believes, and
        every aggregate computed afterwards is suspect. Cheap to check, catastrophic
        to assume.
        """
        await store(session_factory, clean_series())
        # Re-store the same series: the upsert must correct, never duplicate.
        await store(session_factory, clean_series())

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        assert report.duplicate_keys == 0
        assert report.actual_periods == TOTAL


@pytest.mark.usefixtures("clean")
class TestRangeSemantics:
    async def test_an_explicit_range_can_reveal_a_series_that_stops_early(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The question a default-extent check cannot answer.

        Coverage measured over the stored extent is always high, because the extent
        is defined by the data. Asking "is the range I am about to train on
        complete?" is a different question, and the honest one before a training run.
        """
        await store(session_factory, clean_series())  # one week

        # Ask about two weeks.
        report = await assess_region(
            session_factory,
            start=BASE,
            end=BASE + timedelta(days=14),
            now=BASE + timedelta(days=14),
        )

        assert report.expected_periods == 14 * 48
        assert report.actual_periods == TOTAL
        assert report.coverage == pytest.approx(0.5)
        assert not report.passed

    async def test_estimated_rows_are_counted_and_reported_separately(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # A series that is fully covered but wholly modelled is not the same
        # foundation as one that is measured, and the report must not blur them.
        series = clean_series()
        for observation in series[:48]:
            object.__setattr__(observation, "is_estimated", True)
        await store(session_factory, series)

        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        assert report.estimated_periods == 48
        assert report.estimated_fraction == pytest.approx(48 / TOTAL)

    async def test_the_report_serialises_to_the_committed_json_shape(
        self, session_factory: async_sessionmaker[AsyncSession], tmp_path
    ):
        # RESULTS-CONTRACT §1 lists coverage.json as committed evidence, so the
        # writer is part of the deliverable, not a debugging aid.
        await store(session_factory, clean_series(skip={10}))
        report = await assess_region(session_factory, now=BASE + timedelta(days=DAYS))

        written = report.write(tmp_path / "eda" / "coverage.json")

        assert written.exists()
        import json

        payload = json.loads(written.read_text(encoding="utf-8"))
        assert payload["region"] == REGION
        assert payload["coverage"] < 1.0
        assert payload["gaps"][0]["missing_periods"] == 1
        assert "min_coverage" in payload["thresholds"]
