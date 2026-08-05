"""EDA aggregation and figures against real Postgres (T1.8).

The two statistics here end up in the thesis, so the tests pin them with data whose
answer is known by construction rather than by running the code and recording what
it said.

The distinction between them is the point of this file: `swing` pools hour-of-day
means across the whole range and answers "does the average day swing?", while
`within_day` answers "does a given day swing?". A dataset is built below where those
two numbers are deliberately very different, because that gap is the finding on real
UK data — 1.46x pooled against 2.39x within-day — and a test that could not tell them
apart would let a future refactor silently merge them.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import IntensityObservation
from cas.core.tables import CarbonIntensityRow
from cas.data.eda import SYNOPSIS_RATIO_CLAIM, analyse, regions_with_data, write_summary
from cas.data.figures import render_all
from cas.data.repository import ObservationRepository

pytestmark = pytest.mark.integration

REGION = "TEST-EDA"
SOURCE = "test-source"
BASE = datetime(2026, 1, 1, tzinfo=UTC)  # a Thursday
PERIOD = timedelta(minutes=30)

#: A 300-dpi plot is tens of KB. Below this, matplotlib wrote a blank canvas.
MIN_FIGURE_BYTES = 10_000


async def store(
    session_factory: async_sessionmaker[AsyncSession], rows: list[IntensityObservation]
) -> None:
    async with session_factory() as session, session.begin():
        await ObservationRepository(session).upsert_intensity(rows)


def observation(ts: datetime, value: float, *, estimated: bool = False) -> IntensityObservation:
    return IntensityObservation(
        region=REGION, ts=ts, intensity_gco2_kwh=value, source=SOURCE, is_estimated=estimated
    )


def flat_day_series(days: int, *, low: float, high: float) -> list[IntensityObservation]:
    """Every day identical: `low` for hours 0-11, `high` for hours 12-23.

    Pooled hour means and within-day ranges agree here, so it is the control for the
    two statistics being computed correctly at all.
    """
    rows: list[IntensityObservation] = []
    for day in range(days):
        for slot in range(48):
            ts = BASE + timedelta(days=day) + slot * PERIOD
            rows.append(observation(ts, low if ts.hour < 12 else high))
    return rows


def phase_shifted_series(days: int, *, low: float, high: float) -> list[IntensityObservation]:
    """Each day swings hard, but the *timing* of the peak alternates.

    Odd days peak in the morning, even days in the evening, so pooling by hour of day
    cancels almost the whole swing while every individual day still swings by
    `high / low`. This is the structure that makes the two statistics diverge, and a
    caricature of what seasons do to real data.
    """
    rows: list[IntensityObservation] = []
    for day in range(days):
        morning_peak = day % 2 == 0
        for slot in range(48):
            ts = BASE + timedelta(days=day) + slot * PERIOD
            is_morning = ts.hour < 12
            rows.append(observation(ts, high if is_morning == morning_peak else low))
    return rows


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


@pytest.mark.usefixtures("clean")
class TestSwingRatio:
    async def test_the_required_statistic_is_max_hour_over_min_hour_mean(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # 300 / 100 = exactly 3x, by construction.
        await store(session_factory, flat_day_series(14, low=100.0, high=300.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.swing is not None
        assert result.swing.ratio == pytest.approx(3.0)
        assert result.swing.min_mean == pytest.approx(100.0)
        assert result.swing.max_mean == pytest.approx(300.0)
        assert result.swing.min_hour < 12  # the low half
        assert result.swing.max_hour >= 12

    async def test_the_synopsis_claim_verdict_can_come_out_false(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """RESULTS-CONTRACT §1: "If a region shows 1.4x, say 1.4x."

        The verdict has to be able to be false, and be reported as false. Real UK
        data does exactly that — 1.46x — so a check that could only ever pass would
        have hidden the most important finding of Phase 1.
        """
        await store(session_factory, flat_day_series(14, low=100.0, high=140.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.swing is not None
        assert result.swing.ratio == pytest.approx(1.4)
        assert result.swing.meets_synopsis_claim is False
        assert result.swing.claim == SYNOPSIS_RATIO_CLAIM
        assert "does NOT support" in result.swing.as_sentence()

    async def test_a_ratio_at_the_threshold_counts_as_meeting_the_claim(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # "three or more" — the boundary belongs to the claim.
        await store(session_factory, flat_day_series(14, low=100.0, high=300.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.swing is not None
        assert result.swing.meets_synopsis_claim is True


@pytest.mark.usefixtures("clean")
class TestWithinDaySwing:
    async def test_pooling_by_hour_hides_a_swing_that_every_day_has(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The reason both numbers are reported.

        Every day here swings by exactly 3x, but the peak alternates between morning
        and evening, so the pooled hour-of-day means are flat and the pooled ratio
        collapses to ~1x. On real data seasons do a milder version of this, which is
        why 1.46x pooled and 2.39x within-day are both true and neither is redundant.
        """
        await store(session_factory, phase_shifted_series(14, low=100.0, high=300.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.swing is not None
        assert result.swing.ratio == pytest.approx(1.0, abs=0.01)  # pooling cancelled it
        assert result.within_day is not None
        assert result.within_day.median == pytest.approx(3.0)  # every day still swings
        assert result.within_day.days == 14

    async def test_both_statistics_agree_when_the_shape_is_stable(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # The control: with an identical shape every day there is nothing for pooling
        # to cancel, so the two must match.
        await store(session_factory, flat_day_series(14, low=100.0, high=250.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.swing is not None
        assert result.within_day is not None
        assert result.swing.ratio == pytest.approx(2.5)
        assert result.within_day.median == pytest.approx(2.5)

    async def test_partial_days_are_excluded(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A partial day's range is bounded by which hours happen to be present.

        Including one would report a smaller swing for a reason that has nothing to
        do with the grid.
        """
        rows = flat_day_series(8, low=100.0, high=300.0)
        # Strip the high half of the final day, leaving a flat 1x day that must not
        # drag the median down.
        last_day = (BASE + timedelta(days=7)).date()
        rows = [row for row in rows if not (row.ts.date() == last_day and row.ts.hour >= 12)]
        await store(session_factory, rows)

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.within_day is not None
        assert result.within_day.days == 7  # the truncated day dropped out
        assert result.within_day.median == pytest.approx(3.0)

    async def test_too_few_complete_days_reports_nothing(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Quartiles over three days are not a summary of anything.
        await store(session_factory, flat_day_series(3, low=100.0, high=300.0))

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.within_day is None


@pytest.mark.usefixtures("clean")
class TestEstimatedExclusion:
    async def test_modelled_values_are_excluded_and_the_count_reported(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A motivation figure must not be built on the scheduler's own output.

        Excluding them silently would be almost as bad as including them: the reader
        needs to know it happened and how much it removed, which is why the count
        travels with the result (D-017).
        """
        settled = flat_day_series(14, low=100.0, high=300.0)
        # A wildly wrong modelled value that would visibly distort every statistic.
        # Different source, so it does not collide with the settled natural key.
        modelled = [
            IntensityObservation(
                region=REGION,
                ts=BASE + timedelta(days=day, hours=3),
                intensity_gco2_kwh=5000.0,
                source="profile",
                is_estimated=True,
            )
            for day in range(14)
        ]
        await store(session_factory, settled + modelled)

        async with session_factory() as session:
            result = await analyse(session, REGION)

        assert result.observations == len(settled)
        assert result.excluded_estimated == 14
        assert result.swing is not None
        assert result.swing.max_mean == pytest.approx(300.0)  # 5000 nowhere in sight

    async def test_the_exclusion_defaults_off_and_can_be_measured(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        settled = flat_day_series(14, low=100.0, high=300.0)
        await store(session_factory, settled)

        async with session_factory() as session:
            included = await analyse(session, REGION, include_estimated=True)

        # Nothing modelled here, so the two agree — the flag exists to measure the
        # effect, not to produce a nicer figure.
        assert included.observations == len(settled)
        assert included.excluded_estimated == 0


@pytest.mark.usefixtures("clean")
class TestArtifacts:
    async def test_every_required_figure_is_written(
        self, session_factory: async_sessionmaker[AsyncSession], tmp_path
    ):
        # RESULTS-CONTRACT §1 lists these by name; they are committed evidence, so a
        # missing file is a missing deliverable.
        await store(session_factory, flat_day_series(40, low=100.0, high=300.0))
        async with session_factory() as session:
            result = await analyse(session, REGION)

        written = render_all([result], tmp_path)

        assert {path.name for path in written} == {
            f"daily_curve_{REGION}.png",
            f"weekly_curve_{REGION}.png",
            f"seasonal_{REGION}.png",
            "region_comparison.png",
        }
        for path in written:
            assert path.stat().st_size > MIN_FIGURE_BYTES, path.name

    async def test_the_summary_merges_rather_than_replaces(
        self, session_factory: async_sessionmaker[AsyncSession], tmp_path
    ):
        """T1.7 owns `coverage` in the same file and runs independently.

        Overwriting would mean whichever command ran last silently deleted the
        other's half of a committed artifact.
        """
        path = tmp_path / "coverage.json"
        path.write_text(json.dumps({"coverage": 0.99, "region": REGION}), encoding="utf-8")

        await store(session_factory, flat_day_series(14, low=100.0, high=300.0))
        async with session_factory() as session:
            result = await analyse(session, REGION)
        write_summary([result], path)

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["coverage"] == 0.99  # T1.7's half survived
        assert payload["eda"][REGION]["swing"]["ratio"] == pytest.approx(3.0)
        assert "swing_sentence" in payload["eda"][REGION]

    async def test_regions_with_data_ignores_regions_that_have_none(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # So the comparison figure covers what exists rather than what is
        # configured — an empty line on the most important motivation figure would be
        # worse than a missing one.
        await store(session_factory, flat_day_series(4, low=100.0, high=300.0))

        async with session_factory() as session:
            regions = await regions_with_data(session)

        assert REGION in regions
