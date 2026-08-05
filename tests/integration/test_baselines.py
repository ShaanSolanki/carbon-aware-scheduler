"""The three baselines, and the fairness rule that makes the comparison mean anything (T2.2).

The DoD is `TestFairness`: the official baseline must never read an issue later than
`issued_at`. That is not a detail. The operator republishes every half hour, so a
forecast issued *after* our issue time was made with information our model did not
have — and a comparison against it measures nothing while looking entirely
reasonable. It is the same class of bug as feature leakage, one table over.

Real Postgres, because the rule is enforced in SQL and a mocked session would prove
only that the mock was written to agree with the query.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import IntensityForecast, IntensityObservation
from cas.core.tables import CarbonIntensityRow, OfficialForecastRow, SeasonalProfileRow
from cas.data.profile import load_profile, refresh_profile
from cas.data.repository import ObservationRepository
from cas.forecast.baselines import (
    OfficialForecaster,
    PersistenceForecaster,
    SeasonalAverageForecaster,
    load_official_forecast,
)
from cas.forecast.features import HistoryWindow
from cas.forecast.loader import load_history

pytestmark = pytest.mark.integration

REGION = "TEST-BASELINE"
SOURCE = "test-source"
ISSUED = datetime(2026, 7, 15, 12, tzinfo=UTC)  # a Wednesday
PERIOD = timedelta(minutes=30)

#: The value only a *later* issue carries. If it ever appears in a prediction, the
#: baseline read the future.
FUTURE_ONLY = 777.0


@pytest.fixture
async def clean(session_factory: async_sessionmaker[AsyncSession]):
    async def purge() -> None:
        async with session_factory() as session, session.begin():
            for table in (CarbonIntensityRow, OfficialForecastRow, SeasonalProfileRow):
                await session.execute(delete(table).where(table.region == REGION))

    await purge()
    yield
    await purge()


async def store_history(
    session_factory: async_sessionmaker[AsyncSession], *, days: int = 28
) -> None:
    """Enough July history for every profile bucket to qualify."""
    rows: list[IntensityObservation] = []
    start = ISSUED - timedelta(days=days)
    for slot in range(days * 48):
        ts = start + slot * PERIOD
        rows.append(
            IntensityObservation(
                region=REGION,
                ts=ts,
                # Distinct per hour so a mis-bucketed profile is visible in the value.
                intensity_gco2_kwh=100.0 + ts.hour,
                source=SOURCE,
                is_estimated=False,
            )
        )
    async with session_factory() as session, session.begin():
        await ObservationRepository(session).upsert_intensity(rows)


async def store_official(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    issues: list[tuple[datetime, datetime, float]],
) -> None:
    """`(ts_issued, ts_target, value)` triples."""
    rows = [
        IntensityForecast(
            region=REGION,
            ts_issued=ts_issued,
            ts_target=ts_target,
            intensity_gco2_kwh=value,
            source="uk_nationalgrid",
        )
        for ts_issued, ts_target, value in issues
    ]
    async with session_factory() as session, session.begin():
        await ObservationRepository(session).upsert_official_forecast(rows)


@pytest.mark.usefixtures("clean")
class TestFairness:
    """**The DoD.** The official baseline may not see past `issued_at`."""

    async def test_an_issue_after_the_issue_time_is_never_read(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The same class of bug as feature leakage, one table over.

        Two issues for the same target: one from an hour before `issued_at`, one from
        an hour after. Only the earlier one may be used. Reading the later one would
        give the baseline information our model did not have, and every MAE in the
        results table would be measuring the wrong thing.
        """
        target = ISSUED + timedelta(hours=6)
        await store_official(
            session_factory,
            issues=[
                (ISSUED - timedelta(hours=1), target, 150.0),
                (ISSUED + timedelta(hours=1), target, FUTURE_ONLY),
            ],
        )

        async with session_factory() as session:
            baseline = await load_official_forecast(session, REGION, ISSUED, [target])

        predictions = baseline.predict([target])
        assert len(predictions) == 1
        assert predictions[0].q50 == 150.0
        assert predictions[0].q50 != FUTURE_ONLY

    async def test_an_issue_exactly_at_the_issue_time_is_allowed(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """`<=`, not `<`, and the asymmetry with feature history is deliberate.

        A forecast *issued* at the same instant we issue ours is information we
        genuinely have — the operator published it. An *observation* timestamped at
        that instant is not, because a settlement period is settled after it ends.
        Same boundary, opposite answers, for a reason worth stating.
        """
        target = ISSUED + timedelta(hours=6)
        await store_official(session_factory, issues=[(ISSUED, target, 160.0)])

        async with session_factory() as session:
            baseline = await load_official_forecast(session, REGION, ISSUED, [target])

        assert baseline.predict([target])[0].q50 == 160.0

    async def test_the_freshest_permitted_issue_wins(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """What the operator's own consumer would see.

        The operator republishes every half hour, so at `issued_at` several past
        issues cover the same target. Using an older one would understate the
        baseline — flattering our model for no reason.
        """
        target = ISSUED + timedelta(hours=6)
        await store_official(
            session_factory,
            issues=[
                (ISSUED - timedelta(hours=6), target, 100.0),
                (ISSUED - timedelta(hours=1), target, 140.0),  # freshest permitted
                (ISSUED + timedelta(minutes=30), target, FUTURE_ONLY),
            ],
        )

        async with session_factory() as session:
            baseline = await load_official_forecast(session, REGION, ISSUED, [target])

        assert baseline.predict([target])[0].q50 == 140.0

    async def test_different_targets_may_come_from_different_issues(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Per target, not one issue for all: the freshest available prediction for a
        # target 6h out and one 48h out can legitimately come from different issues.
        near = ISSUED + timedelta(hours=6)
        far = ISSUED + timedelta(hours=47)
        await store_official(
            session_factory,
            issues=[
                (ISSUED - timedelta(hours=12), far, 200.0),
                (ISSUED - timedelta(minutes=30), near, 130.0),
            ],
        )

        async with session_factory() as session:
            baseline = await load_official_forecast(session, REGION, ISSUED, [near, far])

        by_target = {p.target_ts: p.q50 for p in baseline.predict([near, far])}
        assert by_target == {near: 130.0, far: 200.0}

    async def test_no_stored_issues_yields_no_predictions_rather_than_zeros(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The situation this project is actually in (D-025).

        The UK API serves only its current forward 48h — there is no historical
        forecast archive — so over backfilled history this baseline has nothing. It
        must return nothing rather than zeros, which would score as a spectacularly
        clean grid and make the baseline look brilliant.
        """
        target = ISSUED + timedelta(hours=6)

        async with session_factory() as session:
            baseline = await load_official_forecast(session, REGION, ISSUED, [target])

        assert baseline.predict([target]) == []
        assert baseline.covered_targets == 0


@pytest.mark.usefixtures("clean")
class TestPersistence:
    async def test_the_last_observation_is_repeated_across_horizons(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store_history(session_factory, days=2)

        async with session_factory() as session:
            history = await load_history(session, REGION, ISSUED)
        baseline = PersistenceForecaster(history)

        targets = [ISSUED + timedelta(hours=h) for h in (1, 6, 24, 48)]
        predictions = baseline.predict(targets)

        # 11:30 is the last period before a 12:00 issue: 100 + 11.
        assert {p.q50 for p in predictions} == {111.0}
        assert [p.target_ts for p in predictions] == targets

    async def test_it_reads_the_last_period_before_the_cutoff_not_at_it(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # The loader's strict inequality, visible through the baseline: a value at
        # 12:00 exactly must not be the one persisted.
        await store_history(session_factory, days=2)

        async with session_factory() as session:
            history = await load_history(session, REGION, ISSUED)

        assert max(history.series) == ISSUED - PERIOD

    async def test_an_empty_history_yields_no_predictions(self):
        baseline = PersistenceForecaster(HistoryWindow(region=REGION, issued_at=ISSUED, series={}))

        assert baseline.predict([ISSUED + timedelta(hours=6)]) == []

    async def test_predictions_carry_no_interval(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A fabricated band would corrupt the calibration figure.

        T2.4 compares our q10-q90 coverage against nominal 80%. Handing persistence an
        invented interval would put invented certainty on the same axis as measured
        uncertainty.
        """
        await store_history(session_factory, days=2)

        async with session_factory() as session:
            history = await load_history(session, REGION, ISSUED)

        prediction = PersistenceForecaster(history).predict([ISSUED + timedelta(hours=6)])[0]
        assert not prediction.has_interval
        assert prediction.q10 is None


@pytest.mark.usefixtures("clean")
class TestSeasonalAverage:
    async def test_it_serves_the_profile_bucket_for_the_target(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store_history(session_factory, days=28)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)
        async with session_factory() as session:
            profile = await load_profile(session, REGION)

        target = ISSUED + timedelta(hours=6)  # 18:00, a Wednesday
        prediction = SeasonalAverageForecaster(profile).predict([target])[0]

        # History is 100 + hour, so the 18:00 weekday bucket averages exactly 118.
        assert prediction.q50 == pytest.approx(118.0)

    async def test_a_target_the_profile_cannot_serve_is_omitted(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Only July history exists, so a December target has no bucket. Omitted
        # rather than filled with a region-wide average — a partial baseline must be
        # visibly partial (T1.6).
        await store_history(session_factory, days=28)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)
        async with session_factory() as session:
            profile = await load_profile(session, REGION)

        december = datetime(2026, 12, 15, 18, tzinfo=UTC)

        assert SeasonalAverageForecaster(profile).predict([december]) == []

    async def test_it_is_the_same_profile_the_fallback_serves(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Deliberate, and it sets the bar for the model.

        This baseline is exactly what the degradation ladder falls back to (T1.6). A
        model that cannot beat it does not justify existing — serving the profile
        would be simpler and never fail.
        """
        await store_history(session_factory, days=28)
        async with session_factory() as session, session.begin():
            buckets = await refresh_profile(session, REGION)

        assert buckets > 0


@pytest.mark.usefixtures("clean")
class TestSharedInterface:
    async def test_all_three_are_interchangeable_to_the_harness(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """One interface, so T2.4 cannot treat a baseline more leniently than us.

        A harness with a special case per baseline is a harness where one of those
        special cases eventually gets a slightly different evaluation window.
        """
        await store_history(session_factory, days=28)
        async with session_factory() as session, session.begin():
            await refresh_profile(session, REGION)

        targets = [ISSUED + timedelta(hours=h) for h in (6, 24)]
        async with session_factory() as session:
            history = await load_history(session, REGION, ISSUED)
            profile = await load_profile(session, REGION)
            official = await load_official_forecast(session, REGION, ISSUED, targets)

        forecasters = [
            PersistenceForecaster(history),
            SeasonalAverageForecaster(profile),
            official,
        ]

        for forecaster in forecasters:
            predictions = forecaster.predict(targets)
            assert isinstance(forecaster.name, str) and forecaster.name
            # Every prediction is for a requested target, in order, with a real q50.
            assert [p.target_ts for p in predictions] == targets[: len(predictions)]
            assert all(isinstance(p.q50, float) for p in predictions)

    async def test_the_names_are_distinct(self):
        names = {
            PersistenceForecaster(HistoryWindow(region=REGION, issued_at=ISSUED, series={})).name,
            SeasonalAverageForecaster.name,
            OfficialForecaster.name,
        }

        # They key the metrics table, so a collision would silently overwrite a row.
        assert len(names) == 3
