"""Per-job carbon attribution (T5.1, T5.2).

Every number the results chapter reports comes from here, so the DoD is exacting: a
hand-computed scenario matching to 0.1 gCO2eq, a spy proving the forecast is never touched,
and a negative saving stored honestly.

The last two are the ones that make the results defensible rather than merely favourable.
A counterfactual built on a forecast is unfalsifiable; a total that silently drops its
losses is not a measurement.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.attribution.energy import EnergySource, job_energy, measured_runtime_s
from cas.attribution.engine import attribute, persist
from cas.core.errors import DataQualityError
from cas.core.settings import EnergySettings
from cas.core.states import JobState
from cas.core.tables import AttributionRow, CarbonIntensityRow, JobRow

pytestmark = pytest.mark.integration

REGION = "TEST-ATTRIB"
REF = "TEST-ATTRIB"
T0 = datetime(2026, 7, 1, tzinfo=UTC)
ENERGY = EnergySettings()

#: A clean night and a dirty evening, half-hourly. Deliberately flat within each window so
#: the arithmetic below can be done on paper.
CLEAN = 100.0
DIRTY = 400.0


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    yield
    async with session_factory() as db, db.begin():
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))
        await db.execute(delete(CarbonIntensityRow).where(CarbonIntensityRow.region == REGION))


async def seed_intensity(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    start: datetime,
    hours: int,
    value_at,
) -> None:
    """Half-hourly observed rows over `[start, start + hours)`."""
    async with session_factory() as db, db.begin():
        for step in range(hours * 2):
            ts = start + timedelta(minutes=30 * step)
            db.add(
                CarbonIntensityRow(
                    region=REGION,
                    ts=ts,
                    intensity_gco2_kwh=value_at(ts),
                    source="test",
                    is_estimated=False,
                )
            )


async def make_job(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    submitted_at: datetime,
    dispatched_at: datetime,
    runtime_h: float,
    energy_estimate_kwh: float | None = None,
    duration_est_s: int | None = None,
    cpu_cores: float = 4,
    mem_gb: float = 16,
) -> JobRow:
    job = JobRow(
        id=uuid4(),
        submitted_at=submitted_at,
        deadline=submitted_at + timedelta(hours=24),
        duration_est_s=duration_est_s or int(runtime_h * 3600),
        cpu_cores=cpu_cores,
        mem_gb=mem_gb,
        state=JobState.COMPLETED,
        assigned_region=REGION,
        dispatched_at=dispatched_at,
        completed_at=dispatched_at + timedelta(hours=runtime_h),
        energy_estimate_kwh=energy_estimate_kwh,
        external_ref=f"{REF}-{uuid4().hex[:8]}",
    )
    async with session_factory() as db, db.begin():
        db.add(job)
    return job


class TestMeasuredRuntime:
    async def test_runtime_comes_from_the_clock_not_the_estimate(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A saving computed from `duration_est_s` would be a claim about the schedule
        rather than about the job — the same mistake as building a counterfactual on a
        forecast, in a different place."""
        job = await make_job(
            session_factory,
            submitted_at=T0,
            dispatched_at=T0 + timedelta(hours=2),
            runtime_h=3.0,
            duration_est_s=3600,  # estimated one hour, ran three
        )

        assert measured_runtime_s(job) == 3 * 3600

    async def test_an_unfinished_job_has_no_runtime(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # None rather than a fallback: a job with no measured window has no attributable
        # emissions, and inventing a runtime would put a fabricated row into the results.
        job = await make_job(session_factory, submitted_at=T0, dispatched_at=T0, runtime_h=1.0)
        job.completed_at = None

        assert measured_runtime_s(job) is None
        assert job_energy(job, ENERGY) is None


class TestEnergy:
    async def test_the_model_uses_measured_runtime(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """4 cores, 16 GB -> 4*15 + 16*3 + 50 = 158 W. Over 2 measured hours with PUE 1.2:

        158 * 2 / 1000 * 1.2 = 0.3792 kWh
        """
        job = await make_job(session_factory, submitted_at=T0, dispatched_at=T0, runtime_h=2.0)

        measured = job_energy(job, ENERGY)

        assert measured is not None
        assert measured.kwh == pytest.approx(0.3792)
        assert measured.source is EnergySource.MODEL

    async def test_a_caller_supplied_figure_wins(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Someone who has measured their own workload knows more about it than a
        three-coefficient linear model does."""
        job = await make_job(
            session_factory,
            submitted_at=T0,
            dispatched_at=T0,
            runtime_h=2.0,
            energy_estimate_kwh=5.0,
        )

        measured = job_energy(job, ENERGY)

        assert measured is not None
        assert measured.kwh == 5.0
        assert measured.source is EnergySource.CALLER

    async def test_a_caller_figure_is_not_rescaled_but_is_flagged(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The caller declared a total, not a rate.

        Silently multiplying someone's stated figure would be inventing a number and
        attributing it to them. Using it unchanged has a real cost when the job overruns,
        so the caveat travels with the record instead of being hidden.
        """
        job = await make_job(
            session_factory,
            submitted_at=T0,
            dispatched_at=T0,
            runtime_h=4.0,
            duration_est_s=3600,  # 4x overrun
            energy_estimate_kwh=1.0,
        )

        measured = job_energy(job, ENERGY)

        assert measured is not None
        assert measured.kwh == 1.0
        assert measured.caveats
        assert "used unchanged" in measured.caveats[0]


class TestTheHandComputedScenario:
    """The DoD's exact case, to 0.1 gCO2eq."""

    async def test_a_deferred_job_saves_what_the_arithmetic_says(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Submitted at 18:00 into a dirty grid, deferred to 02:00 into a clean one.

        Intensity: 400 gCO2eq/kWh before midnight, 100 after.
        Job: 4 cores, 16 GB, 2 hours measured -> 0.3792 kWh (see TestEnergy).

            actual        = 0.3792 kWh * 100 = 37.92 gCO2eq   (02:00-04:00, clean)
            counterfactual= 0.3792 kWh * 400 = 151.68 gCO2eq  (18:00-20:00, dirty)
            avoided       = 151.68 - 37.92   = 113.76 gCO2eq
            slack         = 02:00 - 18:00    = 8 hours
        """
        submitted = T0 + timedelta(hours=18)
        dispatched = T0 + timedelta(hours=26)  # 02:00 the next day

        await seed_intensity(
            session_factory,
            start=T0 + timedelta(hours=17),
            hours=12,
            value_at=lambda ts: DIRTY if ts < T0 + timedelta(hours=24) else CLEAN,
        )
        job = await make_job(
            session_factory, submitted_at=submitted, dispatched_at=dispatched, runtime_h=2.0
        )

        async with session_factory() as db:
            result = await attribute(db, job, ENERGY)

        assert result is not None
        assert result.actual_gco2 == pytest.approx(37.92, abs=0.1)
        assert result.counterfactual_gco2 == pytest.approx(151.68, abs=0.1)
        assert result.avoided_gco2 == pytest.approx(113.76, abs=0.1)
        assert result.slack_consumed_h == pytest.approx(8.0)
        assert result.runtime_s == 7200


class TestNegativeSavings:
    async def test_a_job_deferred_into_a_dirtier_window_reports_a_loss(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**The test that keeps the results chapter honest.**

        The scheduler defers on a forecast and forecasts are wrong sometimes. Clamping at
        zero would make the total a sum of successes with the failures deleted — which is
        how a modest real saving becomes an impressive fictional one.
        """
        submitted = T0 + timedelta(hours=2)
        dispatched = T0 + timedelta(hours=10)

        await seed_intensity(
            session_factory,
            start=T0,
            hours=16,
            # Clean when it arrived, dirty when it finally ran — the forecast was wrong.
            value_at=lambda ts: CLEAN if ts < T0 + timedelta(hours=8) else DIRTY,
        )
        job = await make_job(
            session_factory, submitted_at=submitted, dispatched_at=dispatched, runtime_h=2.0
        )

        async with session_factory() as db:
            result = await attribute(db, job, ENERGY)

        assert result is not None
        assert result.avoided_gco2 < 0
        assert result.is_negative
        # 0.3792 * 400 - 0.3792 * 100 = 113.76 emitted *extra*.
        assert result.avoided_gco2 == pytest.approx(-113.76, abs=0.1)

    async def test_a_negative_saving_is_stored_unchanged(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        submitted = T0 + timedelta(hours=2)
        dispatched = T0 + timedelta(hours=10)
        await seed_intensity(
            session_factory,
            start=T0,
            hours=16,
            value_at=lambda ts: CLEAN if ts < T0 + timedelta(hours=8) else DIRTY,
        )
        job = await make_job(
            session_factory, submitted_at=submitted, dispatched_at=dispatched, runtime_h=2.0
        )

        async with session_factory() as db, db.begin():
            result = await attribute(db, job, ENERGY)
            assert result is not None
            await persist(db, result)

        async with session_factory() as db:
            stored = await db.get(AttributionRow, job.id)

        assert stored is not None
        assert stored.avoided_gco2 == pytest.approx(-113.76, abs=0.1)


class TestTheForecastIsNeverConsulted:
    """The DoD's spy, and the reason the results are falsifiable at all."""

    def test_attribution_has_no_forecast_dependency_at_all(self):
        """Checked on the module's imports, not at runtime.

        A runtime spy proves the forecast was not called *on the paths the test happened
        to exercise*. Reading the imports proves it cannot be called on any path, which is
        the stronger claim and the one the thesis makes.
        """
        import ast
        from pathlib import Path

        imported: set[str] = set()
        for name in ("engine.py", "energy.py"):
            tree = ast.parse(Path(f"src/cas/attribution/{name}").read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)

        forecast_modules = {name for name in imported if "forecast" in name}
        assert not forecast_modules, (
            f"attribution imports {forecast_modules}. A counterfactual built on a forecast "
            "is unfalsifiable — both integrals must use observed intensity."
        )

    async def test_a_forecast_spy_records_nothing_during_attribution(
        self, session_factory: async_sessionmaker[AsyncSession], monkeypatch
    ):
        """Belt and braces against a lazily-imported call the AST check would miss."""
        calls: list[Any] = []

        from cas.forecast import service as forecast_service

        async def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append((args, kwargs))
            raise AssertionError("attribution consulted the forecast")

        monkeypatch.setattr(forecast_service.ForecastService, "forecast", spy)

        await seed_intensity(session_factory, start=T0, hours=12, value_at=lambda _: CLEAN)
        job = await make_job(
            session_factory,
            submitted_at=T0 + timedelta(hours=1),
            dispatched_at=T0 + timedelta(hours=4),
            runtime_h=1.0,
        )

        async with session_factory() as db:
            result = await attribute(db, job, ENERGY)

        assert result is not None
        assert calls == []


class TestMissingObservations:
    async def test_a_gap_raises_rather_than_understating(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Skipping a missing period would silently reduce a number the thesis reports,
        and a partial integral is indistinguishable from a complete one once it is a
        single figure in a table."""
        # Intensity seeded only around the dispatch window, not around submission.
        await seed_intensity(
            session_factory, start=T0 + timedelta(hours=9), hours=4, value_at=lambda _: CLEAN
        )
        job = await make_job(
            session_factory,
            submitted_at=T0,
            dispatched_at=T0 + timedelta(hours=10),
            runtime_h=1.0,
        )

        async with session_factory() as db:
            with pytest.raises(DataQualityError, match="missing"):
                await attribute(db, job, ENERGY)


class TestIdempotence:
    async def test_reattributing_replaces_rather_than_duplicates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A job attributed twice would appear twice in every total, and the cumulative
        figure is the headline number of the results chapter."""
        await seed_intensity(session_factory, start=T0, hours=12, value_at=lambda _: CLEAN)
        job = await make_job(
            session_factory,
            submitted_at=T0 + timedelta(hours=1),
            dispatched_at=T0 + timedelta(hours=4),
            runtime_h=1.0,
        )

        for _ in range(3):
            async with session_factory() as db, db.begin():
                result = await attribute(db, job, ENERGY)
                assert result is not None
                await persist(db, result)

        async with session_factory() as db:
            rows = (
                await db.execute(
                    AttributionRow.__table__.select().where(AttributionRow.job_id == job.id)
                )
            ).all()

        assert len(rows) == 1


class TestIncompleteJobs:
    @pytest.mark.parametrize(
        "state", [JobState.QUEUED, JobState.SCHEDULED, JobState.RUNNING, JobState.FAILED]
    )
    async def test_only_completed_jobs_are_attributed(
        self, session_factory: async_sessionmaker[AsyncSession], state: JobState
    ):
        """A job that has not finished has not emitted its full footprint.

        Attributing a FAILED job in particular would credit a saving for work that was
        never done.
        """
        await seed_intensity(session_factory, start=T0, hours=12, value_at=lambda _: CLEAN)
        job = await make_job(
            session_factory,
            submitted_at=T0,
            dispatched_at=T0 + timedelta(hours=2),
            runtime_h=1.0,
        )
        job.state = state

        async with session_factory() as db:
            assert await attribute(db, job, ENERGY) is None
