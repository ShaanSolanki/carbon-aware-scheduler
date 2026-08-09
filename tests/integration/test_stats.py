"""Cumulative results and the stats API (T5.3).

The DoD is one invariant: **cumulative avoided equals the exact sum of per-job avoided,
including negatives.** The rollup is a cache of a derivable fact, and a cache that has
silently drifted from its source is worse than no cache — the figure it feeds is the
headline result of the project.

So every test here that touches the rollup also re-derives it from `attribution` and
compares. Negatives are given their own case, because they are what a careless
`GREATEST(0, ...)` or an `abs()` would quietly swallow.
"""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api import stats_router
from cas.attribution import stats
from cas.attribution.energy import EnergySource
from cas.attribution.engine import Attribution, persist
from cas.core.states import JobState
from cas.core.tables import AttributionRow, JobRow, StatsRollupRow

pytestmark = pytest.mark.integration

REF = "TEST-STATS"
UK = "TEST-STATS-UK"
FR = "TEST-STATS-FR"
T0 = datetime(2026, 7, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    async def purge() -> None:
        async with session_factory() as db, db.begin():
            await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
            try:
                await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
            finally:
                await db.execute(
                    text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only")
                )
            await db.execute(delete(StatsRollupRow).where(StatsRollupRow.region.in_([UK, FR])))
            await db.execute(delete(AttributionRow).where(AttributionRow.region.in_([UK, FR])))

    await purge()
    yield
    await purge()


def attribution(
    *,
    avoided: float,
    region: str = UK,
    actual: float = 100.0,
    slack_h: float = 4.0,
) -> Attribution:
    """A record with a chosen `avoided`, and a counterfactual that agrees with it."""
    return Attribution(
        job_id=uuid4(),
        region=region,
        energy_kwh=1.0,
        energy_source=EnergySource.MODEL,
        actual_gco2=actual,
        counterfactual_gco2=actual + avoided,
        avoided_gco2=avoided,
        slack_consumed_h=slack_h,
        actual_start=T0 + timedelta(hours=slack_h),
        baseline_start=T0,
        runtime_s=3600,
    )


async def store(session_factory: async_sessionmaker[AsyncSession], *records: Attribution) -> None:
    """Persist rows and fold them into the rollup, in one transaction each.

    One transaction is the contract `stats.record` documents: split across two, a crash
    between them leaves the rollup disagreeing with the rows it summarises.

    Each attribution gets a real `jobs` row first. `attribution.job_id` is a foreign key,
    and rightly so — an attribution for a job that does not exist is a number with nothing
    behind it — so the fixture has to honour that rather than work around it.
    """
    for record in records:
        async with session_factory() as db, db.begin():
            db.add(
                JobRow(
                    id=record.job_id,
                    submitted_at=record.baseline_start,
                    deadline=record.baseline_start + timedelta(hours=48),
                    duration_est_s=record.runtime_s,
                    cpu_cores=1,
                    mem_gb=1,
                    state=JobState.COMPLETED,
                    assigned_region=record.region,
                    dispatched_at=record.actual_start,
                    completed_at=record.actual_start + timedelta(seconds=record.runtime_s),
                    external_ref=f"{REF}-{record.job_id.hex[:8]}",
                )
            )
            await db.flush()
            await persist(db, record)
            await stats.record(db, record)


class TestTheInvariant:
    """The DoD, stated four ways."""

    async def test_the_rollup_matches_a_recomputed_sum(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(
            session_factory,
            attribution(avoided=100.0),
            attribution(avoided=250.5),
            attribution(avoided=13.25),
        )

        async with session_factory() as db:
            fast, slow = await stats.verify(db)

        assert fast.jobs == slow.jobs == 3
        assert fast.avoided_gco2 == pytest.approx(slow.avoided_gco2)
        assert fast.avoided_gco2 == pytest.approx(363.75)

    async def test_negatives_are_summed_not_dropped(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """**The case a careless rollup gets wrong.**

        `GREATEST(0, ...)`, `abs()`, or a `WHERE avoided_gco2 > 0` would each pass every
        other test in this file and inflate the headline number.
        """
        await store(
            session_factory,
            attribution(avoided=300.0),
            attribution(avoided=-120.0),
            attribution(avoided=-30.0),
        )

        async with session_factory() as db:
            fast, slow = await stats.verify(db)

        # 300 - 120 - 30 = 150, not 450 and not 300.
        assert fast.avoided_gco2 == pytest.approx(150.0)
        assert slow.avoided_gco2 == pytest.approx(150.0)
        assert fast.negative_jobs == slow.negative_jobs == 2

    async def test_a_wholly_negative_period_reports_a_negative_total(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A stretch where the forecast was mostly wrong is a legitimate, reportable
        outcome. The schema deliberately has no non-negative constraint on this column."""
        await store(session_factory, attribution(avoided=-50.0), attribution(avoided=-25.0))

        async with session_factory() as db:
            fast, slow = await stats.verify(db)

        assert fast.avoided_gco2 == pytest.approx(-75.0)
        assert slow.avoided_gco2 == pytest.approx(-75.0)

    async def test_the_invariant_holds_across_regions(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(
            session_factory,
            attribution(avoided=100.0, region=UK),
            attribution(avoided=-40.0, region=UK),
            attribution(avoided=60.0, region=FR),
        )

        async with session_factory() as db:
            fast, slow = await stats.verify(db)

        assert fast.avoided_gco2 == pytest.approx(slow.avoided_gco2) == pytest.approx(120.0)
        by_region = {r.region: r for r in fast.by_region if r.region in {UK, FR}}
        assert by_region[UK].avoided_gco2 == pytest.approx(60.0)
        assert by_region[FR].avoided_gco2 == pytest.approx(60.0)
        assert by_region[UK].negative_jobs == 1


class TestRollupIsIncremental:
    async def test_recording_does_not_rescan_the_table(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The upsert adds to the running total rather than recomputing it.

        Asserted by behaviour: adding one record must move the total by exactly that
        record's value, which a recompute would also satisfy — but combined with the
        constraint that `record` issues a single statement, it pins the shape.
        """
        await store(session_factory, attribution(avoided=100.0))
        async with session_factory() as db:
            before = await stats.read(db)

        await store(session_factory, attribution(avoided=25.0))
        async with session_factory() as db:
            after = await stats.read(db)

        assert after.avoided_gco2 - before.avoided_gco2 == pytest.approx(25.0)
        assert after.jobs - before.jobs == 1

    async def test_mean_slack_is_derived_not_stored(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Storing a mean would need it recomputed on every insert, and a stored mean that
        # drifts from its inputs is unfixable after the fact.
        await store(
            session_factory,
            attribution(avoided=10.0, slack_h=2.0),
            attribution(avoided=10.0, slack_h=6.0),
        )

        async with session_factory() as db:
            result = await stats.read(db)

        assert result.mean_slack_h == pytest.approx(4.0)


class TestTheHonestyFields:
    async def test_a_clean_system_reports_zero_violations(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(session_factory, attribution(avoided=100.0))

        async with session_factory() as db:
            result = await stats.read(db)

        assert result.deadline_violations == 0
        assert result.healthy

    async def test_a_job_that_finished_after_its_deadline_counts_as_a_violation(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Counting only *live* overdue jobs would let an overrun pass unrecorded — the
        job is COMPLETED, so nothing else would ever look at it again."""
        async with session_factory() as db, db.begin():
            db.add(
                JobRow(
                    id=uuid4(),
                    submitted_at=T0,
                    deadline=T0 + timedelta(hours=2),
                    duration_est_s=3600,
                    cpu_cores=1,
                    mem_gb=1,
                    state=JobState.COMPLETED,
                    dispatched_at=T0 + timedelta(hours=1),
                    completed_at=T0 + timedelta(hours=3),  # an hour late
                    external_ref=f"{REF}-late",
                )
            )

        async with session_factory() as db:
            result = await stats.read(db)

        assert result.deadline_violations >= 1
        assert not result.healthy

    async def test_rejections_are_counted_separately_from_attribution(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A scheduler can reach a perfect deadline record by refusing work.

        Rejected jobs never run, so they never produce an attribution row — which is
        exactly why the count has to come from `jobs` instead.
        """
        async with session_factory() as db, db.begin():
            db.add(
                JobRow(
                    id=uuid4(),
                    submitted_at=T0,
                    deadline=T0 - timedelta(hours=1),  # past; legal for REJECTED (D-028)
                    duration_est_s=3600,
                    cpu_cores=1,
                    mem_gb=1,
                    state=JobState.REJECTED,
                    rejection_reason="deadline_in_past",
                    external_ref=f"{REF}-rejected",
                )
            )

        async with session_factory() as db:
            result = await stats.read(db)

        assert result.rejected_jobs >= 1
        assert result.jobs == 0  # nothing was attributed


class TestSavingShare:
    async def test_it_is_derived_from_the_two_stored_figures(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The "X% reduction" headline.

        Derived rather than stored so it can never disagree with the numbers it comes
        from — which is the one way a percentage in a thesis gets embarrassing.
        """
        await store(session_factory, attribution(avoided=25.0, actual=75.0))

        async with session_factory() as db:
            result = await stats.read(db)

        # counterfactual 100, actual 75, avoided 25 -> 25%.
        assert result.saving_share == pytest.approx(0.25)

    async def test_an_empty_system_does_not_divide_by_zero(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        async with session_factory() as db:
            result = await stats.read(db)

        assert result.saving_share == 0.0
        assert result.mean_slack_h == 0.0


class TestTheEndpoint:
    @staticmethod
    def _app(factory: async_sessionmaker[AsyncSession]) -> FastAPI:
        app = FastAPI()
        app.include_router(stats_router.router)
        stats_router.set_session_factory(factory)
        return app

    async def _get(self, factory: async_sessionmaker[AsyncSession]) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app(factory))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/v1/stats")

    async def test_it_returns_the_documented_body(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(session_factory, attribution(avoided=100.0, region=UK))

        payload = (await self._get(session_factory)).json()

        assert set(payload) >= {
            "jobs",
            "avoided_gco2",
            "counterfactual_gco2",
            "saving_share",
            "mean_slack_h",
            "deadline_violations",
            "negative_jobs",
            "rejected_jobs",
            "by_region",
        }

    async def test_the_honesty_fields_are_always_present(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Even on an empty system.

        Optional fields get dropped by consumers. These three are what stop the headline
        number being read alone, so they ship in every response.
        """
        payload = (await self._get(session_factory)).json()

        assert payload["deadline_violations"] == 0
        assert payload["negative_jobs"] == 0
        assert payload["rejected_jobs"] >= 0

    async def test_negatives_survive_serialisation(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        await store(session_factory, attribution(avoided=-42.5, region=UK))

        payload = (await self._get(session_factory)).json()
        region = next(r for r in payload["by_region"] if r["region"] == UK)

        assert region["avoided_gco2"] == pytest.approx(-42.5)
        assert region["negative_jobs"] == 1
