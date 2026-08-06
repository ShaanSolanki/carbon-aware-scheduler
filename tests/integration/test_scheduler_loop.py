"""Rolling re-optimisation against real Redis and real Postgres (T3.5).

The DoD is two properties, and neither can be checked against a mock: two concurrent ticks
solve exactly once, and a tick that raises still releases the lock. A fake Redis would be
asserting that the test double behaves, which is not the question.

The forecast is stubbed — but only the forecast. It is the one input whose value would
otherwise depend on which model happened to be trained on the machine running the suite,
and these tests are about the tick, not about the model.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import redis.asyncio as aioredis
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import EnergySettings, GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.tables import JobEventRow, JobRow
from cas.schedule.lock import KEY, TickLock, for_solver
from cas.schedule.loop import SchedulerLoop
from cas.schedule.submission import SubmissionService

pytestmark = pytest.mark.integration

REF = "TEST-LOOP"
HOUR = timedelta(hours=1)
REGION = "TEST-LOOP-REGION"

#: A pronounced trough at 03:00-04:00 so a correct tick has an obvious right answer.
CHEAP_HOUR = 3


class StubForecast:
    """Returns a fixed 48-hour curve, or raises if `fail` is set.

    Not a mock of `ForecastService` — it implements the one method the loop calls, so a
    signature change breaks it loudly instead of being silently absorbed.
    """

    def __init__(self, *, fail: bool = False, empty: bool = False) -> None:
        self.fail = fail
        self.empty = empty
        self.calls = 0

    async def forecast(self, region: str, *, horizon_h: int = 48, now: Any = None) -> Any:
        self.calls += 1
        if self.fail:
            raise RuntimeError("no model available")

        origin = (now or datetime.now(UTC)).replace(minute=0, second=0, microsecond=0)
        points = (
            []
            if self.empty
            else [
                {
                    "ts": (origin + timedelta(hours=h)).isoformat(),
                    "q50": 80.0 if (origin + timedelta(hours=h)).hour == CHEAP_HOUR else 300.0,
                    "q10": 60.0,
                    "q90": 120.0,
                }
                for h in range(horizon_h + 1)
            ]
        )
        return type("Response", (), {"points": points})()


@pytest.fixture
async def loop_service(
    session_factory: async_sessionmaker[AsyncSession],
    redis_client: aioredis.Redis,
) -> SchedulerLoop:
    return SchedulerLoop(
        session_factory=session_factory,
        forecast=StubForecast(),  # type: ignore[arg-type]
        redis=redis_client,
        scheduler=SchedulerSettings(capacity_cores=64, capacity_mem_gb=256),
        energy=EnergySettings(),
        region=REGION,
    )


@pytest.fixture
async def submit(
    session_factory: async_sessionmaker[AsyncSession],
) -> SubmissionService:
    return SubmissionService(
        session_factory=session_factory,
        scheduler=SchedulerSettings(),
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession], redis_client: aioredis.Redis):
    await redis_client.delete(KEY)
    yield
    await redis_client.delete(KEY)
    async with session_factory() as db, db.begin():
        # See tests/integration/test_submission.py for why the trigger has to be lifted.
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


async def queue_job(
    submit: SubmissionService, *, now: datetime, hours: float = 24.0, ref: str = REF
):
    spec = JobSpec(
        deadline=now + timedelta(hours=hours),
        duration_est_s=3600,
        resources=ResourceEstimate(cpu_cores=2, mem_gb=8),
        external_ref=ref,
    )
    return await submit.submit(spec, now=now)


class TestTheLock:
    """The DoD's first half."""

    async def test_two_concurrent_ticks_solve_exactly_once(
        self, loop_service: SchedulerLoop, submit: SubmissionService
    ):
        """Not "one wins" — one runs and the other is *told* it did not.

        Two ticks solving the same queue against the same forecast would race to write
        conflicting placements, and the plan that survives would be whichever finished
        second rather than the one anybody reasoned about.
        """
        now = datetime.now(UTC)
        await queue_job(submit, now=now)

        first, second = await asyncio.gather(loop_service.tick(now=now), loop_service.tick(now=now))

        assert sorted([first.ran, second.ran]) == [False, True]
        skipped = first if not first.ran else second
        assert skipped.skipped_reason == "lock held by another tick"

    async def test_a_tick_that_raises_still_releases_the_lock(self, redis_client: aioredis.Redis):
        """The DoD's second half.

        A tick that keeps the lock on the way out stops the scheduler until the TTL
        expires — and the TTL is deliberately long, because it also has to survive a slow
        solve.
        """
        with pytest.raises(RuntimeError, match="boom"):
            async with TickLock(redis=redis_client, ttl_ms=for_solver(5.0)) as lock:
                assert lock.acquired
                raise RuntimeError("boom")

        assert await redis_client.get(KEY) is None

    async def test_the_lock_is_released_on_the_happy_path_too(
        self, loop_service: SchedulerLoop, submit: SubmissionService, redis_client: aioredis.Redis
    ):
        now = datetime.now(UTC)
        await queue_job(submit, now=now)

        await loop_service.tick(now=now)

        assert await redis_client.get(KEY) is None

    async def test_releasing_never_deletes_another_holders_lock(self, redis_client: aioredis.Redis):
        """A tick that outruns its TTL must not delete the lock that replaced it.

        Simulated by expiring the first holder's key and letting a second take it: an
        unconditional DEL on the way out would hand the scheduler two concurrent ticks,
        which is the exact failure the lock exists to prevent.
        """
        first = TickLock(redis=redis_client, ttl_ms=1000)
        await first.__aenter__()
        assert first.acquired

        await redis_client.delete(KEY)  # stands in for the TTL expiring
        second = TickLock(redis=redis_client, ttl_ms=for_solver(5.0))
        await second.__aenter__()
        assert second.acquired

        await first.__aexit__(None, None, None)

        # The second holder's lock survived the first holder's release.
        assert await redis_client.get(KEY) is not None
        await second.__aexit__(None, None, None)

    async def test_a_ttl_too_short_to_cover_a_solve_is_refused(self, redis_client: aioredis.Redis):
        # A lock expiring mid-solve produces two concurrent ticks silently.
        with pytest.raises(ValueError, match="too short"):
            TickLock(redis=redis_client, ttl_ms=100)

    def test_the_ttl_exceeds_the_solver_time_limit(self):
        assert for_solver(5.0) > 5000


class TestScheduling:
    async def test_a_queued_job_is_placed_in_the_cheap_window(
        self,
        loop_service: SchedulerLoop,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """The behaviour the project claims, end to end through the real tick."""
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        result = await queue_job(submit, now=now, hours=30)

        tick = await loop_service.tick(now=now)

        assert tick.ran
        assert tick.scheduled == 1
        async with session_factory() as db:
            row = await db.get(JobRow, result.job_id)
        assert row is not None
        assert row.state is JobState.SCHEDULED
        assert row.assigned_slot is not None
        assert row.assigned_slot.hour == CHEAP_HOUR

    async def test_the_decision_records_why(
        self,
        loop_service: SchedulerLoop,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """CONVENTIONS §6, and the thesis' evidence trail.

        "The scheduler chose 03:00" is an assertion. "It chose 03:00 at 80 gCO2eq/kWh over
        the alternatives, saving X" is a finding somebody can check.
        """
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        result = await queue_job(submit, now=now, hours=30)

        await loop_service.tick(now=now)

        async with session_factory() as db:
            events = (
                (
                    await db.execute(
                        select(JobEventRow)
                        .where(JobEventRow.job_id == result.job_id)
                        .order_by(JobEventRow.id)
                    )
                )
                .scalars()
                .all()
            )

        decision = next(e for e in events if e.event == "SCHEDULED")
        assert decision.detail["forecast_gco2_kwh"] == 80.0
        assert decision.detail["expected_gco2"] is not None
        assert decision.detail["alternatives"]
        assert decision.detail["saved_vs_next_best_gco2"] > 0

    async def test_a_second_tick_does_not_rewrite_an_unchanged_placement(
        self,
        loop_service: SchedulerLoop,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """An event every five minutes for a job that did not move would bury the
        decisions that did."""
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        result = await queue_job(submit, now=now, hours=30)

        await loop_service.tick(now=now)
        second = await loop_service.tick(now=now)

        assert second.scheduled == 0
        async with session_factory() as db:
            events = (
                (await db.execute(select(JobEventRow).where(JobEventRow.job_id == result.job_id)))
                .scalars()
                .all()
            )
        assert [e.event for e in events].count("SCHEDULED") == 1

    async def test_an_empty_queue_is_not_an_error(self, loop_service: SchedulerLoop):
        result = await loop_service.tick(now=datetime.now(UTC))

        assert result.ran
        assert result.skipped_reason == "no live jobs"

    async def test_latest_safe_start_is_never_touched_by_a_tick(
        self,
        loop_service: SchedulerLoop,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """ARCHITECTURE §7's independence, asserted rather than assumed.

        If a tick could move the bound, a bad solve could push a deadline out — which is
        precisely the coupling between solver and guard the design forbids.
        """
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        result = await queue_job(submit, now=now, hours=30)
        async with session_factory() as db:
            before = (await db.get(JobRow, result.job_id)).latest_safe_start  # type: ignore[union-attr]

        await loop_service.tick(now=now)

        async with session_factory() as db:
            after = (await db.get(JobRow, result.job_id)).latest_safe_start  # type: ignore[union-attr]
        assert after == before


class TestDegradation:
    async def test_an_unreachable_forecast_leaves_the_queue_alone(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        redis_client: aioredis.Redis,
        submit: SubmissionService,
    ):
        """Nothing is scheduled and nothing is broken.

        Inventing intensities would produce a confident wrong plan; the Safety Guard still
        governs every deadline in the meantime.
        """
        now = datetime.now(UTC)
        result = await queue_job(submit, now=now)
        loop_service = SchedulerLoop(
            session_factory=session_factory,
            forecast=StubForecast(fail=True),  # type: ignore[arg-type]
            redis=redis_client,
            scheduler=SchedulerSettings(),
            energy=EnergySettings(),
            region=REGION,
        )

        tick = await loop_service.tick(now=now)

        assert tick.ran
        assert tick.skipped_reason == "no forecast"
        async with session_factory() as db:
            row = await db.get(JobRow, result.job_id)
        assert row is not None
        assert row.state is JobState.QUEUED

    async def test_an_empty_forecast_is_treated_the_same_as_a_missing_one(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        redis_client: aioredis.Redis,
        submit: SubmissionService,
    ):
        # A forecast service that answers with no points is not a working forecast, and
        # treating it as one would schedule against an empty intensity map.
        now = datetime.now(UTC)
        await queue_job(submit, now=now)
        loop_service = SchedulerLoop(
            session_factory=session_factory,
            forecast=StubForecast(empty=True),  # type: ignore[arg-type]
            redis=redis_client,
            scheduler=SchedulerSettings(),
            energy=EnergySettings(),
            region=REGION,
        )

        assert (await loop_service.tick(now=now)).skipped_reason == "no forecast"
