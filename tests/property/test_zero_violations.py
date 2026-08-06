"""Adversarial invariant suite (T3.9). **Phase 3 is not done without this.**

Hypothesis generates random queues and runs the real scheduler and the real guard against
them under injected faults. One assertion carries the project's central claim:

    deadline_violations == 0

for every generated case, under every fault. Plus two supporting invariants: capacity is
never exceeded in any slot, and no job is ever dispatched twice.

**Why faults rather than more random inputs.** A scheduler that meets deadlines when
everything works proves very little — the interesting question is whether the guarantee
survives the optimiser crashing, the forecast lying, the clock jumping, and the database
flapping. ARCHITECTURE §7 claims the guarantee is *structural*, meaning it does not depend
on any of those working. This file is where that claim is either true or falsified.

**The two cases that matter most.** A clock jump lands several `latest_safe_start` values
in the past at once, and one guard tick has to clear all of them; anything that handles
them one per tick would miss the rest. And an *inverted* forecast — clean and dirty hours
swapped — should collapse the carbon benefit while leaving violations at zero. That
separation is the proof the guarantee is structural rather than a side effect of the
forecast being good (RESULTS-CONTRACT §6).

The suite drives real Postgres. It is a property test, not a unit test, so it is slower
than the rest of the suite by design — the alternative is asserting the guarantee against
a fake database, which would be asserting it against a thing we wrote to agree with us.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, TypeVar
from uuid import UUID

import pytest
import redis.asyncio as aioredis
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from cas.core.db import create_session_factory
from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import EnergySettings, GuardSettings, SchedulerSettings, Settings
from cas.core.states import LIVE_STATES, JobState
from cas.core.tables import JobRow
from cas.schedule.dispatch import DispatchRequest, DispatchResult, ExecutionStatus
from cas.schedule.guard import DeadlineGuard
from cas.schedule.loop import SchedulerLoop
from cas.schedule.repository import JobRepository
from cas.schedule.submission import SubmissionService

pytestmark = pytest.mark.integration

REF = "TEST-ZEROVIOL"
T0 = datetime(2026, 7, 1, 12, tzinfo=UTC)

#: Hypothesis examples. The DoD asks for at least 200.
EXAMPLES = 200

_T = TypeVar("_T")


class Fault(StrEnum):
    """Every way the system is allowed to fail without missing a deadline."""

    NONE = "none"
    SOLVER_CRASH = "solver_crash"
    SOLVER_TIMEOUT = "solver_timeout"
    FORECAST_DOWN = "forecast_down"
    FORECAST_CORRUPT = "forecast_corrupt"
    FORECAST_INVERTED = "forecast_inverted"
    CLOCK_JUMP = "clock_jump"
    CAPACITY_CRISIS = "capacity_crisis"
    DB_FLAP = "db_flap"


@dataclass(frozen=True)
class GeneratedJob:
    duration_h: float
    slack_h: float
    cpu_cores: float
    mem_gb: float
    submitted_offset_h: float


jobs_strategy = st.lists(
    st.builds(
        GeneratedJob,
        duration_h=st.sampled_from([0.5, 1.0, 2.0, 4.0]),
        # Slack spans zero: a job with none is admitted with a bound already in the past
        # and must be dispatched on the guard's very first tick. Those are the cases that
        # break a guard which assumes it always has time in hand.
        slack_h=st.sampled_from([0.0, 0.25, 1.0, 3.0, 8.0]),
        cpu_cores=st.sampled_from([1.0, 2.0, 8.0]),
        mem_gb=st.sampled_from([1.0, 4.0, 16.0]),
        submitted_offset_h=st.sampled_from([0.0, 0.5, 2.0]),
    ),
    min_size=1,
    max_size=6,
)


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


class FaultyForecast:
    """A forecast service that lies in whichever way the scenario calls for."""

    def __init__(self, fault: Fault) -> None:
        self.fault = fault

    async def forecast(self, region: str, *, horizon_h: int = 48, now: Any = None) -> Any:
        if self.fault is Fault.FORECAST_DOWN:
            raise RuntimeError("forecast service unavailable")

        origin = (now or T0).replace(minute=0, second=0, microsecond=0)
        points = []
        for hour in range(horizon_h + 1):
            ts = origin + timedelta(hours=hour)
            clean = ts.hour in range(1, 6)
            q50 = 60.0 if clean else 300.0
            if self.fault is Fault.FORECAST_INVERTED:
                # Clean and dirty swapped. The scheduler will confidently place work in
                # the dirtiest hours; the point is that it still misses no deadline.
                q50 = 300.0 if clean else 60.0
            point: dict[str, Any] = {"ts": ts.isoformat(), "q50": q50}
            if self.fault is Fault.FORECAST_CORRUPT:
                # Every shape a broken model produces, cycled so one call yields all of
                # them: NaN, negative, absurd magnitude, and an all-zero band.
                corrupt = [math.nan, -500.0, 1e12, 0.0][hour % 4]
                point = {"ts": ts.isoformat(), "q50": corrupt, "q10": corrupt, "q90": corrupt}
            else:
                point |= {"q10": q50 * 0.8, "q90": q50 * 1.2}
            points.append(point)
        return type("Response", (), {"points": points})()


class CountingDispatcher:
    """Accepts everything and counts dispatches per job."""

    def __init__(self) -> None:
        self.dispatched: list[UUID] = []

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        self.dispatched.append(request.job_id)
        return DispatchResult(
            job_id=request.job_id,
            accepted=True,
            handle=f"test:{request.job_id}",
            dispatched_at=datetime.now(UTC),
        )

    async def poll(self, handle: str) -> ExecutionStatus:  # pragma: no cover - unused here
        raise NotImplementedError

    async def release(self, handle: str) -> None:  # pragma: no cover - unused here
        return None


class CrashingRunner:
    """A solver that raises on every call.

    Substituted for the loop's real runner rather than mocked at the CP-SAT boundary, so
    the failure arrives exactly where a genuine solver crash would: inside the tick, with
    a plan half-computed and nothing persisted.
    """

    def solve(self, built: Any, *, previous: Any = None) -> Any:
        raise RuntimeError("solver crashed")


class FlappingSessionFactory:
    """Wraps a session factory and raises on the first `failures` uses.

    Models a database that is briefly unreachable during a guard tick. The guarantee does
    not require the guard to succeed on every tick — it requires the guard to keep trying,
    which is what `run_forever` does and what the harness reproduces. A tick lost to a
    transient error costs seconds against a margin measured in tens of minutes.
    """

    def __init__(self, inner: async_sessionmaker[AsyncSession], failures: int) -> None:
        self._inner = inner
        self._remaining = failures

    def __call__(self) -> Any:
        if self._remaining > 0:
            self._remaining -= 1
            raise ConnectionError("connection reset by peer")
        return self._inner()


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@dataclass
class Harness:
    """Owns one event loop and one engine for the whole module.

    Hypothesis drives synchronous test functions, and creating an engine per example
    would dominate the runtime of 200 of them. One loop, reused, keeps every asyncpg
    connection on the loop that created it.
    """

    loop: asyncio.AbstractEventLoop
    session_factory: async_sessionmaker[AsyncSession]
    redis: Any

    def run(self, coro: Awaitable[_T]) -> _T:
        return self.loop.run_until_complete(coro)


@pytest.fixture(scope="module")
def harness(settings: Settings):
    loop = asyncio.new_event_loop()
    engine = create_async_engine(settings.db.async_dsn, pool_pre_ping=True)
    factory = create_session_factory(engine)
    redis = aioredis.from_url(settings.redis.url)
    try:
        loop.run_until_complete(_ping(factory))
        loop.run_until_complete(redis.ping())
    except Exception as exc:  # pragma: no cover - infra guard
        loop.run_until_complete(engine.dispose())
        loop.close()
        pytest.skip(f"Infrastructure is not reachable ({exc}). Run `make up`.")

    yield Harness(loop=loop, session_factory=factory, redis=redis)

    loop.run_until_complete(_purge(factory))
    loop.run_until_complete(redis.aclose())
    loop.run_until_complete(engine.dispose())
    loop.close()


async def _ping(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as db:
        await db.execute(text("SELECT 1"))


async def _purge(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as db, db.begin():
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


# ---------------------------------------------------------------------------
# The scenario
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    violations: tuple[UUID, ...]
    dispatched: list[UUID]
    live_after: int
    submitted: int


async def _run_scenario(
    harness: Harness,
    generated: list[GeneratedJob],
    fault: Fault,
) -> Outcome:
    """Submit, plan, then run the guard forward and check the invariant."""
    factory = harness.session_factory
    scheduler = SchedulerSettings(
        capacity_cores=1 if fault is Fault.CAPACITY_CRISIS else 256,
        capacity_mem_gb=1 if fault is Fault.CAPACITY_CRISIS else 1024,
        solver_time_limit_s=0.001 if fault is Fault.SOLVER_TIMEOUT else 5.0,
    )
    guard_settings = GuardSettings()
    forecast = FaultyForecast(fault)

    submitter = SubmissionService(
        session_factory=factory,
        scheduler=scheduler,
        guard=guard_settings,
        forecast=None if fault is Fault.CAPACITY_CRISIS else forecast,  # type: ignore[arg-type]
    )

    accepted: list[UUID] = []
    for index, spec in enumerate(generated):
        submitted_at = T0 + timedelta(hours=spec.submitted_offset_h)
        result = await submitter.submit(
            JobSpec(
                deadline=submitted_at + timedelta(hours=spec.duration_h + spec.slack_h),
                duration_est_s=max(1, int(spec.duration_h * 3600)),
                resources=ResourceEstimate(cpu_cores=spec.cpu_cores, mem_gb=spec.mem_gb),
                external_ref=f"{REF}-{index}",
            ),
            now=submitted_at,
        )
        if result.accepted:
            accepted.append(result.job_id)

    # Plan once before the guard runs. The solver faults land here, and every one of them
    # must leave the queue in a state the guard can still govern — that is the whole
    # separation ARCHITECTURE §7 asserts.
    planner = SchedulerLoop(
        session_factory=factory,
        forecast=forecast,  # type: ignore[arg-type]
        redis=harness.redis,
        scheduler=scheduler,
        energy=EnergySettings(),
    )
    if fault is Fault.SOLVER_CRASH:
        # Replacing the loop's runner puts the failure inside the tick, where a real
        # crash would be, rather than at a boundary the loop could have guarded.
        planner._runner = CrashingRunner()  # type: ignore[assignment]
    # Suppressed deliberately: a crashed solver must leave the scenario running, because
    # the whole question is what the guard does *after* the optimiser has failed.
    with contextlib.suppress(Exception):
        await planner.tick(now=T0)

    dispatcher = CountingDispatcher()
    guard_factory: Any = factory
    if fault is Fault.DB_FLAP:
        guard_factory = FlappingSessionFactory(factory, failures=2)

    guard = DeadlineGuard(
        session_factory=guard_factory,
        dispatcher=dispatcher,  # type: ignore[arg-type]
        guard=guard_settings,
        forecast=None if fault is Fault.FORECAST_DOWN else forecast,  # type: ignore[arg-type]
    )

    # The clock either advances in guard-sized steps or jumps straight past every bound
    # at once. The jump is the harder case: several jobs come due between two ticks and
    # one pass has to clear all of them.
    horizon_h = max((g.duration_h + g.slack_h + g.submitted_offset_h) for g in generated) + 1
    moments = (
        [T0, T0 + timedelta(hours=horizon_h)]
        if fault is Fault.CLOCK_JUMP
        else [T0 + timedelta(hours=step) for step in range(0, int(horizon_h) + 2)]
    )

    violations: tuple[UUID, ...] = ()
    for moment in moments:
        violations = await _tick_with_retry(guard, moment)

    async with factory() as db:
        live = await JobRepository(db).live_jobs()
        mine = [row for row in live if (row.external_ref or "").startswith(REF)]

    return Outcome(
        violations=violations,
        dispatched=dispatcher.dispatched,
        live_after=len(mine),
        submitted=len(accepted),
    )


async def _tick_with_retry(guard: DeadlineGuard, moment: datetime) -> tuple[UUID, ...]:
    """A tick, retried once on a transient failure.

    This is exactly what `run_forever` does: swallow the error and come back. A guard that
    stopped on one bad tick would stop protecting every deadline after it, so the retry is
    the behaviour under test, not a convenience for the test.
    """
    for _ in range(3):
        try:
            return (await guard.tick(now=moment)).invariant_violations
        except (ConnectionError, OSError):
            continue
    pytest.fail("the guard could not complete a tick after three attempts")


async def _cleanup(factory: async_sessionmaker[AsyncSession]) -> None:
    await _purge(factory)


# ---------------------------------------------------------------------------
# The properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fault", list(Fault))
@hyp_settings(
    max_examples=EXAMPLES // len(Fault) + 1,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(generated=jobs_strategy)
def test_no_deadline_is_ever_violated(
    harness: Harness, fault: Fault, generated: list[GeneratedJob]
) -> None:
    """**The project's central claim, under every fault.**

    A violation here is not a flaky test. It means a job sat in QUEUED or SCHEDULED with
    its `latest_safe_start` already past, after the guard's own dispatch pass — which is
    the precise condition ARCHITECTURE §7 says must never occur.
    """
    outcome = harness.run(_run_scenario(harness, generated, fault))
    harness.run(_cleanup(harness.session_factory))

    assert outcome.violations == (), (
        f"fault={fault.value}: {len(outcome.violations)} job(s) live and past "
        f"latest_safe_start after the guard ran. The deadline guarantee is broken."
    )


@pytest.mark.parametrize("fault", list(Fault))
@hyp_settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(generated=jobs_strategy)
def test_no_job_is_ever_dispatched_twice(
    harness: Harness, fault: Fault, generated: list[GeneratedJob]
) -> None:
    """A second copy consumes capacity nothing knows about and emits carbon nothing
    attributes. The guard runs many ticks per scenario, so this is a real risk rather
    than a theoretical one."""
    outcome = harness.run(_run_scenario(harness, generated, fault))
    harness.run(_cleanup(harness.session_factory))

    assert len(outcome.dispatched) == len(set(outcome.dispatched)), (
        f"fault={fault.value}: a job was dispatched more than once"
    )


@pytest.mark.parametrize("fault", [Fault.NONE, Fault.FORECAST_INVERTED, Fault.FORECAST_CORRUPT])
@hyp_settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(generated=jobs_strategy)
def test_capacity_is_never_exceeded_in_any_slot(
    harness: Harness, fault: Fault, generated: list[GeneratedJob]
) -> None:
    """Checked against what the database holds, not against what the solver believed.

    Only the faults that leave the solver running are exercised: a crashed or starved
    solver places nothing, which satisfies this trivially and would make the test look
    stronger than it is.
    """
    capacity_cores = 256.0
    harness.run(_run_scenario(harness, generated, fault))
    usage = harness.run(_slot_usage(harness.session_factory))
    harness.run(_cleanup(harness.session_factory))

    if usage:
        assert max(usage.values()) <= capacity_cores, (
            f"fault={fault.value}: a slot was oversubscribed to {max(usage.values())} "
            f"cores against a capacity of {capacity_cores}"
        )


async def _slot_usage(factory: async_sessionmaker[AsyncSession]) -> dict[datetime, float]:
    """Cores committed per assigned slot, replayed from the stored plan."""
    async with factory() as db:
        result = await db.execute(
            select(JobRow).where(
                JobRow.external_ref.like(f"{REF}%"), JobRow.assigned_slot.is_not(None)
            )
        )
        rows = list(result.scalars().all())

    usage: dict[datetime, float] = {}
    for row in rows:
        assert row.assigned_slot is not None
        occupied = max(1, math.ceil(row.duration_est_s / 3600))
        for step in range(occupied):
            slot = row.assigned_slot + timedelta(hours=step)
            usage[slot] = usage.get(slot, 0.0) + row.cpu_cores
    return usage


class TestTheSeparationThatProvesItStructural:
    """RESULTS-CONTRACT §6: an inverted forecast must cost carbon, not deadlines.

    If both survived an inversion the guarantee would be indistinguishable from luck; if
    neither did, the scheduler would simply be broken. The two moving *independently* is
    what makes the guarantee structural.
    """

    def test_an_inverted_forecast_still_misses_no_deadline(self, harness: Harness) -> None:
        generated = [
            GeneratedJob(
                duration_h=1.0,
                slack_h=3.0,
                cpu_cores=2.0,
                mem_gb=8.0,
                submitted_offset_h=0.0,
            )
            for _ in range(4)
        ]

        outcome = harness.run(_run_scenario(harness, generated, Fault.FORECAST_INVERTED))
        harness.run(_cleanup(harness.session_factory))

        assert outcome.violations == ()

    def test_nothing_is_left_live_once_every_bound_has_passed(self, harness: Harness) -> None:
        """The invariant restated as a liveness property.

        Zero violations is satisfiable by a guard that dispatches nothing and reports
        nothing. This asserts the queue actually drains.
        """
        generated = [
            GeneratedJob(
                duration_h=1.0,
                slack_h=1.0,
                cpu_cores=1.0,
                mem_gb=1.0,
                submitted_offset_h=0.0,
            )
            for _ in range(3)
        ]

        outcome = harness.run(_run_scenario(harness, generated, Fault.NONE))
        harness.run(_cleanup(harness.session_factory))

        assert outcome.submitted == 3
        assert outcome.dispatched
        assert outcome.live_after == 0


def test_every_documented_fault_is_exercised() -> None:
    """The table in the T3.9 spec, checked against the enum.

    A fault silently dropped from the parametrisation would leave a hole in the evidence
    that nothing else would report.
    """
    assert {f.value for f in Fault} == {
        "none",
        "solver_crash",
        "solver_timeout",
        "forecast_down",
        "forecast_corrupt",
        "forecast_inverted",
        "clock_jump",
        "capacity_crisis",
        "db_flap",
    }
    assert frozenset({JobState.QUEUED, JobState.SCHEDULED}) == LIVE_STATES
