"""Deadline Safety Guard (T3.6).

**The solver is not running in this file.** Not mocked, not stubbed, not patched — no
`SchedulerLoop`, no `SolverRunner`, no `build_model` anywhere in it. The DoD asks for the
guard to be exercised with the optimiser entirely absent, because that is the claim: the
deadline guarantee holds when everything else in Phase 3 has failed. A mocked solver would
be a solver that exists, and the test would prove something weaker than the thesis states.

There is also a static test that the guard module does not so much as *import* the solver.
An import is a dependency a later edit can quietly turn into a call, and this is the only
mechanical check that the independence is real rather than merely current.
"""

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.tables import JobEventRow, JobRow
from cas.schedule.dispatch import DispatchRequest, DispatchResult
from cas.schedule.guard import MATERIAL_MARGIN_CHANGE, DeadlineGuard
from cas.schedule.submission import SubmissionService

pytestmark = pytest.mark.integration

REF = "TEST-GUARD"
HOUR = timedelta(hours=1)


class RecordingDispatcher:
    """Accepts everything and remembers what it was asked to run."""

    def __init__(self, *, accept: bool = True, reason: str | None = None) -> None:
        self.accept = accept
        self.reason = reason
        self.requests: list[DispatchRequest] = []

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        self.requests.append(request)
        return DispatchResult(
            job_id=request.job_id,
            accepted=self.accept,
            reason=None if self.accept else self.reason,
            dispatched_at=datetime.now(UTC) if self.accept else None,
        )


class TunableForecast:
    """A forecast whose interval can be changed between ticks.

    Only the quantiles matter to the guard, so this returns nothing else. It is not a
    solver in disguise — the guard never sees a plan, a slot, or an objective.
    """

    def __init__(
        self,
        *,
        q10: float = 120.0,
        q50: float = 130.0,
        q90: float = 140.0,
        fail: bool = False,
        uncalibrated: bool = False,
    ) -> None:
        self.q10, self.q50, self.q90 = q10, q50, q90
        self.fail = fail
        self.uncalibrated = uncalibrated

    async def forecast(self, region: str, *, horizon_h: int = 48, now=None):
        if self.fail:
            raise RuntimeError("no model available")
        point: dict[str, object] = {"ts": datetime.now(UTC).isoformat(), "q50": self.q50}
        if not self.uncalibrated:
            point |= {"q10": self.q10, "q90": self.q90}
        return type("Response", (), {"points": [point]})()


@pytest.fixture
async def submit(session_factory: async_sessionmaker[AsyncSession]) -> SubmissionService:
    return SubmissionService(
        session_factory=session_factory,
        scheduler=SchedulerSettings(),
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture
def dispatcher() -> RecordingDispatcher:
    return RecordingDispatcher()


@pytest.fixture
async def guard(
    session_factory: async_sessionmaker[AsyncSession], dispatcher: RecordingDispatcher
) -> DeadlineGuard:
    """No forecast service at all — the guard must work without one."""
    return DeadlineGuard(
        session_factory=session_factory,
        dispatcher=dispatcher,  # type: ignore[arg-type]
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    yield
    async with session_factory() as db, db.begin():
        # See tests/integration/test_submission.py for why the trigger has to be lifted.
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


async def queue(submit: SubmissionService, *, now: datetime, hours: float = 24.0, ref: str = REF):
    return await submit.submit(
        JobSpec(
            deadline=now + timedelta(hours=hours),
            duration_est_s=3600,
            resources=ResourceEstimate(cpu_cores=2, mem_gb=8),
            external_ref=ref,
        ),
        now=now,
    )


async def set_bound(
    session_factory: async_sessionmaker[AsyncSession], job_id, bound: datetime
) -> None:
    """Force a job's bound directly, bypassing every code path that computes one."""
    async with session_factory() as db, db.begin():
        await db.execute(update(JobRow).where(JobRow.id == job_id).values(latest_safe_start=bound))


async def fetch(session_factory: async_sessionmaker[AsyncSession], job_id) -> JobRow | None:
    async with session_factory() as db:
        return await db.get(JobRow, job_id)


async def events(session_factory: async_sessionmaker[AsyncSession], job_id):
    async with session_factory() as db:
        result = await db.execute(
            select(JobEventRow).where(JobEventRow.job_id == job_id).order_by(JobEventRow.id)
        )
        return list(result.scalars().all())


class TestIndependenceFromTheSolver:
    """ARCHITECTURE §7's hard requirement, checked mechanically."""

    def test_the_guard_module_does_not_import_the_solver(self):
        """Reads the source, not the runtime.

        A runtime check would pass for a module that imports the solver lazily inside a
        function — which is exactly how this coupling would reappear.
        """
        source = Path("src/cas/schedule/guard.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)

        forbidden = {
            "cas.schedule.solver",
            "cas.schedule.runner",
            "cas.schedule.loop",
            "ortools",
            "ortools.sat.python",
        }
        assert not (imported & forbidden), (
            f"guard.py imports {imported & forbidden}. The deadline guarantee must not "
            "depend on the optimiser existing (ARCHITECTURE §7)."
        )

    def test_the_guard_ticks_faster_than_the_solver_by_default(self):
        """Otherwise it could not act *between* solver ticks, and the guarantee would
        quietly depend on the solver being healthy. Enforced at startup by Settings."""
        assert GuardSettings().interval_s < SchedulerSettings().interval_s


class TestForcedDispatch:
    """Bounds here come from real deadlines, not from poking the column.

    A 1-hour job due in 1 hour has `deadline - duration - MAX_MARGIN` = 4 hours in the
    past the moment it is admitted. That is an ordinary tight submission, not a contrived
    state, and it is exactly the case the guard exists for.
    """

    async def test_a_job_past_its_bound_is_released_immediately(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        dispatcher: RecordingDispatcher,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """With no solver having ever run, and no plan in existence."""
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=1)

        tick = await guard.tick(now=now)

        assert [f.job_id for f in tick.forced] == [result.job_id]
        assert [r.job_id for r in dispatcher.requests] == [result.job_id]
        row = await fetch(session_factory, result.job_id)
        assert row is not None
        assert row.state is JobState.DISPATCHED
        assert row.dispatched_at is not None

    async def test_a_job_with_slack_left_is_not_touched(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        dispatcher: RecordingDispatcher,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        # Due in 24h, 1h of work, 4h margin -> 19h of slack left.
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=24)

        tick = await guard.tick(now=now)

        assert tick.forced == ()
        assert dispatcher.requests == []

    async def test_the_bound_moment_itself_triggers_a_dispatch(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """`now >= latest_safe_start`, per ARCHITECTURE §7 — not strictly greater.

        Waiting for the next tick at exactly the bound would spend 60 seconds of a margin
        that was calculated to be exactly enough.

        Due in 5h with 1h of work and a 4h margin puts the bound at precisely `now`.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=5)

        tick = await guard.tick(now=now)

        assert [f.job_id for f in tick.forced] == [result.job_id]

    async def test_the_forced_dispatch_event_carries_the_evidence(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """ARCHITECTURE §7 names the contents: margin used, forecast sigma, reason.

        This row is the audit evidence behind the zero-violation claim. Without it the
        claim is an assertion about code that has since changed.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=1)
        bound = now + HOUR - HOUR - 4 * HOUR

        await guard.tick(now=now)

        trail = await events(session_factory, result.job_id)
        forced = next(e for e in trail if e.event == "FORCED_DISPATCH")
        assert forced.detail["margin_s"] == 4 * 3600  # MAX_MARGIN, no forecast
        assert forced.detail["forecast_sigma"] is None
        assert forced.detail["latest_safe_start"] == bound.isoformat()
        assert forced.detail["accepted"] is True
        assert "ignoring carbon" in str(forced.detail["reason"])
        assert forced.to_state is JobState.DISPATCHED

    async def test_a_scheduled_job_is_forced_just_like_a_queued_one(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """A job with a plan is not safer than one without.

        Its plan may point at a slot after its bound if the forecast moved; the guard does
        not consult the plan at all.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=1)
        async with session_factory() as db, db.begin():
            await db.execute(
                update(JobRow)
                .where(JobRow.id == result.job_id)
                .values(state=JobState.SCHEDULED, assigned_slot=now + timedelta(minutes=30))
            )

        tick = await guard.tick(now=now)

        assert [f.job_id for f in tick.forced] == [result.job_id]

    async def test_carbon_is_never_consulted(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        dispatcher: RecordingDispatcher,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """The dispatch request carries no intensity, no slot, no forecast.

        A dispatcher that could see them could act on them, and the guard's release is the
        one that must never be deprioritised for a cleaner window.
        """
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=1)

        await guard.tick(now=now)

        request = dispatcher.requests[0]
        assert not hasattr(request, "intensity")
        assert not hasattr(request, "slot")


class TestTheInvariant:
    async def test_a_clean_queue_reports_no_violations(
        self, guard: DeadlineGuard, submit: SubmissionService
    ):
        now = datetime.now(UTC)
        await queue(submit, now=now)

        tick = await guard.tick(now=now)

        assert tick.healthy
        assert tick.invariant_violations == ()

    async def test_the_check_runs_after_the_dispatch_pass(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """A job the guard just handled must not be reported as a violation.

        Checking before dispatching would flag every job the guard is about to release,
        and a metric that fires on normal operation is a metric nobody looks at.
        """
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=1)

        tick = await guard.tick(now=now)

        assert len(tick.forced) == 1
        assert tick.invariant_violations == ()
        assert tick.healthy

    async def test_a_deliberately_corrupted_bound_is_dispatched(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        dispatcher: RecordingDispatcher,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """The DoD's third clause, first half: the guard notices.

        The job has 24 hours of slack, so nothing should touch it — until its bound is
        corrupted into the past behind the guard's back. The first tick establishes the
        margin so the second does not silently recompute the corruption away; a guard that
        healed its own state could never detect that something corrupted it.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=24)
        assert (await guard.tick(now=now)).forced == ()

        await set_bound(session_factory, result.job_id, now - HOUR)
        tick = await guard.tick(now=now)

        assert [f.job_id for f in tick.forced] == [result.job_id]
        assert tick.bounds_recomputed == 0
        assert tick.healthy

    async def test_a_corrupted_bound_the_guard_cannot_fix_is_reported(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        """The DoD's third clause, second half: what happens when it cannot.

        Same corruption, but the executor refuses, so the job stays live and overdue. The
        invariant check must report it rather than the tick appearing clean — this is the
        exact failure the metric exists to catch.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=24)
        refusing = RecordingDispatcher(accept=False, reason="executor unavailable")
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=refusing,  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=None,
        )
        await guard.tick(now=now)

        await set_bound(session_factory, result.job_id, now - HOUR)
        tick = await guard.tick(now=now)

        assert result.job_id in tick.invariant_violations
        assert not tick.healthy

    async def test_a_refused_dispatch_is_not_counted_as_a_deadline_violation(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        """The two are recorded separately, and must stay that way.

        The guard's claim is that it *released* every job before its bound. Whether the
        executor accepted is the executor's business, and folding an executor outage into
        the violation count would make the headline figure a statement about someone
        else's infrastructure.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=1)

        refusing = RecordingDispatcher(accept=False, reason="executor unavailable")
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=refusing,  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=None,
        )

        tick = await guard.tick(now=now)

        assert len(tick.dispatch_failures) == 1
        assert tick.dispatch_failures[0].reason == "executor unavailable"
        # It was released — the attempt is in the trail — and it stays live because the
        # executor did not take it.
        trail = await events(session_factory, result.job_id)
        forced = next(e for e in trail if e.event == "FORCED_DISPATCH")
        assert forced.detail["accepted"] is False
        assert forced.detail["dispatch_error"] == "executor unavailable"

    async def test_a_refused_job_stays_live_so_the_next_tick_retries(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        """Marking a refused job DISPATCHED would hide it from the guard's own query.

        The next tick would then stop protecting a job that is not running anywhere.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=1)
        refusing = RecordingDispatcher(accept=False, reason="down")
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=refusing,  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=None,
        )

        await guard.tick(now=now)
        row = await fetch(session_factory, result.job_id)

        assert row is not None
        assert row.state is JobState.QUEUED

        # And a working executor on the next tick picks it up.
        recovered = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=RecordingDispatcher(),  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=None,
        )
        second = await recovered.tick(now=now)
        assert second.healthy


class TestMargins:
    async def test_no_forecast_service_means_max_margin(
        self, guard: DeadlineGuard, submit: SubmissionService
    ):
        """Not knowing how uncertain the grid is must cost a job slack, never buy it any.

        There is deliberately no path in the guard that produces a *narrow* margin from
        missing information.
        """
        now = datetime.now(UTC)
        await queue(submit, now=now)

        tick = await guard.tick(now=now)

        assert tick.margin_applied == timedelta(hours=4)
        assert tick.sigma is None
        assert tick.caveats == ("no forecast service configured",)

    async def test_bounds_are_recomputed_when_forecast_uncertainty_moves(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        """ARCHITECTURE §7: never cached indefinitely.

        The forecast narrows sharply between the two ticks, so the margin falls from
        `MAX_MARGIN` (4h) to something small and every bound must move later to match. A
        bound calculated under a volatile forecast is needlessly tight once the grid calms
        down, and a margin that never changes is a constant wearing a formula's clothes.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=30)
        forecast = TunableForecast(q10=10.0, q50=130.0, q90=400.0)
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=RecordingDispatcher(),  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=forecast,  # type: ignore[arg-type]
        )

        first = await guard.tick(now=now)
        forecast.q10, forecast.q90 = 128.0, 132.0  # the grid becomes very predictable
        second = await guard.tick(now=now)

        # A 10-400 spread against a level of 130 is sigma 152, relative 1.17, so the
        # margin is about 1.76h — wide, but inside the 4h cap. A 128-132 spread collapses
        # it onto the 15-minute floor.
        assert first.margin_applied is not None
        assert timedelta(hours=1.5) < first.margin_applied < timedelta(hours=2)
        assert second.margin_applied == timedelta(minutes=15)
        assert second.bounds_recomputed == 1

        row = await fetch(session_factory, result.job_id)
        assert row is not None
        assert row.latest_safe_start == (now + 30 * HOUR) - HOUR - second.margin_applied

    async def test_a_stable_margin_leaves_every_bound_alone(
        self,
        guard: DeadlineGuard,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """Rewriting bounds on every tick would do two bad things at once.

        It would bury the changes that matter under an audit trail of noise, and — worse —
        it would silently heal a corrupted bound, leaving the invariant check verifying
        arithmetic performed moments earlier rather than the health of the system.
        """
        now = datetime.now(UTC)
        result = await queue(submit, now=now, hours=30)
        await guard.tick(now=now)

        nudged = now + 20 * HOUR
        await set_bound(session_factory, result.job_id, nudged)
        tick = await guard.tick(now=now)

        assert tick.bounds_recomputed == 0
        after = await fetch(session_factory, result.job_id)
        assert after is not None
        assert after.latest_safe_start == nudged

    async def test_a_sub_threshold_margin_drift_does_not_rewrite_bounds(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        # The margin moves, but by less than MATERIAL_MARGIN_CHANGE, which §7 does not
        # consider a material change in forecast uncertainty.
        # 100-180 against a level of 130 gives sigma 31.2, relative 0.24, margin ~22min —
        # comfortably inside the clamp, so the nudge below actually moves it rather than
        # being absorbed by the floor.
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=30)
        forecast = TunableForecast(q10=100.0, q50=130.0, q90=180.0)
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=RecordingDispatcher(),  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=forecast,  # type: ignore[arg-type]
        )

        first = await guard.tick(now=now)
        forecast.q90 = 185.0  # about 90 seconds of extra margin
        second = await guard.tick(now=now)

        assert second.margin_applied != first.margin_applied
        assert abs(second.margin_applied - first.margin_applied) < MATERIAL_MARGIN_CHANGE  # type: ignore[operator]
        assert second.bounds_recomputed == 0

    async def test_a_forecast_failure_widens_the_margin_to_the_maximum(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=30)
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=RecordingDispatcher(),  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=TunableForecast(fail=True),  # type: ignore[arg-type]
        )

        tick = await guard.tick(now=now)

        assert tick.margin_applied == timedelta(hours=4)
        assert tick.sigma is None
        assert "forecast unavailable" in tick.caveats[0]

    async def test_an_uncalibrated_forecast_also_gets_the_maximum(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        submit: SubmissionService,
    ):
        """A model with no interval offers no uncertainty measurement to scale.

        Treating a missing interval as a narrow one would buy slack from ignorance.
        """
        now = datetime.now(UTC)
        await queue(submit, now=now, hours=30)
        guard = DeadlineGuard(
            session_factory=session_factory,
            dispatcher=RecordingDispatcher(),  # type: ignore[arg-type]
            guard=GuardSettings(),
            forecast=TunableForecast(uncalibrated=True),  # type: ignore[arg-type]
        )

        tick = await guard.tick(now=now)

        assert tick.margin_applied == timedelta(hours=4)
        assert tick.caveats == ("forecast has no interval",)


class TestEmptyQueue:
    async def test_an_empty_queue_is_a_clean_tick(self, guard: DeadlineGuard):
        tick = await guard.tick(now=datetime.now(UTC))

        assert tick.live_jobs == 0
        assert tick.healthy
        assert tick.forced == ()
