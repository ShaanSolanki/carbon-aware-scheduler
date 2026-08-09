"""Slot release, and the livelock it was written to end (`cas.schedule.release`).

Two things are under test here, and the second is the important one.

1. The releaser dispatches a job when its chosen slot opens, and leaves everything else
   alone. Ordinary component behaviour.
2. **The loop does not re-plan a job whose slot has already arrived.** Without that, the
   loop and the releaser livelock: the job is perpetually re-scheduled to a slot it is
   never allowed to reach, walking later on every tick until the guard force-dispatches it
   at its deadline bound. Every deadline is still met and every individual solver decision
   is optimal for the slots it can still see, so nothing looks wrong — the emissions just
   quietly go up. `test_a_job_is_not_replanned_out_of_its_own_slot` is the regression.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.tables import JobEventRow, JobRow
from cas.schedule.dispatch import DispatchRequest, DispatchResult
from cas.schedule.release import SlotReleaser
from cas.schedule.submission import SubmissionService

pytestmark = pytest.mark.integration

REF = "TEST-RELEASE"


class RecordingDispatcher:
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
            handle=f"h-{request.job_id}" if self.accept else None,
            dispatched_at=datetime.now(UTC) if self.accept else None,
        )


@pytest.fixture
def dispatcher() -> RecordingDispatcher:
    return RecordingDispatcher()


@pytest.fixture
async def submit(session_factory: async_sessionmaker[AsyncSession]) -> SubmissionService:
    return SubmissionService(
        session_factory=session_factory,
        scheduler=SchedulerSettings(),
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture
def releaser(
    session_factory: async_sessionmaker[AsyncSession], dispatcher: RecordingDispatcher
) -> SlotReleaser:
    return SlotReleaser(session_factory=session_factory, dispatcher=dispatcher)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    yield
    async with session_factory() as db, db.begin():
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


async def scheduled_job(
    submit: SubmissionService,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    now: datetime,
    slot: datetime,
    ref: str = REF,
):
    """A job placed at `slot`, put there directly rather than by running the solver."""
    result = await submit.submit(
        JobSpec(
            deadline=now + timedelta(hours=12),
            duration_est_s=3600,
            resources=ResourceEstimate(cpu_cores=2, mem_gb=8),
            external_ref=ref,
        ),
        now=now,
    )
    async with session_factory() as db, db.begin():
        await db.execute(
            update(JobRow)
            .where(JobRow.id == result.job_id)
            .values(state=JobState.SCHEDULED, assigned_slot=slot)
        )
    return result.job_id


async def load(session_factory: async_sessionmaker[AsyncSession], job_id) -> JobRow:
    async with session_factory() as db:
        return (await db.execute(select(JobRow).where(JobRow.id == job_id))).scalar_one()


class TestReleasingAtTheSlot:
    async def test_a_job_whose_slot_has_opened_is_dispatched(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
        releaser: SlotReleaser,
        dispatcher: RecordingDispatcher,
    ):
        now = datetime.now(UTC)
        job_id = await scheduled_job(
            submit, session_factory, now=now, slot=now - timedelta(minutes=5)
        )

        tick = await releaser.tick(now=now)

        assert tick.due == 1
        assert len(tick.accepted) == 1
        assert [r.job_id for r in dispatcher.requests] == [job_id]
        assert (await load(session_factory, job_id)).state is JobState.DISPATCHED

    async def test_it_is_not_a_forced_dispatch(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
        releaser: SlotReleaser,
        dispatcher: RecordingDispatcher,
    ):
        """`forced` separates a carbon decision from a deadline rescue.

        The dispatch timeline and the results chapter both split on this flag, so a
        releaser that set it would make every job look like a guard rescue.
        """
        now = datetime.now(UTC)
        await scheduled_job(submit, session_factory, now=now, slot=now - timedelta(minutes=5))

        await releaser.tick(now=now)

        assert dispatcher.requests[0].forced is False

    async def test_a_future_slot_is_left_alone(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
        releaser: SlotReleaser,
        dispatcher: RecordingDispatcher,
    ):
        now = datetime.now(UTC)
        job_id = await scheduled_job(
            submit, session_factory, now=now, slot=now + timedelta(hours=3)
        )

        tick = await releaser.tick(now=now)

        assert tick.due == 0
        assert dispatcher.requests == []
        assert (await load(session_factory, job_id)).state is JobState.SCHEDULED

    async def test_a_queued_job_with_no_slot_is_left_to_the_guard(
        self, submit: SubmissionService, releaser: SlotReleaser, dispatcher: RecordingDispatcher
    ):
        """An unplaceable job has no slot to release it into. That is the guard's problem."""
        now = datetime.now(UTC)
        await submit.submit(
            JobSpec(
                deadline=now + timedelta(hours=6),
                duration_est_s=3600,
                resources=ResourceEstimate(cpu_cores=2, mem_gb=8),
                external_ref=f"{REF}-noslot",
            ),
            now=now,
        )

        tick = await releaser.tick(now=now)

        assert tick.due == 0
        assert dispatcher.requests == []

    async def test_a_refused_dispatch_leaves_the_job_scheduled(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """Refusal is not a deadline violation, and not the releaser's to escalate.

        The job keeps its bound, so the guard still force-dispatches it if it comes to
        that — the safety property does not depend on the executor being available.
        """
        refusing = RecordingDispatcher(accept=False, reason="executor at capacity")
        releaser = SlotReleaser(session_factory=session_factory, dispatcher=refusing)  # type: ignore[arg-type]
        now = datetime.now(UTC)
        job_id = await scheduled_job(
            submit, session_factory, now=now, slot=now - timedelta(minutes=5)
        )

        tick = await releaser.tick(now=now)

        assert len(tick.refused) == 1
        row = await load(session_factory, job_id)
        assert row.state is JobState.SCHEDULED
        assert row.dispatched_at is None
        assert row.latest_safe_start is not None

    async def test_it_writes_an_audit_event_naming_the_slot(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
        releaser: SlotReleaser,
    ):
        """The counterpart to the guard's FORCED_DISPATCH.

        Together they are what lets anyone reading `job_events` separate jobs that ran on
        a carbon decision from jobs that ran because they were out of time.
        """
        now = datetime.now(UTC)
        slot = now - timedelta(minutes=5)
        job_id = await scheduled_job(submit, session_factory, now=now, slot=slot)

        await releaser.tick(now=now)

        async with session_factory() as db:
            events = (
                (
                    await db.execute(
                        select(JobEventRow)
                        .where(JobEventRow.job_id == job_id)
                        .where(JobEventRow.event == "SLOT_DISPATCH")
                    )
                )
                .scalars()
                .all()
            )

        assert len(events) == 1
        detail = events[0].detail or {}
        assert detail["assigned_slot"] == slot.isoformat()
        assert detail["accepted"] is True
        # Non-zero lateness is normal — the tick is periodic — but it has to be visible,
        # because carbon lost to scheduling latency looks exactly like a worse forecast.
        assert detail["lateness_s"] == pytest.approx(300, abs=2)


class TestTheLoopLeavesDueJobsAlone:
    """The livelock regression. See this module's docstring."""

    async def test_a_job_is_not_replanned_out_of_its_own_slot(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """A job whose slot has opened is invisible to the optimiser.

        Asserted against `_due` directly rather than by running a tick, because a tick
        needs Redis, a forecast and a solver, and this is a statement about one predicate.
        The behavioural consequence is covered by the demo replay, where fixing it moved a
        36-hour scenario from -11.9% to +10.0%.
        """
        from cas.schedule.loop import _due

        now = datetime.now(UTC)
        job_id = await scheduled_job(
            submit, session_factory, now=now, slot=now - timedelta(minutes=1)
        )
        row = await load(session_factory, job_id)

        assert _due(row, now=now) is True

    async def test_a_job_whose_slot_is_still_ahead_stays_optimisable(
        self,
        submit: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
    ):
        """Re-optimisation is the whole point of the loop; only *due* jobs are exempt."""
        from cas.schedule.loop import _due

        now = datetime.now(UTC)
        job_id = await scheduled_job(
            submit, session_factory, now=now, slot=now + timedelta(hours=2)
        )
        row = await load(session_factory, job_id)

        assert _due(row, now=now) is False

    async def test_a_queued_job_is_always_optimisable(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A job with no placement yet must never be excluded, whatever the clock says."""
        from cas.schedule.loop import _due

        now = datetime.now(UTC)
        result = await submit.submit(
            JobSpec(
                deadline=now + timedelta(hours=6),
                duration_est_s=3600,
                resources=ResourceEstimate(cpu_cores=2, mem_gb=8),
                external_ref=f"{REF}-queued",
            ),
            now=now,
        )
        row = await load(session_factory, result.job_id)

        assert _due(row, now=now) is False
