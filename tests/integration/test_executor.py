"""Local executor and supervision (T3.7).

The DoD is two scenarios: a job dispatches, runs, is measured and reaches COMPLETED; and a
failing dispatch retries and is categorised correctly. Both are here, against real
subprocesses and a real database.

Real subprocesses on purpose. The measured start and end times feed the emissions
integral, so they have to come from something that genuinely occupied wall-clock time — a
coroutine awaiting `asyncio.sleep` would produce timings that are correct only because the
test asked for them.
"""

import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.tables import JobEventRow, JobRow
from cas.schedule.dispatch import DispatchRequest, ExecutionState
from cas.schedule.executor import LocalDispatcher
from cas.schedule.submission import SubmissionService
from cas.schedule.supervisor import ExecutionSupervisor

pytestmark = pytest.mark.integration

REF = "TEST-EXEC"


def quick(_: DispatchRequest) -> Sequence[str]:
    """A workload that exits 0 almost immediately."""
    return (sys.executable, "-c", "pass")


def failing(_: DispatchRequest) -> Sequence[str]:
    """A workload that exits non-zero — the job ran and went wrong."""
    return (sys.executable, "-c", "raise SystemExit(3)")


def missing_binary(_: DispatchRequest) -> Sequence[str]:
    """A command that cannot start at all — the job never ran."""
    return ("cas-no-such-binary-exists", "--nope")


@pytest.fixture
async def submit(session_factory: async_sessionmaker[AsyncSession]) -> SubmissionService:
    return SubmissionService(
        session_factory=session_factory,
        scheduler=SchedulerSettings(),
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    yield
    async with session_factory() as db, db.begin():
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


async def dispatched_job(
    submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
):
    """A job already in DISPATCHED, which is where the supervisor picks it up."""
    now = datetime.now(UTC)
    result = await submit.submit(
        JobSpec(
            deadline=now + timedelta(hours=10),
            duration_est_s=1,
            resources=ResourceEstimate(cpu_cores=1, mem_gb=1),
            external_ref=REF,
        ),
        now=now,
    )
    async with session_factory() as db, db.begin():
        row = await db.get(JobRow, result.job_id)
        assert row is not None
        row.state = JobState.DISPATCHED
    return result.job_id


def request_for(job_id) -> DispatchRequest:
    return DispatchRequest(job_id=job_id, cpu_cores=1, mem_gb=1, duration_est_s=1)


async def events(session_factory: async_sessionmaker[AsyncSession], job_id):
    async with session_factory() as db:
        result = await db.execute(
            select(JobEventRow).where(JobEventRow.job_id == job_id).order_by(JobEventRow.id)
        )
        return list(result.scalars().all())


class TestTheHappyPath:
    async def test_a_job_dispatches_runs_is_measured_and_completes(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The DoD, end to end against a real process."""
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=quick)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)

        result = await dispatcher.dispatch(request_for(job_id))
        assert result.accepted
        assert result.handle is not None
        supervisor.track(job_id, result.handle)

        status = await dispatcher.wait(result.handle, timeout_s=30)
        assert status.state is ExecutionState.SUCCEEDED
        assert status.exit_code == 0

        outcome = await supervisor.poll_once()

        assert outcome.completed == (job_id,)
        async with session_factory() as db:
            row = await db.get(JobRow, job_id)
        assert row is not None
        assert row.state is JobState.COMPLETED
        assert row.completed_at is not None

    async def test_the_recorded_runtime_is_measured_not_estimated(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """`duration_est_s` is 1 second; the process exits in milliseconds.

        The audit row must carry what actually happened. The emissions integral runs over
        this interval, so an estimated figure would make the reported saving a claim about
        the schedule rather than about the grid (ARCHITECTURE §8).
        """
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=quick)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)

        result = await dispatcher.dispatch(request_for(job_id))
        assert result.handle is not None
        supervisor.track(job_id, result.handle)
        await dispatcher.wait(result.handle, timeout_s=30)
        await supervisor.poll_once()

        trail = await events(session_factory, job_id)
        completed = next(e for e in trail if e.event == "COMPLETED")
        runtime = completed.detail["runtime_s"]
        assert runtime is not None
        assert runtime < 1.0  # measured, not the 1s estimate
        assert completed.detail["started_at"] is not None
        assert completed.detail["finished_at"] is not None

    async def test_the_trail_passes_through_running(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A job shorter than the poll interval is never *observed* running.

        The state machine still has no DISPATCHED -> COMPLETED edge, so the supervisor
        writes both transitions rather than inventing one. An audit trail containing an
        impossible transition would discredit the whole trail (D-011).
        """
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=quick)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)

        result = await dispatcher.dispatch(request_for(job_id))
        assert result.handle is not None
        supervisor.track(job_id, result.handle)
        await dispatcher.wait(result.handle, timeout_s=30)
        await supervisor.poll_once()

        trail = [e.event for e in await events(session_factory, job_id)]
        assert trail[-2:] == ["RUNNING", "COMPLETED"]

    async def test_a_completed_job_stops_being_tracked(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        # Otherwise a long-lived scheduler accumulates every job it has ever run.
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=quick)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)
        result = await dispatcher.dispatch(request_for(job_id))
        assert result.handle is not None
        supervisor.track(job_id, result.handle)
        await dispatcher.wait(result.handle, timeout_s=30)

        await supervisor.poll_once()
        second = await supervisor.poll_once()

        assert second.tracked == 0


class TestFailures:
    async def test_a_job_that_exits_non_zero_reaches_failed(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The job ran and went wrong — distinct from never starting."""
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=failing)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)

        result = await dispatcher.dispatch(request_for(job_id))
        assert result.accepted  # it started; it failed later
        assert result.handle is not None
        supervisor.track(job_id, result.handle)
        await dispatcher.wait(result.handle, timeout_s=30)

        outcome = await supervisor.poll_once()

        assert outcome.failed == (job_id,)
        async with session_factory() as db:
            row = await db.get(JobRow, job_id)
        assert row is not None
        assert row.state is JobState.FAILED

    async def test_a_dispatch_that_cannot_start_retries_then_reports(self):
        """The DoD's second scenario.

        Every attempt fails, and the dispatcher returns a refusal rather than raising —
        the guard has other jobs to release in the same tick, and an exception here would
        abandon them, turning one executor problem into a queue-wide one.
        """
        dispatcher = LocalDispatcher(command_for=missing_binary, backoff_s=(0.01, 0.01))

        result = await dispatcher.dispatch(request_for(uuid4()))

        assert not result.accepted
        assert result.handle is None
        assert result.reason is not None

    async def test_a_refusal_is_categorised_as_a_dispatch_failure(self):
        """**Not** a deadline violation, and the two are never merged.

        A scheduler that released every job on time into an executor refusing all of them
        would score a perfect deadline record while running nothing at all
        (RESULTS-CONTRACT §5).
        """
        before = (
            REGISTRY.get_sample_value("cas_dispatch_attempts_total", {"outcome": "failed"}) or 0.0
        )
        dispatcher = LocalDispatcher(command_for=missing_binary, backoff_s=(0.01,))

        await dispatcher.dispatch(request_for(uuid4()))

        after = REGISTRY.get_sample_value("cas_dispatch_attempts_total", {"outcome": "failed"})
        assert after is not None
        assert after - before == 2  # the initial attempt plus one backoff

    async def test_an_unknown_handle_is_not_guessed_at(
        self, submit: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A job the executor never heard of is left alone, not marked FAILED.

        "Ran and lost" and "never received" are different problems, and guessing would put
        a fabricated outcome into the audit trail.
        """
        job_id = await dispatched_job(submit, session_factory)
        dispatcher = LocalDispatcher(command_for=quick)
        supervisor = ExecutionSupervisor(session_factory=session_factory, dispatcher=dispatcher)
        supervisor.track(job_id, "local:doesnotexist")

        outcome = await supervisor.poll_once()

        assert outcome.lost == (job_id,)
        async with session_factory() as db:
            row = await db.get(JobRow, job_id)
        assert row is not None
        assert row.state is JobState.DISPATCHED


class TestForcedIsNarrationOnly:
    async def test_a_forced_request_takes_the_identical_path(self):
        """`DispatchRequest.forced` exists so `kubectl describe` can explain an early run.

        **It must never change what a dispatcher does.** One able to queue, throttle or
        order on this flag could deprioritise exactly the release that must never be
        deprioritised (ARCHITECTURE §7). Asserted here rather than left to good intentions,
        and the Kubernetes dispatcher has the matching test.
        """
        dispatcher = LocalDispatcher(command_for=quick)
        planned = request_for(uuid4())
        forced = DispatchRequest(
            job_id=uuid4(), cpu_cores=1, mem_gb=1, duration_est_s=1, forced=True
        )

        planned_result = await dispatcher.dispatch(planned)
        forced_result = await dispatcher.dispatch(forced)

        assert planned_result.accepted == forced_result.accepted is True
        assert planned_result.handle is not None
        assert forced_result.handle is not None
        for handle in (planned_result.handle, forced_result.handle):
            status = await dispatcher.wait(handle, timeout_s=30)
            assert status.state is ExecutionState.SUCCEEDED
            await dispatcher.release(handle)


class TestIdempotence:
    async def test_dispatching_the_same_job_twice_starts_one_process(self):
        """A retried dispatch after an ambiguous failure must not start the work twice.

        A second copy would consume capacity nothing knows about and produce emissions
        nothing attributes to any job.
        """
        dispatcher = LocalDispatcher(command_for=quick)
        request = request_for(uuid4())

        first = await dispatcher.dispatch(request)
        second = await dispatcher.dispatch(request)

        assert first.handle == second.handle
        assert second.accepted
        assert first.handle is not None
        await dispatcher.wait(first.handle, timeout_s=30)
        await dispatcher.release(first.handle)

    async def test_forgetting_a_handle_allows_a_fresh_dispatch(self):
        dispatcher = LocalDispatcher(command_for=quick)
        request = request_for(uuid4())
        first = await dispatcher.dispatch(request)
        assert first.handle is not None
        await dispatcher.wait(first.handle, timeout_s=30)

        await dispatcher.release(first.handle)
        second = await dispatcher.dispatch(request)

        assert second.handle != first.handle
        await dispatcher.release(second.handle)


class TestPolling:
    async def test_a_running_process_reports_running(self):
        dispatcher = LocalDispatcher(
            command_for=lambda _: (sys.executable, "-c", "import time; time.sleep(1)")
        )
        result = await dispatcher.dispatch(request_for(uuid4()))
        assert result.handle is not None

        status = await dispatcher.poll(result.handle)

        assert status.state is ExecutionState.RUNNING
        assert status.started_at is not None
        assert status.finished_at is None

        await dispatcher.wait(result.handle, timeout_s=30)
        await dispatcher.release(result.handle)

    async def test_finished_at_is_stamped_once(self):
        """Re-deriving it per poll would make a job's recorded runtime depend on how often
        anyone happened to look — and that runtime is an input to the emissions figure."""
        dispatcher = LocalDispatcher(command_for=quick)
        result = await dispatcher.dispatch(request_for(uuid4()))
        assert result.handle is not None
        await dispatcher.wait(result.handle, timeout_s=30)

        first = await dispatcher.poll(result.handle)
        second = await dispatcher.poll(result.handle)

        assert first.finished_at == second.finished_at
        await dispatcher.release(result.handle)

    async def test_an_empty_command_is_refused(self):
        dispatcher = LocalDispatcher(command_for=lambda _: (), backoff_s=(0.01,))

        result = await dispatcher.dispatch(request_for(uuid4()))

        assert not result.accepted
        assert "empty command" in str(result.reason)
