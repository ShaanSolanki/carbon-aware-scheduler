"""Execution supervision (T3.7, ARCHITECTURE §5 and §9).

Drives `DISPATCHED -> RUNNING -> COMPLETED / FAILED` from what the executor reports, and
records the **measured** start and end times against the job.

Separate from `executor.py` because the two have different jobs: a dispatcher knows how to
start processes and nothing about the database, and a supervisor knows the state machine
and nothing about subprocesses. Keeping the seam intact is what lets Phase 4 swap in a
Kubernetes dispatcher without touching any of this.

**Measured times, not planned ones.** `completed_at - dispatched_at` is what the emissions
integral runs over (ARCHITECTURE §8), so a figure taken from the slot a job was *assigned*
would be a claim about the schedule rather than about the grid. When they differ — and
they will, because dispatch has latency and jobs overrun estimates — the measurement wins.

It polls rather than waits. A supervisor blocked on one job cannot notice any other
finishing, and the guard is meanwhile making dispatch decisions that assume capacity is
being released.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core import events
from cas.core.db import session_scope
from cas.core.events import EventPublisher, NullPublisher
from cas.core.logging import get_logger
from cas.core.metrics import DISPATCH_FAILURES
from cas.core.states import JobState, is_allowed
from cas.core.tables import JobEventRow, JobRow
from cas.core.timeutil import ensure_utc, utcnow
from cas.schedule.dispatch import Dispatcher, ExecutionState, ExecutionStatus

log = get_logger(__name__)

#: How often to ask the executor for progress. Short enough that a completed job releases
#: its capacity promptly, long enough not to hammer a Kubernetes API server.
POLL_INTERVAL_S = 5.0


@dataclass(frozen=True)
class SupervisionPass:
    """What one poll cycle observed."""

    tracked: int = 0
    started: tuple[UUID, ...] = ()
    completed: tuple[UUID, ...] = ()
    failed: tuple[UUID, ...] = ()
    lost: tuple[UUID, ...] = ()


class ExecutionSupervisor:
    """Polls dispatched work and moves each job to its terminal state."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        dispatcher: Dispatcher,
        poll_interval_s: float = POLL_INTERVAL_S,
        events: EventPublisher | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._dispatcher = dispatcher
        self._poll_interval_s = poll_interval_s
        #: Defaults to a no-op, so nothing here requires an event bus to work.
        self._events = events or NullPublisher()
        #: `job_id -> executor handle`, for work this process dispatched.
        self._handles: dict[UUID, str] = {}

    def track(self, job_id: UUID, handle: str) -> None:
        """Start following a job the guard or the loop just dispatched."""
        self._handles[job_id] = handle

    async def run_forever(self) -> None:
        while True:
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("supervisor.poll_failed", error=str(exc))
            await asyncio.sleep(self._poll_interval_s)

    async def poll_once(self, *, now: datetime | None = None) -> SupervisionPass:
        """One cycle over every tracked handle."""
        moment = ensure_utc(now, name="now") if now is not None else utcnow()
        if not self._handles:
            return SupervisionPass()

        started: list[UUID] = []
        completed: list[UUID] = []
        failed: list[UUID] = []
        lost: list[UUID] = []
        tracked = len(self._handles)

        async with session_scope(self._session_factory) as session:
            rows = await self._load(session, list(self._handles))
            for job_id, handle in list(self._handles.items()):
                row = rows.get(job_id)
                if row is None:
                    # The job vanished from the database. Stop tracking rather than
                    # polling forever for something nothing can be recorded against.
                    log.warning("supervisor.job_missing", job_id=str(job_id))
                    self._handles.pop(job_id, None)
                    continue

                status = await self._dispatcher.poll(handle)
                outcome = self._apply(session, row, status, at=moment)
                if outcome is JobState.RUNNING:
                    started.append(job_id)
                elif outcome in {JobState.COMPLETED, JobState.FAILED}:
                    (completed if outcome is JobState.COMPLETED else failed).append(job_id)
                    self._handles.pop(job_id, None)
                    # Hand the handle back only once the terminal state is in the session.
                    # Releasing earlier would free the executor's record of a job whose
                    # outcome had not yet been written anywhere.
                    await self._dispatcher.release(handle)
                elif status.state is ExecutionState.UNKNOWN:
                    lost.append(job_id)

        # Announced only after the session has committed. Publishing inside the block would
        # tell the dashboard a job had completed before the row saying so was durable, and
        # a rollback would leave the two permanently disagreeing.
        for job_id, state in (
            [(j, JobState.RUNNING) for j in started]
            + [(j, JobState.COMPLETED) for j in completed]
            + [(j, JobState.FAILED) for j in failed]
        ):
            await self._events.publish(events.job_state(job_id=str(job_id), state=state.value))

        return SupervisionPass(
            tracked=tracked,
            started=tuple(started),
            completed=tuple(completed),
            failed=tuple(failed),
            lost=tuple(lost),
        )

    async def _load(self, session: AsyncSession, job_ids: list[UUID]) -> dict[UUID, JobRow]:
        result = await session.execute(select(JobRow).where(JobRow.id.in_(job_ids)))
        return {row.id: row for row in result.scalars().all()}

    def _apply(
        self, session: AsyncSession, row: JobRow, status: ExecutionStatus, *, at: datetime
    ) -> JobState | None:
        """Move `row` to whatever the executor's answer implies. Returns the new state."""
        if status.state is ExecutionState.UNKNOWN:
            # The executor has no record of it. Not marked FAILED: a job it never heard of
            # and a job it ran and lost are different problems, and guessing would put a
            # fabricated outcome into the audit trail.
            log.error(
                "supervisor.handle_unknown",
                job_id=str(row.id),
                state=row.state.value,
                note="executor does not recognise the handle; left in place for review",
            )
            DISPATCH_FAILURES.inc()
            return None

        if status.state is ExecutionState.RUNNING and row.state is JobState.DISPATCHED:
            return self._transition(session, row, JobState.RUNNING, status, at=at)

        if status.state is ExecutionState.SUCCEEDED:
            # Straight from DISPATCHED is legal in practice — a job shorter than the poll
            # interval is never observed running — but the state machine has no such edge,
            # so it goes through RUNNING to keep the audit trail well-formed (D-011).
            if row.state is JobState.DISPATCHED:
                self._transition(session, row, JobState.RUNNING, status, at=at)
            return self._transition(session, row, JobState.COMPLETED, status, at=at)

        if status.state is ExecutionState.FAILED:
            return self._transition(session, row, JobState.FAILED, status, at=at)

        return None

    def _transition(
        self,
        session: AsyncSession,
        row: JobRow,
        new_state: JobState,
        status: ExecutionStatus,
        *,
        at: datetime,
    ) -> JobState | None:
        if not is_allowed(row.state, new_state):
            log.error(
                "supervisor.illegal_transition",
                job_id=str(row.id),
                from_state=row.state.value,
                to_state=new_state.value,
            )
            return None

        session.add(
            JobEventRow(
                job_id=row.id,
                ts=at,
                event=new_state.value,
                from_state=row.state,
                to_state=new_state,
                detail={
                    "source": "executor",
                    "exit_code": status.exit_code,
                    "error": status.error,
                    # The measured interval. This is what the emissions integral runs
                    # over, so it is recorded here rather than recomputed later from a
                    # plan that may not describe what happened.
                    "started_at": (
                        None if status.started_at is None else status.started_at.isoformat()
                    ),
                    "finished_at": (
                        None if status.finished_at is None else status.finished_at.isoformat()
                    ),
                    "runtime_s": _runtime_s(status),
                },
            )
        )
        row.state = new_state
        if new_state is JobState.RUNNING and status.started_at is not None:
            row.dispatched_at = row.dispatched_at or status.started_at
        if new_state in {JobState.COMPLETED, JobState.FAILED}:
            row.completed_at = status.finished_at or at

        log.info(
            "supervisor.transition",
            job_id=str(row.id),
            to_state=new_state.value,
            runtime_s=_runtime_s(status),
            exit_code=status.exit_code,
        )
        return new_state


def _runtime_s(status: ExecutionStatus) -> float | None:
    if status.started_at is None or status.finished_at is None:
        return None
    return (status.finished_at - status.started_at).total_seconds()
