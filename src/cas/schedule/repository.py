"""Persistence for jobs and their audit trail (T3.2, ARCHITECTURE §5).

Separate from `cas.data.repository`, which owns the observation tables. The two have
opposite shapes and merging them would blur the distinction: observations are upserted
idempotently because the collector re-polls on purpose, while a job is inserted exactly
once and thereafter only transitions.

**A job and its events are written in one transaction, always.** `job_events` is the
audit trail behind the zero-violation claim (D-011), and a state change that landed
without its event — or an event without its state change — is a hole in the evidence.
The session is supplied by the caller precisely so that the caller controls the
transaction boundary and cannot accidentally commit half of a decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.models import Job, JobEvent
from cas.core.states import LIVE_STATES
from cas.core.tables import JobEventRow, JobRow

log = get_logger(__name__)


class JobRepository:
    """Reads and writes `jobs` and `job_events`. One instance per session."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def insert(self, job: Job) -> UUID:
        """Persist a new job together with every event it has accumulated.

        Returns the job id. The caller's `Job.events` list is left alone — draining it
        here would make the operation non-idempotent in a way that only shows up on a
        transaction retry.
        """
        self._session.add(_to_row(job))
        # Flushed before the events are added, not merely before the commit. There is no
        # ORM relationship between the two tables — `job_events` is append-only and
        # deliberately not navigable from `jobs` (D-011) — so SQLAlchemy's unit of work
        # has no dependency to sort on and will happily emit the event INSERTs first,
        # which the foreign key then rejects. The ordering is explicit here because
        # nothing in the mapping expresses it.
        await self._session.flush()

        for event in job.events:
            self._session.add(_event_row(event))
        # Flush rather than commit: the caller owns the transaction, but the insert has
        # to hit the database now so a constraint violation surfaces as an error from
        # *this* call rather than from an unrelated commit later.
        await self._session.flush()

        log.info(
            "jobs.inserted",
            job_id=str(job.id),
            state=job.state.value,
            deadline=job.deadline.isoformat(),
            latest_safe_start=(
                None if job.latest_safe_start is None else job.latest_safe_start.isoformat()
            ),
            events=len(job.events),
        )
        return job.id

    async def get(self, job_id: UUID) -> JobRow | None:
        result = await self._session.execute(select(JobRow).where(JobRow.id == job_id))
        return result.scalar_one_or_none()

    async def events_for(self, job_id: UUID) -> Sequence[JobEventRow]:
        """The full audit trail for one job, oldest first."""
        result = await self._session.execute(
            select(JobEventRow).where(JobEventRow.job_id == job_id).order_by(JobEventRow.id)
        )
        return result.scalars().all()

    async def live_jobs(self) -> Sequence[JobRow]:
        """Every job still the scheduler's responsibility, soonest bound first.

        Ordered by `latest_safe_start` because that is the order the Safety Guard acts
        in, and because the index backing this query is on `(state, latest_safe_start)`
        (ARCHITECTURE §7). NULLs sort last: a live job with no bound is an anomaly the
        guard reports rather than one it should process first.
        """
        result = await self._session.execute(
            select(JobRow)
            .where(JobRow.state.in_(sorted(LIVE_STATES)))
            .order_by(JobRow.latest_safe_start.asc().nullslast())
        )
        return result.scalars().all()

    async def overdue_live_jobs(self, now: datetime) -> Sequence[JobRow]:
        """Live jobs whose `latest_safe_start` has already passed.

        **A non-empty result is a P0 bug, not a work queue** (ARCHITECTURE §7): the
        guard should have dispatched every one of these before the clock reached them.
        It exists so that T3.6's invariant check and T3.9's property test can assert on
        emptiness rather than on the guard's own bookkeeping.
        """
        result = await self._session.execute(
            select(JobRow)
            .where(JobRow.state.in_(sorted(LIVE_STATES)))
            .where(JobRow.latest_safe_start.is_not(None))
            .where(JobRow.latest_safe_start < now)
            .order_by(JobRow.latest_safe_start.asc())
        )
        return result.scalars().all()


def _to_row(job: Job) -> JobRow:
    return JobRow(
        id=job.id,
        submitted_at=job.submitted_at,
        deadline=job.spec.deadline,
        duration_est_s=job.spec.duration_est_s,
        cpu_cores=job.spec.resources.cpu_cores,
        mem_gb=job.spec.resources.mem_gb,
        region_pref=job.spec.region_pref,
        region_flexible=job.spec.region_flexible,
        state=job.state,
        latest_safe_start=job.latest_safe_start,
        assigned_slot=job.assigned_slot,
        assigned_region=job.assigned_region,
        dispatched_at=job.dispatched_at,
        completed_at=job.completed_at,
        energy_estimate_kwh=job.spec.energy_estimate_kwh,
        external_ref=job.spec.external_ref,
        rejection_reason=job.rejection_reason,
    )


def _event_row(event: JobEvent) -> JobEventRow:
    return JobEventRow(
        job_id=event.job_id,
        ts=event.ts,
        event=event.event,
        from_state=event.from_state,
        to_state=event.to_state,
        detail=event.detail,
    )
