"""Release jobs at the slot the solver chose for them (ARCHITECTURE §9).

**Without this, the optimiser has no effect on anything.**

The gap this closes was found by running the demo replay in T5.5 against the real
components: every one of twelve dispatches came back `forced=True`, released by the
Deadline Safety Guard at `latest_safe_start` with the log line "dispatched on the deadline
bound, ignoring carbon entirely". The CP-SAT solver was choosing slots, `SchedulerLoop`
was persisting them to `assigned_slot`, the API was serving them and the dashboard was
drawing them — and nothing in the running system ever read one back to actually start a
job. `assigned_slot` was advisory metadata. Every job ran as late as it safely could,
which is the carbon-blind fallback behaviour, not the contribution.

It is worth being precise about why the test suite did not catch it. Every component was
correct in isolation and had tests proving so: the solver picks good slots, the loop
persists them, the guard dispatches at the bound, `LocalDispatcher` runs work. The defect
was in the *wiring* — a component nobody had written, whose absence no unit test could
observe, because a missing collaborator has no test file. The lesson is the one T3.9
already applied to faults and this module now applies to composition: the only test that
catches a missing component is one that runs the whole system and checks an outcome.

**This releaser is not the guard and must never become it.** The guard is the safety
property (ARCHITECTURE §7); this is the optimisation. Two consequences:

- If this component dies, jobs still meet their deadlines — the guard releases them at
  their bound, exactly as it did before this module existed. Carbon suffers, deadlines do
  not. That is the correct failure direction.
- It dispatches with `forced=False`, which is narration only (see `DispatchRequest`), and
  it never touches `latest_safe_start`. Bounds belong to the guard alone.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.events import EventPublisher, NullPublisher
from cas.core.events import job_state as event_for
from cas.core.logging import get_logger
from cas.core.states import JobState, is_allowed
from cas.core.tables import JobEventRow, JobRow
from cas.core.timeutil import ensure_utc, utcnow
from cas.schedule.dispatch import Dispatcher, DispatchRequest, DispatchResult

log = get_logger(__name__)

#: Checked often, because the cost of being late here is carbon rather than a missed
#: deadline: a job released a minute after its slot opened has simply lost a minute of the
#: cleanest window. Matches the guard's cadence so the two components' timing is easy to
#: reason about together.
INTERVAL_S = 60.0


@dataclass(frozen=True)
class Released:
    job_id: UUID
    slot: datetime
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class ReleaseTick:
    """What one pass did. Returned so tests assert on outcomes, not on log output."""

    due: int = 0
    released: tuple[Released, ...] = field(default_factory=tuple)

    @property
    def accepted(self) -> tuple[Released, ...]:
        return tuple(r for r in self.released if r.accepted)

    @property
    def refused(self) -> tuple[Released, ...]:
        """Released but refused by the executor.

        **Not a deadline violation**, and not this component's problem to solve: the job
        stays SCHEDULED with its bound untouched, so the guard will force it later if it
        comes to that. Same separation of concerns the guard applies to its own dispatch
        failures.
        """
        return tuple(r for r in self.released if not r.accepted)


class SlotReleaser:
    """Dispatches SCHEDULED jobs whose chosen slot has arrived."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        dispatcher: Dispatcher,
        interval_s: float = INTERVAL_S,
        region: str = "UK",
        events: EventPublisher | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._dispatcher = dispatcher
        self._interval_s = interval_s
        self._region = region
        self._events = events or NullPublisher()

    async def run_forever(self) -> None:
        """Tick until cancelled.

        Failures are swallowed per tick, like the guard's and the loop's. A releaser that
        stopped on one bad tick would silently degrade the whole system to carbon-blind
        operation while every deadline kept being met — the most easily missed failure
        mode this system has, since nothing would look broken.
        """
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("release.tick_failed", error=str(exc))
            await asyncio.sleep(self._interval_s)

    async def tick(self, *, now: datetime | None = None) -> ReleaseTick:
        """Release every job whose slot has opened."""
        moment = ensure_utc(now, name="now") if now is not None else utcnow()

        async with session_scope(self._session_factory) as session:
            rows = await self._due(session, now=moment)
            released: list[Released] = []

            for row in rows:
                slot = row.assigned_slot
                if slot is None:  # pragma: no cover - excluded by the query
                    continue
                if not is_allowed(row.state, JobState.DISPATCHED):
                    log.error(
                        "release.cannot_dispatch",
                        job_id=str(row.id),
                        state=row.state.value,
                        note="no legal edge to DISPATCHED",
                    )
                    continue

                result = await self._dispatch(row)
                released.append(
                    Released(
                        job_id=row.id,
                        slot=slot,
                        accepted=result.accepted,
                        reason=result.reason,
                    )
                )

                session.add(_release_event(row, now=moment, slot=slot, result=result))

                if result.accepted:
                    row.state = JobState.DISPATCHED
                    row.dispatched_at = result.dispatched_at or moment
                    log.info(
                        "release.dispatched",
                        job_id=str(row.id),
                        slot=slot.isoformat(),
                        # How late the release was against the plan. Non-zero is normal —
                        # the tick is every 60s — but a large value means carbon is being
                        # lost to scheduling latency and is worth seeing.
                        lateness_s=int((moment - slot).total_seconds()),
                    )
                else:
                    log.warning(
                        "release.refused",
                        job_id=str(row.id),
                        reason=result.reason,
                        note="left SCHEDULED; the guard will force it at its bound",
                    )

            tick = ReleaseTick(due=len(rows), released=tuple(released))

        # Outside the session, so the dashboard is never told about a dispatch that then
        # rolled back. `forced=False` is what lets a live viewer tell an optimiser release
        # from a guard rescue without refetching.
        for release in tick.accepted:
            await self._events.publish(
                event_for(job_id=str(release.job_id), state=JobState.DISPATCHED.value, forced=False)
            )

        return tick

    async def _due(self, session: AsyncSession, *, now: datetime) -> list[JobRow]:
        """SCHEDULED jobs whose slot has opened.

        Ordered by slot so that if capacity or the executor limits how many actually
        start, the ones that have been waiting longest go first.
        """
        result = await session.execute(
            select(JobRow)
            .where(JobRow.state == JobState.SCHEDULED)
            .where(JobRow.assigned_slot.is_not(None))
            .where(JobRow.assigned_slot <= now)
            .order_by(JobRow.assigned_slot.asc())
        )
        return list(result.scalars().all())

    async def _dispatch(self, row: JobRow) -> DispatchResult:
        request = DispatchRequest(
            job_id=row.id,
            cpu_cores=row.cpu_cores,
            mem_gb=row.mem_gb,
            duration_est_s=row.duration_est_s,
            external_ref=row.external_ref,
            region=row.assigned_region or self._region,
            # False: this is the optimiser's release, not the guard's. Narration only, and
            # every dispatcher has a test that it treats both values identically.
            forced=False,
        )
        return await self._dispatcher.dispatch(request)


def _release_event(
    row: JobRow, *, now: datetime, slot: datetime, result: DispatchResult
) -> JobEventRow:
    """The audit row showing a job ran where the optimiser put it.

    The counterpart to the guard's `FORCED_DISPATCH`. Together the two events let anyone
    reading `job_events` separate the jobs that ran on a carbon decision from the ones
    that ran because they were out of time — which is the distinction the whole results
    chapter turns on, and the one the dispatch timeline draws.
    """
    return JobEventRow(
        job_id=row.id,
        ts=now,
        event="SLOT_DISPATCH",
        from_state=row.state,
        to_state=JobState.DISPATCHED if result.accepted else row.state,
        detail={
            "reason": "assigned slot reached; released by the optimiser",
            "assigned_slot": slot.isoformat(),
            "now": now.isoformat(),
            "lateness_s": int((now - slot).total_seconds()),
            "deadline": row.deadline.isoformat(),
            "latest_safe_start": (
                None if row.latest_safe_start is None else row.latest_safe_start.isoformat()
            ),
            "accepted": result.accepted,
            "dispatch_reason": result.reason,
        },
    )
