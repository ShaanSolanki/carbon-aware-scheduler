"""Deadline Safety Guard (T3.6, ARCHITECTURE §7).

**This module converts the deadline guarantee from a claim about forecast accuracy into a
structural property of the system.** Everything else in Phase 3 makes jobs run at cleaner
times; this makes them run on time regardless of whether any of that worked.

The design rule is one sentence: *the guard must be able to do its job when every other
component has failed.* A crashed solver, a timed-out solve, a model that will not load, a
forecast full of nonsense — none of them may cause a missed deadline. Which is why:

* **It does not import the solver, the runner, or the scheduler loop.** Not "does not call
  them" — does not import them. An import is a dependency a future edit can quietly turn
  into a call, and there is a test that reads this module's imports and fails if any of
  those names appear. That test is not pedantry: it is the only mechanical check that the
  independence claimed in the thesis is real.
* **It does not need a plan to exist.** It reads `latest_safe_start`, which admission
  writes and which no solve can move (T3.5).
* **An unreachable forecast widens the margin to `MAX_MARGIN`.** Never narrows it. Not
  knowing how uncertain the grid is must cost a job slack, never buy it any.
* **Its tick is faster than the solver's** (60s against 300s), enforced at startup by
  `Settings._guard_ticks_faster_than_solver`. A guard that ran no more often than the
  solver could not act *between* solver ticks, and the guarantee would quietly depend on
  the solver being healthy.

The tick has four phases and the order matters:

1. Recompute bounds where forecast uncertainty has moved materially. A bound cached from
   a calm forecast is wrong once the grid becomes unpredictable.
2. Force-dispatch every job whose bound has arrived, ignoring carbon entirely.
3. Re-check the invariant: any job still live and past its bound is a **P0 bug**.
4. Report. The invariant count is a metric and a test assertion, never a log line alone.

Phase 3 runs *after* phase 2 on purpose. Checking before dispatching would report every
job the guard is about to handle as a violation; checking after means a non-zero count is
a real failure — something the guard tried and could not release.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.events import EventPublisher, NullPublisher
from cas.core.events import job_state as job_state_event
from cas.core.logging import get_logger
from cas.core.metrics import (
    GUARD_FORCED_DISPATCHES,
    GUARD_INVARIANT_VIOLATIONS,
    GUARD_TICKS,
)
from cas.core.settings import GuardSettings
from cas.core.states import JobState, is_allowed
from cas.core.tables import JobEventRow, JobRow
from cas.core.timeutil import ensure_utc, utcnow
from cas.forecast.service import ForecastService
from cas.schedule.dispatch import Dispatcher, DispatchRequest, DispatchResult
from cas.schedule.margin import forecast_sigma, max_margin, safety_margin
from cas.schedule.repository import JobRepository

log = get_logger(__name__)

#: A bound is rewritten only when the recomputed margin moves by more than this. Without a
#: threshold every tick would rewrite every bound by a few seconds, burying the changes
#: that matter in an audit trail of noise — and ARCHITECTURE §7 asks for recomputation on
#: *material* change, not on every observation.
MATERIAL_MARGIN_CHANGE = timedelta(minutes=5)

#: Horizon requested when sizing margins. Matches the model's range.
MARGIN_HORIZON_H = 48


@dataclass(frozen=True)
class ForcedDispatch:
    """One job the guard released because it ran out of slack."""

    job_id: UUID
    latest_safe_start: datetime
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class GuardTick:
    """What one tick did. Returned so tests assert on outcomes, not on log output."""

    live_jobs: int = 0
    bounds_recomputed: int = 0
    forced: tuple[ForcedDispatch, ...] = ()
    #: **Must be zero.** A non-zero value is a P0 bug (ARCHITECTURE §7).
    invariant_violations: tuple[UUID, ...] = ()
    margin_applied: timedelta | None = None
    sigma: float | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)

    @property
    def healthy(self) -> bool:
        return not self.invariant_violations

    @property
    def dispatch_failures(self) -> tuple[ForcedDispatch, ...]:
        """Released but refused by the executor.

        **Not deadline violations.** The guard's claim is that it released every job
        before its bound; whether the executor accepted is the executor's business, and
        counting an executor outage as a scheduling failure would make the zero-violation
        figure a statement about someone else's infrastructure.
        """
        return tuple(item for item in self.forced if not item.accepted)


class DeadlineGuard:
    """Releases jobs whose slack has run out, and asserts that none were missed."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        dispatcher: Dispatcher,
        guard: GuardSettings,
        forecast: ForecastService | None = None,
        region: str = "UK",
        events: EventPublisher | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._dispatcher = dispatcher
        self._guard = guard
        self._forecast = forecast
        self._region = region
        #: A no-op by default. The guard must work with nothing else in the system running,
        #: and that includes the event bus.
        self._events = events or NullPublisher()
        #: The margin used on the previous tick. None until the first one, which is why a
        #: fresh process refreshes every bound before it trusts any of them.
        self._last_margin: timedelta | None = None

    async def run_forever(self) -> None:
        """Tick until cancelled.

        Failures are swallowed per tick and the loop continues. A guard that stops on one
        bad tick stops protecting every deadline after it, and nothing else in the system
        would notice — the queue would keep draining and the jobs would keep missing.
        """
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                GUARD_TICKS.labels(outcome="error").inc()
                log.exception("guard.tick_failed", error=str(exc))
            await asyncio.sleep(self._guard.interval_s)

    async def tick(self, *, now: datetime | None = None) -> GuardTick:
        """One pass: recompute, dispatch, verify."""
        moment = ensure_utc(now, name="now") if now is not None else utcnow()
        margin, sigma, caveats = await self._current_margin(now=moment)

        async with session_scope(self._session_factory) as session:
            repo = JobRepository(session)
            rows = list(await repo.live_jobs())
            recomputed = self._recompute_bounds(rows, margin=margin, at=moment)
            forced = await self._force_due(session, rows, now=moment, margin=margin, sigma=sigma)

        # Re-read in a fresh transaction so the invariant is checked against what was
        # actually committed, not against the objects this tick just edited. An in-memory
        # check would pass on a write that never landed.
        async with session_scope(self._session_factory) as session:
            overdue = await JobRepository(session).overdue_live_jobs(moment)
            violations = tuple(row.id for row in overdue)

        # After the dispatches are committed, and after the invariant check — so nothing
        # here can delay or affect either. `forced=True` is what makes a guard rescue
        # visible as such on a live dashboard rather than looking like a normal release.
        # `publish` cannot raise (see `cas.core.events`); the guard must not be able to
        # fail because something is watching it.
        for dispatch in forced:
            if dispatch.accepted:
                await self._events.publish(
                    job_state_event(job_id=str(dispatch.job_id), state="DISPATCHED", forced=True)
                )

        result = GuardTick(
            live_jobs=len(rows),
            bounds_recomputed=recomputed,
            forced=tuple(forced),
            invariant_violations=violations,
            margin_applied=margin,
            sigma=sigma,
            caveats=caveats,
        )
        self._report(result)
        return result

    async def _current_margin(
        self, *, now: datetime
    ) -> tuple[timedelta, float | None, tuple[str, ...]]:
        """The margin every bound is sized from this tick.

        Every failure path returns `MAX_MARGIN` and says why. There is no path here that
        can produce a *narrow* margin from missing information — that asymmetry is the
        whole point, and it is why the exception handling is deliberately broad.
        """
        if self._forecast is None:
            return max_margin(self._guard), None, ("no forecast service configured",)

        try:
            response = await self._forecast.forecast(
                self._region, horizon_h=MARGIN_HORIZON_H, now=now
            )
        except Exception as exc:
            log.warning(
                "guard.forecast_unavailable",
                error=str(exc),
                action="applying MAX_MARGIN",
            )
            return max_margin(self._guard), None, (f"forecast unavailable: {exc}",)

        spreads: list[tuple[float, float, float]] = []
        for point in response.points:
            q10, q50, q90 = point.get("q10"), point.get("q50"), point.get("q90")
            if not (
                isinstance(q10, int | float)
                and isinstance(q50, int | float)
                and isinstance(q90, int | float)
            ):
                continue
            values = (float(q10), float(q50), float(q90))
            # Non-finite, negative or inverted values are a broken model, not a forecast.
            # Filtered here rather than allowed through to `forecast_sigma`, so one bad
            # point costs a point rather than the whole tick — a guard that raises stops
            # protecting every deadline after it (T3.9).
            if all(math.isfinite(v) and v >= 0 for v in values) and values[0] <= values[2]:
                spreads.append(values)
        if not spreads:
            # An uncalibrated model returns points with no interval. There is no
            # uncertainty measurement to scale, so the margin cannot be narrowed.
            log.warning("guard.forecast_uncalibrated", action="applying MAX_MARGIN")
            return max_margin(self._guard), None, ("forecast has no interval",)

        # The widest interval across the horizon, not the mean: the margin has to cover
        # the least predictable moment a job might be waiting through, and averaging would
        # let a calm morning pay for a volatile evening.
        widest_q10, widest_q50, widest_q90 = max(spreads, key=lambda point: point[2] - point[0])
        sigma = forecast_sigma(q10=widest_q10, q90=widest_q90)
        return safety_margin(sigma=sigma, level=widest_q50, guard=self._guard), sigma, ()

    def _recompute_bounds(self, rows: list[JobRow], *, margin: timedelta, at: datetime) -> int:
        """Rewrite every bound when the **margin** has moved materially, and only then.

        ARCHITECTURE §7 asks for recomputation when forecast uncertainty changes, not for
        re-deriving every bound on every tick. The distinction is not cosmetic:

        * Re-deriving unconditionally would make `latest_safe_start` a pure function of
          the current margin, which quietly *heals* a corrupted bound — and a guard that
          silently repairs its own state cannot detect that something corrupted it. The
          invariant check would then be checking arithmetic performed moments earlier
          rather than the health of the system.
        * It would also rewrite every row every tick as the margin drifted by seconds,
          burying the changes that matter in an audit trail of noise.

        So the trigger is a material move in the margin itself. On the first tick after a
        restart the previous margin is unknown and every bound is refreshed, which is
        correct: the process may have been down for hours.

        A bound may move later as well as earlier. The alternative is a ratchet that only
        ever tightens, and after one volatile hour it would hold every job at `MAX_MARGIN`
        for the rest of its life.
        """
        previous_margin = self._last_margin
        self._last_margin = margin
        if previous_margin is not None and abs(margin - previous_margin) <= MATERIAL_MARGIN_CHANGE:
            return 0

        changed = 0
        for row in rows:
            fresh = row.deadline - timedelta(seconds=row.duration_est_s) - margin
            previous = row.latest_safe_start
            if previous == fresh:
                continue
            row.latest_safe_start = fresh
            changed += 1
            log.info(
                "guard.bound_recomputed",
                job_id=str(row.id),
                previous=None if previous is None else previous.isoformat(),
                latest_safe_start=fresh.isoformat(),
                margin_s=int(margin.total_seconds()),
                previous_margin_s=(
                    None if previous_margin is None else int(previous_margin.total_seconds())
                ),
                at=at.isoformat(),
            )
        return changed

    async def _force_due(
        self,
        session: AsyncSession,
        rows: list[JobRow],
        *,
        now: datetime,
        margin: timedelta,
        sigma: float | None,
    ) -> list[ForcedDispatch]:
        """Release every job whose bound has arrived. Carbon is not consulted.

        Bounds are re-read from `rows` *after* recomputation, so a job whose margin just
        widened past `now` is dispatched in the same tick rather than waiting 60 seconds
        for the next one.
        """
        forced: list[ForcedDispatch] = []
        for row in rows:
            bound = row.latest_safe_start
            if bound is None or bound > now:
                continue
            if not is_allowed(row.state, JobState.DISPATCHED):
                log.error(
                    "guard.cannot_dispatch",
                    job_id=str(row.id),
                    state=row.state.value,
                    note="no legal edge to DISPATCHED; this job cannot be protected",
                )
                continue

            result = await self._dispatch(row)
            forced.append(
                ForcedDispatch(
                    job_id=row.id,
                    latest_safe_start=bound,
                    accepted=result.accepted,
                    reason=result.reason,
                )
            )
            GUARD_FORCED_DISPATCHES.labels(accepted="true" if result.accepted else "false").inc()

            session.add(
                _forced_dispatch_event(
                    row,
                    now=now,
                    margin=margin,
                    sigma=sigma,
                    accepted=result.accepted,
                    reason=result.reason,
                )
            )
            if result.accepted:
                # Only on acceptance. Marking a refused job DISPATCHED would hide it from
                # the guard's own query, so the next tick would stop protecting a job that
                # is not running.
                row.state = JobState.DISPATCHED
                row.dispatched_at = result.dispatched_at or now

            log.warning(
                "guard.forced_dispatch",
                job_id=str(row.id),
                latest_safe_start=bound.isoformat(),
                deadline=row.deadline.isoformat(),
                margin_s=int(margin.total_seconds()),
                sigma=sigma,
                accepted=result.accepted,
                reason=result.reason,
                note="dispatched on the deadline bound, ignoring carbon entirely",
            )
        return forced

    async def _dispatch(self, row: JobRow) -> DispatchResult:
        request = DispatchRequest(
            job_id=row.id,
            cpu_cores=row.cpu_cores,
            mem_gb=row.mem_gb,
            duration_est_s=row.duration_est_s,
            external_ref=row.external_ref,
            region=row.assigned_region or self._region,
            # Narration only — see `DispatchRequest`. A dispatcher that acted on this
            # could deprioritise the one release that must never be deprioritised, so
            # every implementation has a test that it does not.
            forced=True,
        )
        return await self._dispatcher.dispatch(request)

    def _report(self, result: GuardTick) -> None:
        if result.invariant_violations:
            GUARD_INVARIANT_VIOLATIONS.inc(len(result.invariant_violations))
            GUARD_TICKS.labels(outcome="violation").inc()
            log.error(
                "guard.invariant_violated",
                count=len(result.invariant_violations),
                job_ids=[str(job_id) for job_id in result.invariant_violations[:10]],
                severity="P0",
                note=(
                    "these jobs are QUEUED or SCHEDULED with latest_safe_start already "
                    "past, after the guard's own dispatch pass. The deadline guarantee "
                    "has been broken (ARCHITECTURE §7)."
                ),
            )
            return

        GUARD_TICKS.labels(outcome="forced" if result.forced else "clean").inc()
        log.info(
            "guard.tick",
            live_jobs=result.live_jobs,
            bounds_recomputed=result.bounds_recomputed,
            forced=len(result.forced),
            dispatch_failures=len(result.dispatch_failures),
            margin_s=(
                None
                if result.margin_applied is None
                else int(result.margin_applied.total_seconds())
            ),
            caveats=list(result.caveats),
        )


def _forced_dispatch_event(
    row: JobRow,
    *,
    now: datetime,
    margin: timedelta,
    sigma: float | None,
    accepted: bool,
    reason: str | None,
) -> JobEventRow:
    """The audit row behind the zero-violation claim.

    ARCHITECTURE §7 names the contents: the margin used, the forecast sigma, and the
    reason. Written whether or not the executor accepted, because "we released it and the
    executor refused" and "we never released it" are different failures and the evidence
    has to distinguish them.
    """
    return JobEventRow(
        job_id=row.id,
        ts=now,
        event="FORCED_DISPATCH",
        from_state=row.state,
        to_state=JobState.DISPATCHED if accepted else row.state,
        detail={
            "reason": "latest_safe_start reached; dispatched ignoring carbon",
            "latest_safe_start": (
                None if row.latest_safe_start is None else row.latest_safe_start.isoformat()
            ),
            "deadline": row.deadline.isoformat(),
            "now": now.isoformat(),
            "margin_s": int(margin.total_seconds()),
            "forecast_sigma": sigma,
            "assigned_slot": (None if row.assigned_slot is None else row.assigned_slot.isoformat()),
            "accepted": accepted,
            "dispatch_error": reason,
        },
    )
