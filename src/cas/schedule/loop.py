"""Rolling re-optimisation (T3.5, ARCHITECTURE §6).

One tick: take the lock, load the live queue, fetch the newest forecast, solve, persist a
placement per job with the reasoning behind it, release the lock. Repeat every
`scheduler.interval_s`.

**Re-solving the whole queue every tick is the design, not laziness.** The forecast moves,
jobs arrive and leave, and capacity changes; a plan is only ever a current best guess, and
incrementally patching one would accumulate the drift the re-solve exists to remove. The
previous plan is passed in as a warm start so the cost of re-solving is small.

**Every placement is written with its reason** (CONVENTIONS §6): the slot, the intensity
forecast for it, what the job is expected to emit there, and the alternatives that were
available and rejected. This log is the thesis' evidence for *why* each job went where it
did. "The scheduler chose 03:00" is an assertion; "it chose 03:00 at 89 gCO2eq/kWh over
18:00 at 231, saving 54 gCO2eq" is a finding.

**A tick never touches `latest_safe_start`.** That bound is the Deadline Safety Guard's,
written at admission from forecast uncertainty, and the guard must not depend on the
solver having run. If a tick could move it, a bad solve could push a deadline out — which
is precisely the coupling ARCHITECTURE §7 forbids.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.events import EventPublisher, NullPublisher
from cas.core.events import plan as plan_event
from cas.core.logging import get_logger
from cas.core.metrics import SCHEDULER_TICKS
from cas.core.models import ResourceEstimate
from cas.core.settings import EnergySettings, SchedulerSettings
from cas.core.states import JobState, is_allowed
from cas.core.tables import JobEventRow, JobRow
from cas.core.timeutil import ensure_utc, utcnow
from cas.forecast.service import ForecastService
from cas.schedule.energy import estimate_energy_kwh
from cas.schedule.lock import TickLock, for_solver
from cas.schedule.repository import JobRepository
from cas.schedule.runner import Plan, SolverRunner
from cas.schedule.slots import SlotGrid, align_origin
from cas.schedule.solver import BuiltModel, Capacity, SolverJob, build_model, intensity_by_slot

log = get_logger(__name__)

#: How many rejected slots to record per decision. The full set is up to 48 entries per
#: job, which would bloat the audit table without adding anything: the best few
#: alternatives are what makes a choice defensible, not an exhaustive enumeration.
ALTERNATIVES_LOGGED = 3


@dataclass(frozen=True)
class TickResult:
    """What one tick did. Returned rather than logged only, so tests can assert on it."""

    ran: bool
    jobs_considered: int = 0
    scheduled: int = 0
    unplaceable: int = 0
    plan: Plan | None = None
    #: Set when the tick could not proceed — lock held, no forecast, empty queue.
    skipped_reason: str | None = None


class SchedulerLoop:
    """Re-optimises the live queue on a fixed interval."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        forecast: ForecastService,
        redis: aioredis.Redis[bytes],
        scheduler: SchedulerSettings,
        energy: EnergySettings,
        region: str = "UK",
        horizon_slots: int = 48,
        events: EventPublisher | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._forecast = forecast
        self._redis = redis
        self._scheduler = scheduler
        self._energy = energy
        self._region = region
        self._events = events or NullPublisher()
        self._horizon_slots = horizon_slots
        self._runner = SolverRunner(time_limit_s=scheduler.solver_time_limit_s)
        #: The last plan that reached the database, used as the next tick's warm start.
        self._last_plan: Plan | None = None

    @property
    def last_plan(self) -> Plan | None:
        return self._last_plan

    async def run_forever(self) -> None:
        """Tick until cancelled.

        Exceptions are caught per tick rather than allowed to end the loop: a scheduler
        that stops on one bad forecast stops optimising forever, and the failure would
        look like a system that simply is not saving much carbon.
        """
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                SCHEDULER_TICKS.labels(outcome="error").inc()
                log.exception("scheduler.tick_failed", error=str(exc))
            await asyncio.sleep(self._scheduler.interval_s)

    async def tick(self, *, now: datetime | None = None) -> TickResult:
        """One re-optimisation pass, under the lock."""
        moment = ensure_utc(now, name="now") if now is not None else utcnow()

        async with TickLock(
            redis=self._redis, ttl_ms=for_solver(self._scheduler.solver_time_limit_s)
        ) as lock:
            if not lock.acquired:
                SCHEDULER_TICKS.labels(outcome="skipped_locked").inc()
                return TickResult(ran=False, skipped_reason="lock held by another tick")
            return await self._run_tick(moment)

    async def _run_tick(self, now: datetime) -> TickResult:
        grid = SlotGrid(
            origin=align_origin(now, self._scheduler.slot_minutes),
            slot_minutes=self._scheduler.slot_minutes,
            count=self._horizon_slots,
        )

        # One session for the whole tick. The rows loaded here are the rows mutated at the
        # end: reloading them in a second session would leave the first set detached, and
        # mutations to a detached row are silently discarded — a tick that logs a full plan
        # and writes nothing.
        async with session_scope(self._session_factory) as session:
            rows = [
                row for row in await JobRepository(session).live_jobs() if not _due(row, now=now)
            ]
            if not rows:
                SCHEDULER_TICKS.labels(outcome="empty").inc()
                return TickResult(ran=True, skipped_reason="no live jobs")

            intensity = await self._intensity(grid, now=now)
            if not intensity:
                # Without a forecast there is nothing to optimise against. Leaving the
                # queue alone is correct: the existing plan stands, the guard still governs
                # deadlines, and inventing intensities would produce a confident wrong plan.
                SCHEDULER_TICKS.labels(outcome="no_forecast").inc()
                log.warning(
                    "scheduler.no_forecast",
                    region=self._region,
                    jobs=len(rows),
                    action="left the existing plan in place; the Safety Guard still governs",
                )
                return TickResult(ran=True, jobs_considered=len(rows), skipped_reason="no forecast")

            jobs = [self._to_solver_job(row, now=now) for row in rows]
            built = build_model(
                jobs=jobs,
                intensity=intensity,
                capacity=Capacity(
                    cores=self._scheduler.capacity_cores,
                    mem_gb=self._scheduler.capacity_mem_gb,
                ),
                grid=grid,
            )
            plan = self._runner.solve(built, previous=self._last_plan)
            scheduled = self._apply(session, rows, plan, built, at=now)

        self._last_plan = plan

        # One event per tick rather than one per placement: a tick can move fifty jobs, and
        # fifty messages would tell the dashboard the same thing fifty times. It refetches
        # once either way.
        if scheduled or plan.unplaceable:
            await self._events.publish(
                plan_event(scheduled=scheduled, unplaceable=len(plan.unplaceable))
            )

        SCHEDULER_TICKS.labels(
            outcome="fell_back" if plan.stats and plan.stats.fell_back else "solved"
        ).inc()
        return TickResult(
            ran=True,
            jobs_considered=len(rows),
            scheduled=scheduled,
            unplaceable=len(plan.unplaceable),
            plan=plan,
        )

    async def _intensity(self, grid: SlotGrid, *, now: datetime) -> dict[int, float]:
        """Forecast intensity per slot, or an empty mapping if none can be had."""
        try:
            response = await self._forecast.forecast(
                self._region, horizon_h=self._horizon_slots, now=now
            )
        except Exception as exc:
            # Broad: every forecast failure has the same answer here — do not re-plan.
            log.warning("scheduler.forecast_unavailable", error=str(exc))
            return {}

        points: dict[datetime, float] = {}
        dropped = 0
        for point in response.points:
            raw_ts, q50 = point.get("ts"), point.get("q50")
            if not (isinstance(raw_ts, str) and isinstance(q50, int | float)):
                continue
            value = float(q50)
            if not math.isfinite(value) or value < 0:
                # NaN, infinity or a negative intensity is a broken model, not a clean
                # grid. Dropped rather than clamped: a slot with no usable forecast is
                # excluded from the model entirely (T3.3), which is honest, whereas
                # clamping a NaN to zero would make it the most attractive slot on the
                # grid and pull every job into it.
                dropped += 1
                continue
            points[datetime.fromisoformat(raw_ts)] = value

        if dropped:
            log.warning(
                "scheduler.forecast_points_dropped",
                region=self._region,
                dropped=dropped,
                kept=len(points),
                reason="non-finite or negative intensity",
            )
        return intensity_by_slot(grid, points)

    def _to_solver_job(self, row: JobRow, *, now: datetime) -> SolverJob:
        """Translate a stored job into the solver's flat view.

        `release` is `now`, not the submission time: the past is not schedulable, and a
        release in the past would offer slots that have already begun.

        Energy is the caller's estimate when given and derived from resources otherwise,
        so a caller who has measured its workload is trusted over a linear model
        (ARCHITECTURE §8).
        """
        duration_h = row.duration_est_s / 3600.0
        energy_kwh = row.energy_estimate_kwh
        if energy_kwh is None:
            energy_kwh = estimate_energy_kwh(
                ResourceEstimate(cpu_cores=row.cpu_cores, mem_gb=row.mem_gb),
                duration_h,
                self._energy,
            )
        return SolverJob(
            job_id=row.id,
            release=now,
            deadline=row.deadline,
            duration_h=duration_h,
            cpu_cores=row.cpu_cores,
            mem_gb=row.mem_gb,
            energy_kwh=energy_kwh,
        )

    def _apply(
        self,
        session: AsyncSession,
        rows: list[JobRow],
        plan: Plan,
        built: BuiltModel,
        *,
        at: datetime,
    ) -> int:
        """Write each placement with the reasoning that produced it.

        One transaction for the whole plan: partially applying it would leave some jobs
        pointing at slots chosen against a capacity picture the rest of the plan
        contradicts.
        """
        by_id = {row.id: row for row in rows}
        written = 0

        for job_id, slot in plan.placements.items():
            row = by_id.get(job_id)
            if row is None:
                continue
            if row.assigned_slot == slot and row.state is JobState.SCHEDULED:
                # Unchanged. An event per tick for a job that did not move would bury the
                # decisions that did under five minutes of noise.
                continue
            if row.state is not JobState.SCHEDULED and not is_allowed(
                row.state, JobState.SCHEDULED
            ):
                # The state machine is enforced here too, not just in the domain model:
                # `job_events` is the audit trail behind the zero-violation claim and an
                # impossible transition in it would discredit the whole trail (D-011).
                log.error(
                    "scheduler.illegal_transition",
                    job_id=str(job_id),
                    from_state=row.state.value,
                    to_state=JobState.SCHEDULED.value,
                )
                continue

            detail = self._decision_detail(job_id, slot, built)
            session.add(_decision_event(row, slot, detail, at=at))
            row.assigned_slot = slot
            row.assigned_region = self._region
            row.state = JobState.SCHEDULED
            written += 1

            log.info("scheduler.job_scheduled", job_id=str(job_id), **detail)

        return written

    def _decision_detail(
        self, job_id: UUID, slot: datetime, built: BuiltModel
    ) -> dict[str, object]:
        """The evidence behind one placement.

        Records what was rejected as well as what was chosen. A slot with nothing to
        compare it against is not a decision anyone can audit.
        """
        costs = built.costs.get(job_id, {})
        index = built.grid.slot_index(slot)
        chosen_cost = costs.get(index) if index is not None else None

        alternatives = sorted(
            ((cost, other) for other, cost in costs.items() if other != index),
            key=lambda pair: pair[0],
        )[:ALTERNATIVES_LOGGED]

        forecast = None if index is None else built.intensity.get(index)

        detail: dict[str, object] = {
            "slot": slot.isoformat(),
            "feasible_slots": len(costs),
            # The intensity the choice was made against, so a stored decision can be
            # re-checked against what the grid actually did.
            "forecast_gco2_kwh": None if forecast is None else round(forecast, 3),
            "expected_gco2": None if chosen_cost is None else round(chosen_cost, 3),
            "alternatives": [
                {
                    "slot": built.grid.slot_start(other).isoformat(),
                    "expected_gco2": round(cost, 3),
                }
                for cost, other in alternatives
            ],
            "alternatives_considered": len(costs) - 1,
        }
        if chosen_cost is not None and alternatives:
            # The number the thesis actually wants: what this placement saved against the
            # next-best option the solver had.
            detail["saved_vs_next_best_gco2"] = round(alternatives[0][0] - chosen_cost, 3)
        return detail


def _due(row: JobRow, *, now: datetime) -> bool:
    """True when this job's chosen slot has already opened, so it belongs to the releaser.

    **Excluding these from re-optimisation is what makes the plan reachable at all.**

    Without it the loop and the releaser livelock. A job scheduled for 12:00 is not
    released until a releaser tick lands at or after 12:00; but if the loop ticks first, it
    finds 12:00 in the past, drops it from the feasible set, and re-plans the job to 13:00.
    The same thing happens at 13:00, and at 14:00, and so on: the job is perpetually
    scheduled for a slot it is never allowed to reach, sliding later on every tick until
    only one feasible slot is left and the guard force-dispatches it there.

    That is not a hypothetical. The T5.5 demo replay caught it on a real 36-hour window:
    one job was correctly placed at 12:00 (expected 13.0 gCO2eq) and then walked forward
    slot by slot to 18:00 (expected 30.5) — into the evening peak, more than doubling its
    emissions, having originally been submitted during the cleanest part of the day. Two
    such jobs were enough to turn the whole scenario's saving negative.

    The failure is quiet in exactly the way that matters: every deadline is still met, the
    solver's own logs show it minimising correctly at every single tick, and each
    individual decision is defensible given the slots still available to it. Only the
    sequence is wrong.

    A job left here is not abandoned. The releaser retries every 60s, and if it never
    succeeds the guard still force-dispatches at `latest_safe_start` — so the safety
    property does not depend on any of this.
    """
    return (
        row.state is JobState.SCHEDULED
        and row.assigned_slot is not None
        and row.assigned_slot <= now
    )


def _decision_event(
    row: JobRow, slot: datetime, detail: dict[str, object], *, at: datetime
) -> JobEventRow:
    """A `SCHEDULED` or `RESCHEDULED` audit row.

    Two event names for one column change, because they mean different things: the first
    placement of a queued job, versus re-optimisation moving a job that already had one.
    A rising `RESCHEDULED` count means the forecast is churning, which is worth being able
    to see.
    """
    already_scheduled = row.state is JobState.SCHEDULED
    return JobEventRow(
        job_id=row.id,
        ts=at,
        event="RESCHEDULED" if already_scheduled else "SCHEDULED",
        from_state=row.state,
        to_state=JobState.SCHEDULED,
        detail={
            **detail,
            "previous_slot": (None if row.assigned_slot is None else row.assigned_slot.isoformat()),
        },
    )
