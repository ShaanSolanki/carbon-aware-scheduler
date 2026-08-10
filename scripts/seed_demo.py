"""Seed a reproducible demo scenario for the dashboard figures (T5.5).

    uv run python scripts/seed_demo.py --hours 36 --jobs 14
    uv run python scripts/seed_demo.py --purge          # remove it again

**What is real here and what is not, stated plainly, because these figures end up in a
thesis.**

Real:

- the carbon intensity, every point of it — measured half-hourly data collected from the
  UK National Grid ESO API and stored by this system's own collector;
- the forecast, produced by the trained LightGBM model, and **issued as of each simulated
  moment** rather than with hindsight. `ForecastService.forecast(now=...)` builds its
  features from data up to that moment only, so the solver sees the same imperfect
  prediction it would have seen at the time;
- the admission checks, the deadline-safety margins, the CP-SAT placement, and the
  attribution arithmetic — every one of them the production code path, called directly.

Not real:

- **the workload.** There is no client workload to replay, so the jobs are synthetic:
  durations, resource sizes and deadlines drawn from a fixed seed. Everything downstream is
  real machinery operating on a made-up queue;
- the execution. No process runs. A job "completes" when the simulated clock passes its
  dispatch time plus its duration, so the measured runtime equals the estimate exactly.
  Real runtimes drift, and T5.1 exists precisely because they do.

That makes this an **illustration of the mechanism, not an evaluation result.** The
measured comparison against baselines is Phase 6, with a proper experimental protocol.
Figures produced from this script carry that caveat in `thesis/figures/dashboard/README.md`
and must never be presented as the project's results.

Everything written is tagged `DEMO-` in `external_ref` and can be removed with `--purge`.
The script refuses to touch anything else.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

import redis.asyncio as aioredis
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.attribution import stats
from cas.attribution.engine import attribute, persist
from cas.core.db import create_engine, create_session_factory, session_scope
from cas.core.errors import DataQualityError
from cas.core.logging import configure_logging, get_logger
from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import Settings, load_settings
from cas.core.states import JobState
from cas.core.tables import AttributionRow, JobEventRow, JobRow, StatsRollupRow
from cas.core.timeutil import utcnow
from cas.forecast.service import ForecastService, registry_from_settings
from cas.schedule.dispatch import (
    DispatchRequest,
    DispatchResult,
    ExecutionState,
    ExecutionStatus,
)
from cas.schedule.guard import DeadlineGuard
from cas.schedule.loop import SchedulerLoop
from cas.schedule.release import SlotReleaser
from cas.schedule.submission import SubmissionService
from cas.schedule.supervisor import ExecutionSupervisor

log = get_logger(__name__)

#: Every row this script creates carries it. `--purge` deletes exactly these and nothing
#: else, so a demo run can never take collected history or a real job with it.
PREFIX = "DEMO-"

#: Fixed, so two runs a week apart produce the same workload and a figure can be
#: regenerated to match one already in the thesis.
SEED = 20260805

#: Simulated clock granularity. Fine enough that dispatches land in visibly different
#: places on the intensity curve, coarse enough that a 36-hour replay is a minute's work
#: rather than an hour's.
STEP = timedelta(minutes=30)


@dataclass(frozen=True)
class Pending:
    """A job waiting to be submitted at its own moment in the replay."""

    at: datetime
    spec: JobSpec


class SimulatedDispatcher:
    """A `Dispatcher` whose executor is the simulated clock.

    Exists so the replay can drive the **real** `DeadlineGuard` and `ExecutionSupervisor`
    rather than reimplementing what they do. The first version of this script moved jobs
    between states itself and skipped the guard entirely — and produced a deadline
    violation on the first run, because a job the solver could not place stayed QUEUED with
    nobody watching its bound. That is exactly the job the guard exists to rescue, so a demo
    that omits the guard is not demonstrating the system.

    `now` is set by the replay before each step; nothing here reads the wall clock.
    """

    def __init__(self, *, now: datetime) -> None:
        self.now = now
        #: `handle -> (job_id, started_at, duration_s)`
        self._running: dict[str, tuple[UUID, datetime, int]] = {}
        self.dispatched: list[tuple[UUID, bool]] = []

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        handle = f"sim-{request.job_id}"
        self._running[handle] = (request.job_id, self.now, request.duration_est_s)
        # `forced` is recorded but changes nothing about what happens next — see
        # `DispatchRequest`, which requires every dispatcher to treat both values
        # identically.
        self.dispatched.append((request.job_id, request.forced))
        return DispatchResult(
            job_id=request.job_id, accepted=True, handle=handle, dispatched_at=self.now
        )

    async def poll(self, handle: str) -> ExecutionStatus:
        entry = self._running.get(handle)
        if entry is None:
            return ExecutionStatus(state=ExecutionState.UNKNOWN)

        _, started, duration_s = entry
        finished = started + timedelta(seconds=duration_s)
        if self.now < finished:
            return ExecutionStatus(state=ExecutionState.RUNNING, started_at=started)

        # No failures are simulated. Real executors fail, and the resulting FAILED jobs
        # carry no attribution — worth knowing when reading a figure from this script.
        return ExecutionStatus(
            state=ExecutionState.SUCCEEDED,
            started_at=started,
            finished_at=finished,
            exit_code=0,
        )

    async def release(self, handle: str) -> None:
        self._running.pop(handle, None)


def workload(*, start: datetime, hours: int, count: int) -> list[Pending]:
    """A synthetic queue, drawn from a fixed seed.

    Deliberately varied in slack: some jobs have most of a day to play with and will be
    placed in a trough, others have barely more than their own runtime and will be
    dispatched almost immediately. A workload that was uniformly slack would make the
    scheduler look far better than it is, since the saving comes entirely from the jobs
    that had room to move.
    """
    rng = random.Random(SEED)
    jobs: list[Pending] = []

    for n in range(count):
        # Spread across the whole window, right up to `now`. Stopping short of the end
        # would mean every job had time to finish before the replay ended, leaving the
        # deferred-queue view permanently empty — and a real queue always has recent
        # arrivals still waiting for a cleaner window.
        submitted = start + timedelta(minutes=rng.randrange(0, max(1, hours * 60), 30))
        duration_s = rng.choice([1800, 3600, 5400, 7200])
        # Slack as a multiple of runtime, spanning "no choice at all" to "a whole day".
        slack_h = rng.choice([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 18.0])

        jobs.append(
            Pending(
                at=submitted,
                spec=JobSpec(
                    deadline=submitted + timedelta(seconds=duration_s) + timedelta(hours=slack_h),
                    duration_est_s=duration_s,
                    resources=ResourceEstimate(
                        cpu_cores=float(rng.choice([1, 2, 4, 8])),
                        mem_gb=float(rng.choice([2, 4, 8, 16])),
                    ),
                    region_pref="UK",
                    external_ref=f"{PREFIX}{n:03d}",
                ),
            )
        )

    return sorted(jobs, key=lambda job: job.at)


async def purge(factory: async_sessionmaker[AsyncSession]) -> int:
    """Remove every demo row. Scoped to `DEMO-` and nothing wider."""
    async with factory() as db, db.begin():
        ids = (
            (await db.execute(select(JobRow.id).where(JobRow.external_ref.like(f"{PREFIX}%"))))
            .scalars()
            .all()
        )
        if ids:
            await db.execute(delete(AttributionRow).where(AttributionRow.job_id.in_(ids)))
            # The append-only trigger on `job_events` blocks the cascade, so it comes off
            # for the delete and goes straight back on in a `finally` — leaving it disabled
            # would silently void that guarantee for everything afterwards.
            await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
            try:
                await db.execute(delete(JobEventRow).where(JobEventRow.job_id.in_(ids)))
                await db.execute(delete(JobRow).where(JobRow.id.in_(ids)))
            finally:
                await db.execute(
                    text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only")
                )

        # The rollup is a cache of the attribution rows, so it has to be rebuilt from
        # what is left rather than merely decremented.
        await db.execute(delete(StatsRollupRow))

    async with factory() as db, db.begin():
        await stats.verify(db)

    return len(ids)


async def replay(
    *,
    factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    forecast: ForecastService,
    redis: aioredis.Redis[bytes],
    hours: int,
    count: int,
) -> None:
    """Walk the clock forward, running the real scheduler at every step."""
    now = utcnow()
    start = now - timedelta(hours=hours)

    submission = SubmissionService(
        session_factory=factory,
        scheduler=settings.scheduler,
        guard=settings.guard,
        forecast=forecast,
        region="UK",
    )
    loop = SchedulerLoop(
        session_factory=factory,
        forecast=forecast,
        redis=redis,
        scheduler=settings.scheduler,
        energy=settings.energy,
        region="UK",
    )

    executor = SimulatedDispatcher(now=start)
    guard = DeadlineGuard(
        session_factory=factory,
        dispatcher=executor,
        guard=settings.guard,
        forecast=forecast,
        region="UK",
    )
    releaser = SlotReleaser(
        session_factory=factory, dispatcher=executor, interval_s=STEP.total_seconds()
    )
    supervisor = ExecutionSupervisor(session_factory=factory, dispatcher=executor)

    queue = workload(start=start, hours=hours, count=count)
    submitted = 0
    rejected = 0

    moment = start
    while moment <= now:
        executor.now = moment

        # 1. Anything whose submission time has arrived goes in, through the real
        #    admission checks — including the ones that will refuse it outright.
        while queue and queue[0].at <= moment:
            pending = queue.pop(0)
            result = await submission.submit(pending.spec, now=moment)
            submitted += 1
            if not result.accepted:
                rejected += 1

        # 2. The real solver re-optimises the live queue against a forecast issued as of
        #    this moment. Failures are logged and stepped over rather than fatal: a tick
        #    that cannot produce a plan is a real operating condition, and the loop's own
        #    `run_forever` treats it the same way.
        try:
            await loop.tick(now=moment)
        except Exception as exc:
            log.warning("demo.tick_failed", at=moment.isoformat(), error=str(exc))

        # 3. The optimiser's own release: jobs whose chosen slot has arrived. This is the
        #    component whose absence this script exposed — without it every dispatch below
        #    comes back forced, and the carbon decision never reaches the executor.
        try:
            release_tick = await releaser.tick(now=moment)
            for released in release_tick.accepted:
                supervisor.track(released.job_id, f"sim-{released.job_id}")
        except Exception as exc:
            log.warning("demo.release_failed", at=moment.isoformat(), error=str(exc))

        # 4. The real Deadline Safety Guard: recompute bounds, force-dispatch anything at
        #    its limit. Runs after the releaser, so a job whose slot has arrived is
        #    released on its carbon decision rather than being force-dispatched in the same
        #    tick — and anything the solver could not place is still rescued here.
        try:
            tick = await guard.tick(now=moment)
            for forced_dispatch in tick.forced:
                if forced_dispatch.accepted:
                    supervisor.track(forced_dispatch.job_id, f"sim-{forced_dispatch.job_id}")
        except Exception as exc:
            log.warning("demo.guard_failed", at=moment.isoformat(), error=str(exc))

        # 5. The real supervisor advances DISPATCHED -> RUNNING -> COMPLETED from what the
        #    simulated executor reports.
        await supervisor.poll_once(now=moment)

        moment += STEP

    log.info(
        "demo.replay_done",
        submitted=submitted,
        rejected=rejected,
        dispatched=len(executor.dispatched),
        forced=sum(1 for _, forced in executor.dispatched if forced),
    )


async def attribute_all(factory: async_sessionmaker[AsyncSession]) -> tuple[int, int]:
    """Attribute every completed demo job and roll the totals up.

    The same `attribute` / `persist` / `record` path the supervisor uses in production —
    so the number on the dashboard is produced by the code the thesis describes, not by
    this script.
    """
    attributed = 0
    skipped = 0

    async with session_scope(factory) as db:
        rows = (
            (
                await db.execute(
                    select(JobRow)
                    .where(JobRow.external_ref.like(f"{PREFIX}%"))
                    .where(JobRow.state == JobState.COMPLETED)
                )
            )
            .scalars()
            .all()
        )

        settings = load_settings()
        for row in rows:
            try:
                result = await attribute(db, row, settings.energy)
            except DataQualityError as exc:
                # Raised when an observed intensity is missing over either window, which is
                # correct behaviour: a partial integral would understate the figure
                # silently. Here it just means the job sits outside the collected range.
                log.warning("demo.attribute_skipped", job=row.external_ref, error=str(exc))
                skipped += 1
                continue

            if result is None:
                skipped += 1
                continue

            await persist(db, result)
            await stats.record(db, result)
            attributed += 1

    return attributed, skipped


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=36, help="How far back to start the replay.")
    parser.add_argument("--jobs", type=int, default=14, help="How many synthetic jobs.")
    parser.add_argument("--purge", action="store_true", help="Delete the demo data and exit.")
    args = parser.parse_args()

    configure_logging()
    settings = load_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)

    try:
        removed = await purge(factory)
        log.info("demo.purged", jobs=removed)
        if args.purge:
            return 0

        forecast = ForecastService(
            registry=registry_from_settings(settings.forecast.model_dir),
            session_factory=factory,
            ttl_s=0,  # No caching: every simulated moment needs its own forecast.
            collect_interval_s=settings.sources.collect_interval_s,
        )
        redis: aioredis.Redis[bytes] = aioredis.from_url(settings.redis.url)

        try:
            await replay(
                factory=factory,
                settings=settings,
                forecast=forecast,
                redis=redis,
                hours=args.hours,
                count=args.jobs,
            )
        finally:
            await redis.aclose()

        attributed, skipped = await attribute_all(factory)
        log.info("demo.attributed", attributed=attributed, skipped=skipped)

        async with session_scope(factory) as db:
            result = await stats.read(db)
        log.info(
            "demo.stats",
            jobs=result.jobs,
            avoided_gco2=round(result.avoided_gco2, 1),
            saving_share=round(result.saving_share, 4),
            deadline_violations=result.deadline_violations,
            negative_jobs=result.negative_jobs,
        )
    finally:
        await engine.dispose()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
