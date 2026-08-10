"""Replay harness: FCFS baseline vs carbon-aware, on a virtual clock (T6.2).

Every number in the results chapter comes out of here, so the design is driven by one
question: **what would make this comparison invalid?**

**Identical accounting for both arms.** The energy model, the observed intensity series,
the capacity limit and the emissions integral are the same objects for FCFS and for
carbon-aware. The *only* difference between the arms is when a job is dispatched. If any
other thing differed, the delta would be measuring that instead.

**The baseline gets every advantage.** FCFS dispatches at the exact submission instant,
with no tick quantisation and no scheduling delay, the moment capacity allows. That is the
strongest possible version of "just run it now" — a baseline handicapped by the
simulation's clock would inflate the saving for free. The carbon arm, by contrast, is
quantised onto the same hourly slot grid it uses in production, so it carries a real cost
the baseline does not.

**Forecasts are frozen snapshots keyed by the moment they were issued.** Each decision sees
exactly the forecast that would have been available at the time — no hindsight anywhere.
Snapshots are precomputed once (`cas eval snapshot`) and read from a file, which is what
makes a replay reproducible: two runs a month apart consult the same predictions, and the
model can be retrained without silently changing a committed result.

**Emissions always integrate *observed* intensity**, in both arms, over the interval a job
really occupied. Scoring the carbon arm against its own forecast would let a confidently
wrong model report a saving it never made.

**No wall clock, no randomness that is not seeded, sorted iteration everywhere.** Same
inputs must give a byte-identical result; `tests/unit/test_replay.py` asserts it.

What this harness does *not* do: it does not exercise the async plumbing — the Redis lock,
the event bus, the process supervision. It exercises the decision logic, which is what is
being evaluated. Whether the components stay up is what T3.9 and the kind e2e are for.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid5

from cas.core.errors import SolverError
from cas.core.models import ResourceEstimate
from cas.core.settings import EnergySettings, GuardSettings, SchedulerSettings
from cas.eval.trace import TraceJob
from cas.schedule.energy import estimate_energy_kwh, integrate_emissions
from cas.schedule.margin import max_margin, safety_margin
from cas.schedule.runner import SolverRunner
from cas.schedule.slots import SlotGrid, align_origin
from cas.schedule.solver import Capacity, SolverJob, build_model, intensity_by_slot

Arm = Literal["fcfs", "carbon"]

#: How often the solver re-optimises. Matches the production slot width, because the solver
#: places jobs on exactly this grid — a finer clock would let the carbon arm act on
#: decisions it could not actually express.
SOLVER_TICK = timedelta(hours=1)

#: How often the guard and the releaser run.
#:
#: **Separate from the solver tick, and that separation is not cosmetic.** Running both on
#: one hourly clock produced 40 deadline violations in jobs the guard had released "on
#: time": a bound falling at 10:15 was not acted on until 11:00, and any job whose safety
#: margin was under 45 minutes missed. That is an artefact of the simulation's clock, not
#: of the deadline logic — in production the guard ticks every 60 seconds and the solver
#: every 300, exactly so a bound is never waited on for an hour.
#:
#: Five minutes rather than sixty seconds keeps the replay tractable (a week at 60s is
#: 10,080 iterations per arm) while bounding the quantisation error at five minutes,
#: comfortably inside the 30-minute floor on the safety margin.
GUARD_TICK = timedelta(minutes=5)

#: Multiplier on peak run-on-arrival demand when sizing the evaluation cluster.
#:
#: **The cluster is sized so the FCFS baseline never queues.** That is the rule, and it is
#: not a preference — it is what makes the baseline a baseline. If capacity binds, FCFS
#: stops being "run it now" and becomes "run it when there is room", which is itself a
#: scheduling policy; its jobs start missing deadlines through no fault of the deadline
#: logic, and the comparison measures overload rather than carbon.
#:
#: Two earlier sizings were wrong and both were caught by the baseline misbehaving rather
#: than by reasoning:
#:
#: - the production default of 64 cores gives 143% mean utilisation on `week_v1` — an
#:   overload test;
#: - sizing for 50% *mean* utilisation still produced 50 FCFS deadline violations, because
#:   arrivals cluster in working hours and peak demand is 3.4x the mean. Mean utilisation
#:   is simply the wrong statistic for a daytime-clustered workload.
#:
#: So capacity is derived from peak concurrent demand under run-on-arrival, which is by
#: construction the most the baseline can ever need. The carbon arm gets no advantage from
#: this: extra headroom is exactly what lets FCFS run everything immediately, which is the
#: hardest baseline to beat.
#:
#: T6.5 varies capacity deliberately and reports how the headline number moves. Nothing
#: else may.
PEAK_HEADROOM = 1.0

#: Namespace for deriving a stable UUID from a trace reference. The solver keys on UUIDs
#: and `uuid4()` would make every run different, which would defeat the determinism the
#: whole harness exists to provide.
_NAMESPACE = UUID("6f0a2c1e-2b4d-4a7f-9c3e-5d8b1a0f7e42")


def job_uuid(ref: str) -> UUID:
    return uuid5(_NAMESPACE, ref)


@dataclass(frozen=True)
class ReplayInputs:
    """Everything the replay reads, frozen to a file.

    `observed` is the measured intensity series, keyed by half-hourly timestamp.
    `forecasts` maps `ts_issued -> {slot_ts: q50}` and `sigma` maps `ts_issued -> sigma`,
    both as they stood at that instant.
    """

    region: str
    observed: dict[datetime, float]
    forecasts: dict[datetime, dict[datetime, float]]
    sigma: dict[datetime, float]

    @classmethod
    def load(cls, path: Path) -> ReplayInputs:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            region=raw["region"],
            observed={datetime.fromisoformat(k): v for k, v in raw["observed"].items()},
            forecasts={
                datetime.fromisoformat(issued): {
                    datetime.fromisoformat(slot): value for slot, value in points.items()
                }
                for issued, points in raw["forecasts"].items()
            },
            sigma={datetime.fromisoformat(k): v for k, v in raw["sigma"].items()},
        )

    def forecast_at(self, moment: datetime) -> tuple[dict[datetime, float], float | None]:
        """The snapshot issued at or most recently before `moment`.

        Never a later one. Reaching forward for a fresher forecast is exactly the hindsight
        this harness exists to prevent, and it would be invisible in the results.
        """
        issued = [ts for ts in sorted(self.forecasts) if ts <= moment]
        if not issued:
            return {}, None
        latest = issued[-1]
        return self.forecasts[latest], self.sigma.get(latest)


@dataclass
class _Job:
    """A trace job as the simulation carries it."""

    ref: str
    job_class: str
    uid: UUID
    submitted_at: datetime
    deadline: datetime
    duration: timedelta
    cores: float
    mem_gb: float
    energy_kwh: float
    bound: datetime | None = None
    slot: datetime | None = None
    dispatched_at: datetime | None = None
    completed_at: datetime | None = None
    forced: bool = False
    rejected: bool = False
    #: True once the guard's bound passed while the job was still queued because the
    #: cluster was full. **A dispatch failure, not a deadline violation** — the two are
    #: kept apart deliberately (see `schedule/dispatch.py`): the guard's claim is that it
    #: *released* every job before its bound, and folding an executor or capacity problem
    #: into the violation count would make the zero-violation figure a statement about
    #: someone else's infrastructure.
    blocked: bool = False


@dataclass
class ReplayResult:
    arm: Arm
    region: str
    jobs: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def reproducible(self) -> dict[str, Any]:
        """Everything that must be identical across runs — i.e. all of it but the clock.

        Named rather than left to each caller to remember, so a future metric that happens
        to be machine-dependent has one obvious place to be excluded and one obvious
        docstring explaining why.
        """
        return {k: v for k, v in self.metrics.items() if k != "timings"}


def _to_jobs(trace: list[TraceJob], energy: EnergySettings) -> list[_Job]:
    jobs = []
    for entry in trace:
        duration = timedelta(seconds=entry.duration_est_s)
        jobs.append(
            _Job(
                ref=entry.ref,
                job_class=entry.job_class,
                uid=job_uuid(entry.ref),
                submitted_at=datetime.fromisoformat(entry.submitted_at),
                deadline=datetime.fromisoformat(entry.deadline),
                duration=duration,
                cores=entry.cpu_cores,
                mem_gb=entry.mem_gb,
                energy_kwh=estimate_energy_kwh(
                    ResourceEstimate(cpu_cores=entry.cpu_cores, mem_gb=entry.mem_gb),
                    duration.total_seconds() / 3600,
                    energy,
                ),
            )
        )
    return sorted(jobs, key=lambda job: (job.submitted_at, job.ref))


def _emissions(job: _Job, observed: dict[datetime, float]) -> float:
    """gCO2eq for the interval the job actually occupied, from measured intensity."""
    if job.dispatched_at is None or job.completed_at is None:
        return 0.0
    return integrate_emissions(
        start=job.dispatched_at,
        end=job.completed_at,
        energy_kwh=job.energy_kwh,
        intensity=observed,
    ).total_gco2


def capacity_for(trace: list[TraceJob], *, headroom: float = PEAK_HEADROOM) -> Capacity:
    """Cluster size at `headroom` x peak concurrent demand under run-on-arrival.

    Derived from the trace rather than configured, so the rule applies unchanged to any
    trace and the number cannot be quietly re-picked per experiment. See `PEAK_HEADROOM`
    for why peak rather than mean.
    """
    if headroom <= 0:
        raise ValueError(f"headroom must be positive, got {headroom}")

    # Sweep the arrival/departure events of the run-on-arrival schedule. Ties are broken by
    # processing departures first (negative deltas sort before positive at equal times), so
    # a job ending exactly as another starts does not count twice.
    events: list[tuple[datetime, float, float]] = []
    for job in trace:
        submitted = datetime.fromisoformat(job.submitted_at)
        events.append((submitted, job.cpu_cores, job.mem_gb))
        events.append(
            (submitted + timedelta(seconds=job.duration_est_s), -job.cpu_cores, -job.mem_gb)
        )
    events.sort()

    cores = mem = peak_cores = peak_mem = 0.0
    for _, d_cores, d_mem in events:
        cores += d_cores
        mem += d_mem
        peak_cores = max(peak_cores, cores)
        peak_mem = max(peak_mem, mem)

    return Capacity(cores=round(peak_cores * headroom), mem_gb=round(peak_mem * headroom))


def run_fcfs(
    trace: list[TraceJob],
    inputs: ReplayInputs,
    *,
    scheduler: SchedulerSettings,
    energy: EnergySettings,
    capacity: Capacity,
) -> ReplayResult:
    """Dispatch on submission, in arrival order, as soon as capacity allows.

    Event-driven rather than ticked, so the baseline never waits for a clock that only
    exists because the other arm needs one. Every hour of delay here would be an hour of
    saving handed to the carbon arm for free.
    """
    jobs = _to_jobs(trace, energy)
    running: list[_Job] = []
    cores_used = 0.0
    mem_used = 0.0
    waiting: list[_Job] = []

    def free_completed(now: datetime) -> None:
        nonlocal cores_used, mem_used
        for job in sorted(running, key=lambda j: (j.completed_at or now, j.ref)):
            if job.completed_at is not None and job.completed_at <= now:
                cores_used -= job.cores
                mem_used -= job.mem_gb
                running.remove(job)

    for job in jobs:
        now = job.submitted_at
        free_completed(now)
        waiting.append(job)

        # Strict FIFO: a small job cannot jump a large one that is waiting for room.
        # Backfilling would be a scheduling policy, and the baseline is meant to have none.
        while waiting:
            head = waiting[0]
            if cores_used + head.cores > capacity.cores:
                break
            if mem_used + head.mem_gb > capacity.mem_gb:
                break
            waiting.pop(0)
            head.dispatched_at = now
            head.completed_at = now + head.duration
            cores_used += head.cores
            mem_used += head.mem_gb
            running.append(head)

    # Anything still queued at the end of the trace drains as capacity frees. Without this
    # the baseline would simply never run its tail, and its emissions would look lower.
    while waiting:
        head = waiting[0]
        next_free = min((j.completed_at for j in running if j.completed_at), default=None)
        if next_free is None:
            break
        free_completed(next_free)
        if cores_used + head.cores <= capacity.cores and (
            mem_used + head.mem_gb <= capacity.mem_gb
        ):
            waiting.pop(0)
            head.dispatched_at = next_free
            head.completed_at = next_free + head.duration
            cores_used += head.cores
            mem_used += head.mem_gb
            running.append(head)

    return _summarise("fcfs", inputs, jobs, solver_ms=[], capacity=capacity)


def run_carbon(
    trace: list[TraceJob],
    inputs: ReplayInputs,
    *,
    scheduler: SchedulerSettings,
    energy: EnergySettings,
    guard: GuardSettings,
    capacity: Capacity,
    horizon_slots: int = 48,
) -> ReplayResult:
    """The real scheduler: solver places, guard rescues, releaser dispatches at the slot."""
    jobs = _to_jobs(trace, energy)
    by_ref = {job.ref: job for job in jobs}
    pending = list(jobs)
    queued: list[_Job] = []
    running: list[_Job] = []
    cores_used = 0.0
    mem_used = 0.0
    solver_ms: list[float] = []
    # **Single-threaded on purpose.** `SolverRunner`'s own docstring says it: a fixed
    # random seed does not make a parallel CP-SAT search reproducible, because the choice
    # among equal-cost optima depends on thread timing. Production runs multi-worker for
    # throughput; the evaluation trades that for byte-identical output, which is the
    # whole DoD of this harness and the reason any number in the results chapter can be
    # re-derived. The determinism test caught this on its first run.
    #
    # The wall-clock time limit is left as configured. It is never reached here — these
    # models solve to proven optimality in tens of milliseconds — but if it ever were, the
    # run would stop being reproducible and the p95 in the report would say so.
    runner = SolverRunner(time_limit_s=scheduler.solver_time_limit_s, workers=1)

    start = align_origin(jobs[0].submitted_at, scheduler.slot_minutes)
    # Long enough for the last job's deadline plus its run. A horizon that stopped at the
    # last arrival would leave deferred work unfinished and understate its emissions.
    end = max(job.deadline for job in jobs) + timedelta(hours=horizon_slots)

    now = start
    while now <= end:
        solver_due = (now - start) % SOLVER_TICK == timedelta(0)

        # 1. Completions free capacity first, so a job finishing this tick makes room in it.
        for job in sorted(running, key=lambda j: j.ref):
            if job.completed_at is not None and job.completed_at <= now:
                cores_used -= job.cores
                mem_used -= job.mem_gb
                running.remove(job)

        # 2. Arrivals, with their guard bound computed from the forecast as it stood.
        points, sigma = inputs.forecast_at(now)
        level = points.get(now)
        margin = (
            safety_margin(sigma=sigma, level=level, guard=guard)
            if sigma is not None and level
            else max_margin(guard)
        )
        while pending and pending[0].submitted_at <= now:
            job = pending.pop(0)
            latest = job.deadline - job.duration - margin
            if job.deadline - job.duration < job.submitted_at:
                job.rejected = True
                continue
            job.bound = latest
            queued.append(job)

        # 3. Re-optimise. Jobs whose slot has arrived are excluded — they belong to the
        #    releaser below, and re-planning them is the livelock D-032 documents.
        optimisable = [j for j in queued if not (j.slot is not None and j.slot <= now)]
        if solver_due and optimisable and points:
            grid = SlotGrid(
                origin=align_origin(now, scheduler.slot_minutes),
                slot_minutes=scheduler.slot_minutes,
                count=horizon_slots,
            )
            intensity = intensity_by_slot(grid, points)
            if intensity:
                solver_jobs = [
                    SolverJob(
                        job_id=j.uid,
                        release=max(now, j.submitted_at),
                        deadline=j.deadline,
                        duration_h=j.duration.total_seconds() / 3600,
                        cpu_cores=j.cores,
                        mem_gb=j.mem_gb,
                        energy_kwh=j.energy_kwh,
                    )
                    for j in sorted(optimisable, key=lambda j: j.ref)
                ]
                began = time.perf_counter()
                try:
                    built = build_model(
                        jobs=solver_jobs,
                        intensity=intensity,
                        capacity=capacity,
                        grid=grid,
                    )
                    plan = runner.solve(built)
                    solver_ms.append((time.perf_counter() - began) * 1000)
                    uid_to_ref = {j.uid: j.ref for j in optimisable}
                    for uid, slot in plan.placements.items():
                        ref = uid_to_ref.get(uid)
                        if ref is not None:
                            by_ref[ref].slot = slot
                except (ValueError, SolverError):
                    # The scale guard refuses a model whose per-job spread is below the
                    # rounding resolution. Correct behaviour — the plan would be chosen by
                    # rounding rather than by carbon — and a real operating condition, so
                    # the tick is skipped and the guard still governs deadlines.
                    solver_ms.append((time.perf_counter() - began) * 1000)

        # 4. Release at the chosen slot, then 5. force anything at its bound. Order matters:
        #    a job whose slot has arrived should run on its carbon decision rather than be
        #    recorded as a guard rescue in the same tick.
        for stage in ("slot", "forced"):
            for job in sorted(queued, key=lambda j: (j.bound or j.deadline, j.ref)):
                due = (
                    job.slot is not None and job.slot <= now
                    if stage == "slot"
                    else job.bound is not None and job.bound <= now
                )
                if not due:
                    continue
                if cores_used + job.cores > capacity.cores or (
                    mem_used + job.mem_gb > capacity.mem_gb
                ):
                    # Recorded only in the forced stage: the guard wanted this job to run
                    # now and the cluster had no room for it.
                    if stage == "forced":
                        job.blocked = True
                    continue
                queued.remove(job)
                job.dispatched_at = now
                job.completed_at = now + job.duration
                job.forced = stage == "forced"
                cores_used += job.cores
                mem_used += job.mem_gb
                running.append(job)

        now += GUARD_TICK

    return _summarise("carbon", inputs, jobs, solver_ms=solver_ms, capacity=capacity)


def _summarise(
    arm: Arm,
    inputs: ReplayInputs,
    jobs: list[_Job],
    *,
    solver_ms: list[float],
    capacity: Capacity,
) -> ReplayResult:
    records = []
    total = 0.0
    violations = 0
    slack_consumed_h = 0.0
    dispatched = 0
    forced = 0
    rejected = 0
    never_ran = 0
    blocked = 0
    late_after_release = 0

    for job in sorted(jobs, key=lambda j: j.ref):
        gco2 = _emissions(job, inputs.observed)
        total += gco2
        if job.rejected:
            rejected += 1
        elif job.dispatched_at is None:
            never_ran += 1
        else:
            dispatched += 1
            if job.forced:
                forced += 1
            if job.blocked:
                blocked += 1
            if job.completed_at is not None and job.completed_at > job.deadline:
                violations += 1
                # A job released on time that still finished late is the only kind of
                # violation the scheduler is answerable for. The rest were held up by a
                # full cluster, which is a capacity result, not a deadline-logic one.
                if not job.blocked:
                    late_after_release += 1
            slack_consumed_h += (job.dispatched_at - job.submitted_at).total_seconds() / 3600

        records.append(
            {
                "ref": job.ref,
                "class": job.job_class,
                "submitted_at": job.submitted_at.isoformat(),
                "deadline": job.deadline.isoformat(),
                "dispatched_at": None if not job.dispatched_at else job.dispatched_at.isoformat(),
                "completed_at": None if not job.completed_at else job.completed_at.isoformat(),
                "duration_s": int(job.duration.total_seconds()),
                "energy_kwh": round(job.energy_kwh, 6),
                "gco2e": round(gco2, 4),
                "forced": job.forced,
                "rejected": job.rejected,
                "capacity_blocked": job.blocked,
            }
        )

    latencies = sorted(solver_ms)
    metrics: dict[str, Any] = {
        "arm": arm,
        "region": inputs.region,
        # Reported, because the headline number moves with it and a reader cannot judge
        # the result without knowing how much room the scheduler had.
        "capacity_cores": capacity.cores,
        "capacity_mem_gb": capacity.mem_gb,
        "jobs": len(jobs),
        "dispatched": dispatched,
        "rejected": rejected,
        # A job the simulation never ran is a harness failure, not a result. Reported so it
        # can never be mistaken for a saving — emissions it did not produce would otherwise
        # look like emissions it avoided.
        "never_ran": never_ran,
        "forced_dispatches": forced,
        "total_gco2e": round(total, 3),
        "total_kgco2e": round(total / 1000, 4),
        "deadline_violations": violations,
        # The split that keeps the zero-violation claim meaningful. `capacity_blocked` is
        # an infrastructure outcome; `violations_after_timely_release` is the scheduler's,
        # and is the number that must be zero.
        "capacity_blocked": blocked,
        "violations_after_timely_release": late_after_release,
        "slack_consumed_h": round(slack_consumed_h, 2),
        "mean_slack_consumed_h": round(slack_consumed_h / max(dispatched, 1), 3),
    }
    if latencies:
        # **Under `timings`, and deliberately outside everything else.** Wall-clock
        # measurements cannot be byte-identical between runs — they depend on the machine,
        # the load on it, and CP-SAT's internal timing — so bundling them with the results
        # would make a reproducibility check fail for a reason that is not a reproducibility
        # problem. Every *decision* the harness makes is deterministic; how long it took to
        # make is a measurement of this computer.
        #
        # RESULTS-CONTRACT §3 asks for mean solver latency, so it is reported. It is simply
        # not part of what "same inputs, same output" means.
        metrics["timings"] = {
            "mean": round(sum(latencies) / len(latencies), 1),
            "p50": round(latencies[len(latencies) // 2], 1),
            "p95": round(latencies[int(len(latencies) * 0.95)], 1),
            "ticks": len(latencies),
        }

    return ReplayResult(arm=arm, region=inputs.region, jobs=records, metrics=metrics)


def compare(baseline: ReplayResult, carbon: ReplayResult) -> dict[str, Any]:
    """The headline table (RESULTS-CONTRACT §3).

    The reduction is computed from the two totals rather than accumulated per job, so it
    cannot disagree with the figures printed beside it.
    """
    base_total = baseline.metrics["total_gco2e"]
    carbon_total = carbon.metrics["total_gco2e"]
    reduction = (base_total - carbon_total) / base_total if base_total else 0.0

    return {
        "region": carbon.region,
        "jobs": carbon.metrics["jobs"],
        "fcfs_kgco2e": baseline.metrics["total_kgco2e"],
        "carbon_kgco2e": carbon.metrics["total_kgco2e"],
        "avoided_kgco2e": round((base_total - carbon_total) / 1000, 4),
        "carbon_reduction": round(reduction, 4),
        "fcfs_violations": baseline.metrics["deadline_violations"],
        "carbon_violations": carbon.metrics["deadline_violations"],
        "carbon_violations_after_timely_release": carbon.metrics["violations_after_timely_release"],
        "capacity_blocked": {
            "fcfs": baseline.metrics["capacity_blocked"],
            "carbon": carbon.metrics["capacity_blocked"],
        },
        "fcfs_mean_slack_consumed_h": baseline.metrics["mean_slack_consumed_h"],
        "carbon_mean_slack_consumed_h": carbon.metrics["mean_slack_consumed_h"],
        "forced_dispatches": carbon.metrics["forced_dispatches"],
        "rejected": carbon.metrics["rejected"],
        "never_ran": {
            "fcfs": baseline.metrics["never_ran"],
            "carbon": carbon.metrics["never_ran"],
        },
        "timings": carbon.metrics.get("timings"),
    }
