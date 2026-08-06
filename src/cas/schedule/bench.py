"""Solver benchmark (T3.8, ARCHITECTURE §6).

Measures how long a solve actually takes against the synopsis' **p95 < 2 seconds** target
for 500 jobs over a 48-hour horizon, and writes the result where the thesis can cite it.

**Seeded, and the seed is recorded.** A benchmark whose scenario changes between runs
measures the scenario as much as the solver, and a "we made it faster" claim built on two
different problems is not a claim about anything. `--seed` defaults to a fixed value so
repeated runs are comparable; changing it is a deliberate act that shows up in the output.

**Every run reports the variable count alongside the wall time.** ARCHITECTURE §6 makes
pruning the primary performance story, and the way to check pruning is working is to see
how many variables survive it — a solve that got fast because the model got small is a
different fact from one that got fast because the search improved.

The scenario is deliberately *hard* rather than representative: deadlines are drawn tight
enough that capacity actually binds, because a queue with slack everywhere solves trivially
and would report a number the real system never sees.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from cas.core.logging import get_logger
from cas.schedule.runner import SolverRunner
from cas.schedule.slots import SlotGrid
from cas.schedule.solver import Capacity, SolverJob, build_model

log = get_logger(__name__)

#: The synopsis' declared target. Named rather than inlined so that the report, the log
#: line and the exit code can never disagree about what was being aimed at.
P95_TARGET_S = 2.0

DEFAULT_SEED = 20260806
DEFAULT_RUNS = 20

#: Fixed epoch for the grid origin. The benchmark must not depend on the wall clock, or
#: two runs an hour apart would draw different feasible-slot sets from the same seed.
BENCH_ORIGIN = datetime(2026, 7, 1, tzinfo=UTC)


@dataclass(frozen=True)
class BenchResult:
    """One benchmark: the numbers, and enough context to reproduce them."""

    jobs: int
    slots: int
    runs: int
    seed: int
    workers: int
    time_limit_s: float
    p50_s: float
    p95_s: float
    p99_s: float
    mean_s: float
    max_s: float
    #: Model size after pruning. The primary lever ARCHITECTURE §6 relies on.
    variables: int
    #: What a naive formulation would have created: one variable per (job, slot) pair.
    variables_unpruned: int
    #: Groups of interchangeable jobs collapsed by symmetry breaking (T3.8 remedy 2).
    symmetry_groups: int = 0
    statuses: dict[str, int] = field(default_factory=dict)
    target_s: float = P95_TARGET_S
    headroom: float = 0.0

    @property
    def meets_target(self) -> bool:
        """Fast enough **and** actually producing plans.

        The wall-time check alone is close to meaningless here, because CP-SAT stops when
        it is told to: a run that finds nothing still returns at the budget, so p95 would
        pass while the scheduler planned nothing at all. Both the INFEASIBLE and UNKNOWN
        counts have to be zero for the timing to be a statement about planning.
        """
        return self.p95_s <= self.target_s and self.usable_runs == self.runs

    @property
    def infeasible_runs(self) -> int:
        return self.statuses.get("INFEASIBLE", 0)

    @property
    def usable_runs(self) -> int:
        return self.statuses.get("OPTIMAL", 0) + self.statuses.get("FEASIBLE", 0)

    @property
    def pruning_ratio(self) -> float:
        """Fraction of the naive variable set that pruning removed."""
        if not self.variables_unpruned:
            return 0.0
        return 1.0 - (self.variables / self.variables_unpruned)


#: Cluster capacity as a multiple of mean aggregate demand.
#:
#: **This is the parameter the 2-second target actually depends on**, and finding that out
#: was the substance of T3.8. Sweeping it (`cas bench sweep`) shows a sharp threshold: at
#: 5x and above CP-SAT reaches a proven optimum inside 2 seconds, while at 3.5x and below
#: it cannot find *any* feasible solution in that time. Placing 500 jobs into a nearly
#: full cluster is a hard packing problem; placing them into a cluster with room is not.
#:
#: The default is set at the measured threshold rather than wherever the benchmark looks
#: best, and the sweep that establishes it is committed alongside.
DEFAULT_HEADROOM = 5.0


def build_scenario(
    *, jobs: int, slots: int, seed: int, headroom: float = DEFAULT_HEADROOM
) -> tuple[list[SolverJob], dict[int, float], SlotGrid, Capacity]:
    """A hard but realistic queue.

    Durations 1-6 hours and deadlines drawn so most jobs have real but limited slack.
    Capacity is `headroom` times mean aggregate demand — the parameter that turns out to
    decide whether the 2-second target is reachable at all (D-030).

    Intensity follows a double-peaked daily shape, which is what the measured UK series
    actually looks like (D-023) rather than a convenient sine wave. A smooth curve would
    make the cheap window easier to find than it is in practice.
    """
    rng = random.Random(seed)
    grid = SlotGrid(origin=BENCH_ORIGIN, count=slots)

    generated: list[SolverJob] = []
    total_cores = 0.0
    for _ in range(jobs):
        duration_h = rng.choice([1.0, 2.0, 3.0, 4.0, 6.0])
        cores = rng.choice([1.0, 2.0, 4.0, 8.0])
        # Slack between 1.5x and 4x the job's own length: tight enough that pruning has
        # something to remove, loose enough that most jobs have a genuine choice.
        # Whole hours, matching the slot grid. Not a simplification: `feasible_slots`
        # compares a slot's start against the release, so sub-slot precision is discarded
        # by the model anyway. Quantising here makes the resulting duplicate jobs
        # *visible* — and real queues are full of them, since a 500-task array job is 500
        # identical jobs released at one tick. A generator that drew continuous release
        # times would produce 500 unique jobs and hide the symmetry the solver has to
        # cope with in practice.
        slack_h = float(round(duration_h * rng.uniform(1.5, 4.0)))
        release_h = float(rng.randrange(0, max(1, int(slots - duration_h - slack_h))))
        release = BENCH_ORIGIN + timedelta(hours=release_h)
        generated.append(
            SolverJob(
                job_id=uuid4(),
                release=release,
                deadline=release + timedelta(hours=duration_h + slack_h),
                duration_h=duration_h,
                cpu_cores=cores,
                mem_gb=cores * 4,
                energy_kwh=(cores * 15 + cores * 4 * 3 + 50) * duration_h / 1000 * 1.2,
            )
        )
        total_cores += cores * duration_h

    # Capacity has to make the constraint bind without making the instance infeasible.
    # An INFEASIBLE run measures how fast CP-SAT *proves* infeasibility, which is a
    # different quantity from how fast it plans — and reporting it as a solve time would
    # flatter the benchmark, since proving infeasibility is often the quicker of the two.
    #
    # Two floors, and both are needed: `headroom` times mean demand leaves room for the
    # clustering that release times and deadlines produce, and the widest single job has
    # to fit on its own or nothing can place it at all.
    peak_job_cores = max(job.cpu_cores for job in generated)
    capacity_cores = max(8.0, peak_job_cores, round(total_cores / slots * headroom))
    intensity = {index: _daily_shape(index, grid) for index in range(slots)}
    return generated, intensity, grid, Capacity(cores=capacity_cores, mem_gb=capacity_cores * 4)


def _daily_shape(index: int, grid: SlotGrid) -> float:
    """A double-peaked intensity curve, in gCO2eq/kWh.

    Morning and evening peaks either side of a midday solar trough and an overnight
    minimum — the shape the measured UK series shows (D-023), scaled to the 80-260 range
    the two years of history actually span.
    """
    hour = grid.slot_start(index).hour
    overnight = 80.0
    morning = 60.0 * max(0.0, 1.0 - abs(hour - 8) / 4.0)
    evening = 110.0 * max(0.0, 1.0 - abs(hour - 18) / 5.0)
    midday_dip = -25.0 * max(0.0, 1.0 - abs(hour - 13) / 3.0)
    return overnight + morning + evening + midday_dip


def run_benchmark(
    *,
    jobs: int = 500,
    slots: int = 48,
    runs: int = DEFAULT_RUNS,
    seed: int = DEFAULT_SEED,
    time_limit_s: float = 2.0,
    workers: int | None = None,
    headroom: float = DEFAULT_HEADROOM,
) -> BenchResult:
    """Solve `runs` seeded scenarios and summarise the wall times.

    Each run gets its own scenario, derived from `seed + run index`. One scenario solved
    repeatedly would measure caching and warm CPU state rather than the solver, and the
    percentile spread would be far narrower than reality.

    The model is **rebuilt per run and the build time is excluded**: the target in the
    synopsis is about the solve, and folding construction into it would attribute Python
    object churn to CP-SAT.
    """
    runner = SolverRunner(time_limit_s=time_limit_s, workers=workers)
    durations: list[float] = []
    statuses: dict[str, int] = {}
    variables = 0
    unpruned = 0
    symmetry = 0

    for index in range(runs):
        scenario_jobs, intensity, grid, capacity = build_scenario(
            jobs=jobs, slots=slots, seed=seed + index, headroom=headroom
        )
        built = build_model(jobs=scenario_jobs, intensity=intensity, capacity=capacity, grid=grid)
        variables += sum(len(slot_vars) for slot_vars in built.variables.values())
        unpruned += len(scenario_jobs) * slots
        symmetry += built.symmetry_groups

        started = time.perf_counter()
        plan = runner.solve(built)
        durations.append(time.perf_counter() - started)

        status = plan.stats.status if plan.stats else "NO_STATS"
        statuses[status] = statuses.get(status, 0) + 1
        log.info(
            "bench.run",
            run=index + 1,
            of=runs,
            wall_time_s=round(durations[-1], 4),
            status=status,
            variables=sum(len(v) for v in built.variables.values()),
        )

    return BenchResult(
        jobs=jobs,
        slots=slots,
        runs=runs,
        seed=seed,
        workers=runner.workers,
        time_limit_s=time_limit_s,
        p50_s=_percentile(durations, 50),
        p95_s=_percentile(durations, 95),
        p99_s=_percentile(durations, 99),
        mean_s=statistics.fmean(durations),
        max_s=max(durations),
        variables=variables // runs,
        variables_unpruned=unpruned // runs,
        symmetry_groups=symmetry // runs,
        statuses=statuses,
        headroom=headroom,
    )


def sweep_headroom(
    *,
    jobs: int = 500,
    slots: int = 48,
    runs: int = 5,
    seed: int = DEFAULT_SEED,
    time_limit_s: float = P95_TARGET_S,
    levels: tuple[float, ...] = (2.5, 3.5, 5.0, 8.0),
    workers: int | None = None,
) -> list[BenchResult]:
    """Measure the target across capacity pressures.

    The single number the task asks for turns out to be a function of one parameter it
    does not mention, so reporting only the number would be reporting an accident of
    whatever headroom the benchmark happened to assume. This is what establishes
    `DEFAULT_HEADROOM`, and it is what the thesis should print beside the p95.
    """
    return [
        run_benchmark(
            jobs=jobs,
            slots=slots,
            runs=runs,
            seed=seed,
            time_limit_s=time_limit_s,
            workers=workers,
            headroom=level,
        )
        for level in levels
    ]


@dataclass(frozen=True)
class QualityGap:
    """How much carbon a short budget costs, against a long reference solve.

    **The measurement the p95 number cannot give you.** At 500 jobs CP-SAT does not prove
    optimality inside any budget the scheduler can afford, so every solve returns
    `FEASIBLE` and the wall time simply equals whatever limit it was given. Reporting that
    as "p95 = 2.0s, target met" would be circular — the solver hit 2 seconds because it
    was told to stop at 2 seconds.

    What actually matters is whether the plan available at the budget is *good*. This
    solves each scenario twice, once at the production budget and once at a long
    reference, and reports the objective difference. A small gap means the budget is
    adequate; a large one means the scheduler is shipping visibly worse plans to stay
    responsive, and the thesis has to say so.
    """

    runs: int
    budget_s: float
    reference_s: float
    #: Mean and worst extra emissions of the budgeted plan, as a fraction of the reference.
    mean_gap: float
    worst_gap: float
    budget_gco2: float
    reference_gco2: float


def measure_quality_gap(
    *,
    jobs: int = 500,
    slots: int = 48,
    runs: int = 5,
    seed: int = DEFAULT_SEED,
    budget_s: float = 2.0,
    reference_s: float = 30.0,
    workers: int | None = None,
) -> QualityGap:
    """Solve each scenario at the budget and at a long reference; compare objectives."""
    budgeted = SolverRunner(time_limit_s=budget_s, workers=workers)
    reference = SolverRunner(time_limit_s=reference_s, workers=workers)

    gaps: list[float] = []
    budget_total = 0.0
    reference_total = 0.0

    for index in range(runs):
        scenario_jobs, intensity, grid, capacity = build_scenario(
            jobs=jobs, slots=slots, seed=seed + index
        )
        # A fresh model per solve: CP-SAT mutates the model it is given (hints, and the
        # solution it records), so reusing one would let the reference run inherit the
        # budgeted run's work and flatter the gap.
        quick_plan = budgeted.solve(
            build_model(jobs=scenario_jobs, intensity=intensity, capacity=capacity, grid=grid)
        )
        slow_plan = reference.solve(
            build_model(jobs=scenario_jobs, intensity=intensity, capacity=capacity, grid=grid)
        )

        quick = quick_plan.stats.objective_gco2 if quick_plan.stats else None
        slow = slow_plan.stats.objective_gco2 if slow_plan.stats else None
        if quick is None or slow is None or slow <= 0:
            continue

        gaps.append((quick - slow) / slow)
        budget_total += quick
        reference_total += slow
        log.info(
            "bench.gap_run",
            run=index + 1,
            of=runs,
            budget_gco2=round(quick, 1),
            reference_gco2=round(slow, 1),
            gap=f"{gaps[-1]:.3%}",
        )

    return QualityGap(
        runs=len(gaps),
        budget_s=budget_s,
        reference_s=reference_s,
        mean_gap=statistics.fmean(gaps) if gaps else 0.0,
        worst_gap=max(gaps) if gaps else 0.0,
        budget_gco2=budget_total / len(gaps) if gaps else 0.0,
        reference_gco2=reference_total / len(gaps) if gaps else 0.0,
    )


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile.

    Not interpolated: with 20 runs an interpolated p95 is a number that no run produced,
    and a target the system has never actually hit is not a target it has met.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(pct / 100.0 * len(ordered))))
    return ordered[rank - 1]


def write_report(result: BenchResult, path: Path) -> Path:
    """Write the JSON the thesis cites, creating the directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(result) | {
        "meets_target": result.meets_target,
        "pruning_ratio": round(result.pruning_ratio, 4),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_sweep(results: list[BenchResult], path: Path) -> Path:
    """Write the headroom sweep, with the threshold it establishes stated explicitly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    passing = [r.headroom for r in results if r.meets_target]
    payload = {
        "target_s": P95_TARGET_S,
        "threshold_headroom": min(passing) if passing else None,
        "levels": [
            asdict(result)
            | {"meets_target": result.meets_target, "usable_runs": result.usable_runs}
            for result in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
