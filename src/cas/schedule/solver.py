"""CP-SAT scheduling formulation (T3.3, ARCHITECTURE §6).

Places every queued job in a slot so that total forecast emissions are minimised, subject
to each job's own window and to cluster capacity in every slot.

Three things about this model are load-bearing, and the rest is bookkeeping.

**Pruning happens before a single variable exists.** `feasible_slots` reduces the
candidate set per job to the slots where it can start *and* finish in time, and only those
get a `BoolVar`. Creating variables for infeasible slots is the single biggest waste in a
naive formulation and the main reason such formulations miss a 2-second target. It is also
a correctness boundary rather than an optimisation: a slot that survives pruning is one
the solver may legitimately choose, so an infeasible slot slipping through becomes a
missed deadline the optimiser selected on purpose.

**Capacity is charged over occupancy, not over start slots.** A 90-minute job started at
14:00 is using the cluster at 15:00 too. Constraining only the slot it starts in would
let two such jobs share one slot's capacity while both actually run in the second hour —
a plan that passes every check and oversubscribes the cluster.

**CP-SAT is integer-only, so every quantity is scaled explicitly** and the rounding error
is asserted to be far below the differences being optimised. Silent truncation would make
the solver indifferent between slots it should be able to rank, and the resulting plan
would look deliberate.

**Deviation from the task spec, recorded as D-029.** The spec gives the objective as
`x[j][s] * energy_kwh[j] * forecast[s]` — the whole of a job's energy charged at the
intensity of the slot it *starts* in. For a job spanning several slots that is not what it
emits, and more importantly it is not what `cas.schedule.energy.integrate_emissions`
reports afterwards. A solver optimising a different quantity from the one the results
chapter measures would produce plans that are optimal for a number nobody publishes. The
cost here integrates over the slots the job occupies instead. It remains a constant per
`(job, slot)` pair, computed before the model is built, so the formulation stays linear
and costs the solver nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from ortools.sat.python import cp_model

from cas.core.errors import SolverError
from cas.core.logging import get_logger
from cas.schedule.slots import SlotGrid

log = get_logger(__name__)

#: Objective scaling. Costs are gCO2eq, typically tens to hundreds per job, so a factor of
#: 1000 keeps three decimal places — far finer than the forecast that produced them.
SCALE = 1000

#: Resource scaling. Cores and memory are floats in the API (0.5 cores is a legitimate
#: request) and CP-SAT needs integers. 100 gives hundredth-of-a-core granularity, which is
#: finer than any scheduler or any cluster actually distinguishes.
RESOURCE_SCALE = 100

#: The rounding error introduced by `SCALE` must stay below this fraction of the smallest
#: cost difference the solver is being asked to resolve. At 1% the solver cannot be pushed
#: into the wrong choice by rounding alone, with two orders of magnitude to spare.
MAX_ROUNDING_SHARE = 0.01


@dataclass(frozen=True)
class SolverJob:
    """One job as the solver sees it. Deliberately flat and free of ORM types.

    Built from a `JobRow` by the runner (T3.4) so that the formulation can be exercised
    from a literal list in a test, which is what makes a hand-computed optimum checkable.
    """

    job_id: UUID
    release: datetime
    deadline: datetime
    duration_h: float
    cpu_cores: float
    mem_gb: float
    energy_kwh: float


@dataclass(frozen=True)
class Capacity:
    """Total cluster capacity, the same figure admission checks against."""

    cores: float
    mem_gb: float


@dataclass(frozen=True)
class BuiltModel:
    """A CP-SAT model plus everything needed to read a solution back out.

    The unscaled `costs` are kept alongside the model because the objective value CP-SAT
    reports is in scaled integers, and every number that reaches a log line, an audit row
    or a results table has to be in gCO2eq.
    """

    model: cp_model.CpModel
    grid: SlotGrid
    #: `job_id -> slot index -> the BoolVar meaning "this job starts here"`.
    variables: dict[UUID, dict[int, cp_model.IntVar]]
    #: `job_id -> slot index -> forecast emissions in gCO2eq`. Unscaled.
    costs: dict[UUID, dict[int, float]]
    #: The forecast the model was built from, kept so an audit row can record the
    #: intensity a placement was chosen against. Without it the stored reasoning says what
    #: was chosen but not what made it the cheaper option.
    intensity: Mapping[int, float]
    #: Jobs with no feasible slot in this horizon. **Not an error and not dropped work** —
    #: they stay queued and the Safety Guard governs them (ARCHITECTURE §7).
    unplaceable: tuple[UUID, ...]
    scale: int

    @property
    def placeable(self) -> tuple[UUID, ...]:
        return tuple(self.variables)


def slot_cost(
    job: SolverJob, *, grid: SlotGrid, start_index: int, intensity: Mapping[int, float]
) -> float | None:
    """Forecast emissions, in gCO2eq, of running `job` from `start_index`.

    Energy is spread evenly across the slots the job occupies and each share is charged at
    that slot's forecast intensity — the same shape as `energy.integrate_emissions`, at
    slot resolution rather than half-hourly. Returns None when any occupied slot has no
    forecast, because a cost computed over a partial window would understate exactly the
    slots we know least about.
    """
    occupied = grid.occupied_slots(start_index, job.duration_h)
    if not occupied:
        return None

    share = 1.0 / len(occupied)
    total = 0.0
    for index in occupied:
        value = intensity.get(index)
        if value is None:
            return None
        total += job.energy_kwh * share * value
    return total


def build_model(
    *,
    jobs: list[SolverJob],
    intensity: Mapping[int, float],
    capacity: Capacity,
    grid: SlotGrid,
    scale: int = SCALE,
) -> BuiltModel:
    """Build the placement model. Does not solve it — that is T3.4's job.

    Split so the formulation can be inspected and asserted on without a time limit, a
    status code, or a warm start in the way.
    """
    if scale < 1:
        raise ValueError(f"scale must be positive, got {scale}")

    model = cp_model.CpModel()
    variables: dict[UUID, dict[int, cp_model.IntVar]] = {}
    costs: dict[UUID, dict[int, float]] = {}
    unplaceable: list[UUID] = []

    for job in jobs:
        candidates = grid.feasible_slots(
            release=job.release, deadline=job.deadline, duration_h=job.duration_h
        )
        job_costs = {
            index: cost
            for index in candidates
            if (cost := slot_cost(job, grid=grid, start_index=index, intensity=intensity))
            is not None
        }
        if not job_costs:
            unplaceable.append(job.job_id)
            continue

        costs[job.job_id] = job_costs
        variables[job.job_id] = {
            index: model.new_bool_var(f"x_{job.job_id}_{index}") for index in job_costs
        }

    if unplaceable:
        # Reported rather than raised. A job with no feasible slot in this horizon is
        # still the scheduler's responsibility; dropping it here is how it would silently
        # miss its deadline while the plan looked complete.
        log.warning(
            "solver.jobs_unplaceable",
            count=len(unplaceable),
            job_ids=[str(job_id) for job_id in unplaceable[:10]],
            reason="no feasible slot with a forecast in this horizon",
            action="left queued for the Deadline Safety Guard",
        )

    _add_exactly_one(model, variables)
    _add_capacity(model, jobs, variables, grid=grid, capacity=capacity)
    _add_objective(model, costs, variables, scale=scale)

    return BuiltModel(
        model=model,
        grid=grid,
        variables=variables,
        costs=costs,
        intensity=intensity,
        unplaceable=tuple(unplaceable),
        scale=scale,
    )


def _add_exactly_one(
    model: cp_model.CpModel, variables: dict[UUID, dict[int, cp_model.IntVar]]
) -> None:
    """Every placeable job starts in exactly one slot.

    `add_exactly_one` rather than `<= 1`: a job the solver is allowed to leave unplaced
    has an objective contribution of zero, so the cheapest plan is to schedule nothing.
    """
    for slots in variables.values():
        model.add_exactly_one(slots.values())


def _add_capacity(
    model: cp_model.CpModel,
    jobs: list[SolverJob],
    variables: dict[UUID, dict[int, cp_model.IntVar]],
    *,
    grid: SlotGrid,
    capacity: Capacity,
) -> None:
    """Cluster capacity in every slot, charged over occupancy.

    Built by inverting the occupancy relation once — for each `(job, start slot)` pair,
    which slots it consumes — rather than re-deriving it per slot. Same constraints,
    linear rather than quadratic in the number of slots.
    """
    cores_cap = round(capacity.cores * RESOURCE_SCALE)
    mem_cap = round(capacity.mem_gb * RESOURCE_SCALE)

    core_terms: dict[int, list[tuple[int, cp_model.IntVar]]] = {}
    mem_terms: dict[int, list[tuple[int, cp_model.IntVar]]] = {}

    for job in jobs:
        slots = variables.get(job.job_id)
        if slots is None:
            continue
        job_cores = round(job.cpu_cores * RESOURCE_SCALE)
        job_mem = round(job.mem_gb * RESOURCE_SCALE)
        for start_index, var in slots.items():
            for occupied in grid.occupied_slots(start_index, job.duration_h):
                core_terms.setdefault(occupied, []).append((job_cores, var))
                mem_terms.setdefault(occupied, []).append((job_mem, var))

    for index, terms in core_terms.items():
        model.add(sum(weight * var for weight, var in terms) <= cores_cap).with_name(
            f"cores_slot_{index}"
        )
    for index, terms in mem_terms.items():
        model.add(sum(weight * var for weight, var in terms) <= mem_cap).with_name(
            f"mem_slot_{index}"
        )


def _add_objective(
    model: cp_model.CpModel,
    costs: dict[UUID, dict[int, float]],
    variables: dict[UUID, dict[int, cp_model.IntVar]],
    *,
    scale: int,
) -> None:
    """Minimise total scaled forecast emissions, after checking the scale is adequate."""
    _assert_scale_is_adequate(costs, scale=scale)

    terms = [
        round(costs[job_id][index] * scale) * var
        for job_id, slots in variables.items()
        for index, var in slots.items()
    ]
    if terms:
        model.minimize(sum(terms))


def _assert_scale_is_adequate(costs: dict[UUID, dict[int, float]], *, scale: int) -> None:
    """Refuse to build a model whose rounding can outweigh what it is choosing between.

    Each term rounds by at most half a scaled unit, so a plan of `n` jobs carries at most
    `n / (2 * scale)` gCO2eq of error. If that approaches the smallest real difference
    between two slots for any job, the solver's choice is being made by rounding rather
    than by carbon — and the resulting plan would look every bit as deliberate as a good
    one.

    A job whose slots all cost the same contributes no spread and is skipped: that is a
    flat forecast, where every placement genuinely is equally good, not a precision
    problem.
    """
    spreads = [
        max(job_costs.values()) - min(job_costs.values())
        for job_costs in costs.values()
        if len(job_costs) > 1
    ]
    meaningful = [spread for spread in spreads if spread > 0]
    if not meaningful:
        return

    worst_error = len(costs) / (2.0 * scale)
    smallest_spread = min(meaningful)
    if worst_error > MAX_ROUNDING_SHARE * smallest_spread:
        raise SolverError(
            f"objective scale {scale} is too coarse: rounding {len(costs)} terms can shift "
            f"the objective by up to {worst_error:.4g} gCO2eq, against a smallest "
            f"per-job spread of {smallest_spread:.4g} gCO2eq. The plan would be chosen by "
            "rounding rather than by carbon. Raise SCALE.",
            scale=scale,
            worst_rounding_gco2=worst_error,
            smallest_spread_gco2=smallest_spread,
            jobs=len(costs),
        )


def intensity_by_slot(grid: SlotGrid, points: Mapping[datetime, float]) -> dict[int, float]:
    """Map forecast timestamps onto slot indices.

    A slot takes the mean of every forecast point that falls inside it, so an hourly grid
    fed half-hourly points gets both. Points outside the grid are ignored rather than
    clamped — a forecast reaching past the horizon is normal, and folding it into the last
    slot would corrupt exactly the slot the longest-deferred jobs compete for.
    """
    buckets: dict[int, list[float]] = {}
    for ts, value in points.items():
        index = grid.slot_index(ts)
        if index is None:
            continue
        buckets.setdefault(index, []).append(value)
    return {index: sum(values) / len(values) for index, values in buckets.items()}
