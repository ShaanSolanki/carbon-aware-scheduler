"""Multi-region placement (T4.1, ARCHITECTURE §6).

Extends the Phase 3 formulation from "which slot" to "which slot, in which region". A job
may run at home, or — if its owner has said so — somewhere the grid is cleaner, provided
the move pays for itself.

**This is a separate module, and `build_model` in `solver.py` is untouched.** The task
requires that turning `MULTI_REGION_ENABLED` off leaves Phase 3's proven behaviour
bit-identical. Achieving that by adding a degenerate region dimension to the existing
builder would make it true only as long as nobody perturbs CP-SAT's variable ordering —
and among equal-cost optima, a different ordering picks a different plan. Routing to a
different function instead makes the flag-off path *the same code*, so the guarantee holds
by construction rather than by a test that happens to pass.

**Relocation is opt-in per job.** `region_flexible` defaults to False, so a job only gets
non-home variables if its owner asked for them. Moving someone's data to another country
because the wind is blowing there is not a decision a scheduler gets to make on its own.

**Relocation must pay for itself.** The transfer costs both time and carbon
(`cas.schedule.transfer`), and both are in the model: time tightens the deadline
constraint, carbon is added to the objective. A scheduler that relocates whenever the
destination looks cleaner has assumed its own conclusion — so the losing direction is
tested as explicitly as the winning one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from ortools.sat.python import cp_model

from cas.core.logging import get_logger
from cas.schedule.slots import SlotGrid
from cas.schedule.solver import (
    RESOURCE_SCALE,
    SCALE,
    Capacity,
    SolverJob,
    assert_scale_is_adequate,
    slot_cost,
)
from cas.schedule.transfer import (
    DEFAULT_BANDWIDTH_GBPS,
    DEFAULT_KWH_PER_GB,
    transfer_gco2,
    transfer_hours,
)

log = get_logger(__name__)

#: A placement: which slot, in which region.
Placement = tuple[int, str]


@dataclass(frozen=True)
class RegionState:
    """One region the solver may place work in."""

    code: str
    capacity: Capacity
    #: Forecast intensity per slot index, in gCO2eq/kWh, for this region's grid.
    intensity: Mapping[int, float]
    #: Intensity right now at this region, used to price a transfer *out* of it.
    current_intensity: float


@dataclass(frozen=True)
class MultiRegionModel:
    """A CP-SAT model over `(job, slot, region)`, plus what is needed to read it back."""

    model: cp_model.CpModel
    grid: SlotGrid
    #: `job_id -> (slot index, region) -> BoolVar`.
    variables: dict[UUID, dict[Placement, cp_model.IntVar]]
    #: `job_id -> (slot index, region) -> total gCO2eq, run + transfer`. Unscaled.
    costs: dict[UUID, dict[Placement, float]]
    #: `job_id -> region -> transfer cost in gCO2eq`. Zero for the home region. Kept
    #: separate from `costs` so an audit row can show what the move itself cost, which is
    #: the number that justifies or kills the decision.
    transfer_costs: dict[UUID, dict[str, float]]
    unplaceable: tuple[UUID, ...]
    scale: int

    def home_region(self, job_id: UUID, jobs: list[SolverJob]) -> str:
        for job in jobs:
            if job.job_id == job_id:
                return job.home_region
        raise KeyError(job_id)


def build_multi_region_model(
    *,
    jobs: list[SolverJob],
    regions: Mapping[str, RegionState],
    grid: SlotGrid,
    kwh_per_gb: float = DEFAULT_KWH_PER_GB,
    bandwidth_gbps: float = DEFAULT_BANDWIDTH_GBPS,
    scale: int = SCALE,
) -> MultiRegionModel:
    """Build the `(job, slot, region)` placement model.

    A job gets variables in its home region always, and in every other region only if
    `region_flexible` is set. Pruning is per region, because the transfer time changes
    which slots are reachable — a job that fits at home may not fit abroad once the move
    is paid for, and that difference is exactly what the model exists to weigh.
    """
    if scale < 1:
        raise ValueError(f"scale must be positive, got {scale}")
    if not regions:
        raise ValueError("at least one region is required")

    model = cp_model.CpModel()
    variables: dict[UUID, dict[Placement, cp_model.IntVar]] = {}
    costs: dict[UUID, dict[Placement, float]] = {}
    transfers: dict[UUID, dict[str, float]] = {}
    unplaceable: list[UUID] = []

    for job in jobs:
        if job.home_region not in regions:
            raise ValueError(
                f"job {job.job_id} has home_region {job.home_region!r}, which is not among "
                f"the configured regions {sorted(regions)}"
            )

        job_costs, job_transfers = _price_job(
            job,
            regions=regions,
            grid=grid,
            kwh_per_gb=kwh_per_gb,
            bandwidth_gbps=bandwidth_gbps,
        )
        if not job_costs:
            unplaceable.append(job.job_id)
            continue

        costs[job.job_id] = job_costs
        transfers[job.job_id] = job_transfers
        variables[job.job_id] = {
            placement: model.new_bool_var(f"x_{job.job_id}_{placement[0]}_{placement[1]}")
            for placement in job_costs
        }

    if unplaceable:
        log.warning(
            "solver.multiregion_jobs_unplaceable",
            count=len(unplaceable),
            job_ids=[str(job_id) for job_id in unplaceable[:10]],
            action="left queued for the Deadline Safety Guard",
        )

    for slots in variables.values():
        model.add_exactly_one(slots.values())

    _add_capacity(model, jobs, variables, grid=grid, regions=regions, bandwidth_gbps=bandwidth_gbps)

    assert_scale_is_adequate((job_costs.values() for job_costs in costs.values()), scale=scale)
    terms = [
        round(costs[job_id][placement] * scale) * var
        for job_id, slots in variables.items()
        for placement, var in slots.items()
    ]
    if terms:
        model.minimize(sum(terms))

    return MultiRegionModel(
        model=model,
        grid=grid,
        variables=variables,
        costs=costs,
        transfer_costs=transfers,
        unplaceable=tuple(unplaceable),
        scale=scale,
    )


def _price_job(
    job: SolverJob,
    *,
    regions: Mapping[str, RegionState],
    grid: SlotGrid,
    kwh_per_gb: float,
    bandwidth_gbps: float,
) -> tuple[dict[Placement, float], dict[str, float]]:
    """Every viable `(slot, region)` for one job, with its total cost."""
    home = regions[job.home_region]
    candidates: dict[Placement, float] = {}
    transfers: dict[str, float] = {}

    for code, region in regions.items():
        at_home = code == job.home_region
        if not at_home and not job.region_flexible:
            # Opt-in only. No variables at all, so the solver cannot reach a placement the
            # owner never authorised.
            continue

        move_gco2 = 0.0
        move_h = 0.0
        if not at_home:
            move_gco2 = transfer_gco2(
                input_data_gb=job.input_data_gb,
                # Priced at the *source*, now: the bytes leave from where they are, over
                # the grid that powers that link at the moment of the decision.
                source_intensity=home.current_intensity,
                kwh_per_gb=kwh_per_gb,
            )
            move_h = transfer_hours(input_data_gb=job.input_data_gb, bandwidth_gbps=bandwidth_gbps)
        transfers[code] = move_gco2

        # The job occupies the destination for the transfer *and* the compute. Charging
        # capacity for the transfer window too is a deliberate over-estimate: it is the
        # conservative direction, and the alternative — modelling the machine as free
        # while its input is still arriving — would let the cluster be oversubscribed by
        # exactly the transfer time.
        effective_h = move_h + job.duration_h

        for index in grid.feasible_slots(
            release=job.release, deadline=job.deadline, duration_h=effective_h
        ):
            run_gco2 = slot_cost(
                _with_duration(job, effective_h),
                grid=grid,
                start_index=index,
                intensity=region.intensity,
            )
            if run_gco2 is None:
                continue
            candidates[(index, code)] = run_gco2 + move_gco2

    return candidates, transfers


def _with_duration(job: SolverJob, duration_h: float) -> SolverJob:
    """A copy of `job` whose duration includes the transfer window."""
    return SolverJob(
        job_id=job.job_id,
        release=job.release,
        deadline=job.deadline,
        duration_h=duration_h,
        cpu_cores=job.cpu_cores,
        mem_gb=job.mem_gb,
        energy_kwh=job.energy_kwh,
        home_region=job.home_region,
        region_flexible=job.region_flexible,
        input_data_gb=job.input_data_gb,
    )


def _add_capacity(
    model: cp_model.CpModel,
    jobs: list[SolverJob],
    variables: dict[UUID, dict[Placement, cp_model.IntVar]],
    *,
    grid: SlotGrid,
    regions: Mapping[str, RegionState],
    bandwidth_gbps: float,
) -> None:
    """Capacity per `(slot, region)`.

    Each region has its own cluster, so the constraint is per region — a job placed abroad
    consumes nothing at home. Getting this wrong in the other direction (one global
    capacity pool) would let the solver relocate work to escape a capacity limit that
    still applies, which looks like a carbon win and is a scheduling error.
    """
    by_id = {job.job_id: job for job in jobs}
    core_terms: dict[Placement, list[tuple[int, cp_model.IntVar]]] = {}
    mem_terms: dict[Placement, list[tuple[int, cp_model.IntVar]]] = {}

    for job_id, slots in variables.items():
        job = by_id[job_id]
        job_cores = round(job.cpu_cores * RESOURCE_SCALE)
        job_mem = round(job.mem_gb * RESOURCE_SCALE)
        for (start_index, code), var in slots.items():
            move_h = (
                0.0
                if code == job.home_region
                else transfer_hours(input_data_gb=job.input_data_gb, bandwidth_gbps=bandwidth_gbps)
            )
            for occupied in grid.occupied_slots(start_index, move_h + job.duration_h):
                core_terms.setdefault((occupied, code), []).append((job_cores, var))
                mem_terms.setdefault((occupied, code), []).append((job_mem, var))

    for (index, code), terms in core_terms.items():
        cap = round(regions[code].capacity.cores * RESOURCE_SCALE)
        model.add(sum(weight * var for weight, var in terms) <= cap).with_name(
            f"cores_{code}_slot_{index}"
        )
    for (index, code), terms in mem_terms.items():
        cap = round(regions[code].capacity.mem_gb * RESOURCE_SCALE)
        model.add(sum(weight * var for weight, var in terms) <= cap).with_name(
            f"mem_{code}_slot_{index}"
        )
