"""Solver runner (T3.4, ARCHITECTURE §6 and §11).

Wraps a `BuiltModel` in a time limit, a worker count, a warm start, and — the part that
matters — an explicit answer for every CP-SAT status.

**This function never returns "no plan".** Not because a plan always exists, but because
"no plan" is not an outcome anything downstream can act on. A tick that fails must leave
the system in a state the Deadline Safety Guard can still govern, and the guard governs
`latest_safe_start`, which is set at admission and does not depend on the solver having
succeeded (ARCHITECTURE §7). So a failed solve degrades the *carbon* result and leaves the
*deadline* guarantee untouched — which is the whole reason the guard is a separate
component.

`INFEASIBLE` is treated as a bug or a capacity crisis, never as a routine outcome. Every
job in the model survived admission and pruning, so each one individually fits somewhere;
infeasibility means capacity cannot hold them together, or the formulation is wrong.
Logging it at ERROR is deliberate: a scheduler quietly falling back to the previous plan
every tick would look healthy while placing nothing new.

**Determinism is fixed by seed, not left to the worker count.** The thesis reports plans,
and `num_search_workers > 1` makes CP-SAT's choice among equal-cost optima depend on
thread timing. A fixed `random_seed` does not make a parallel search fully reproducible,
but it removes the largest source of run-to-run drift, and T3.8's benchmark records the
worker count alongside its timings so the two are never compared across configurations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from ortools.sat.python import cp_model

from cas.core.logging import get_logger
from cas.core.metrics import SOLVER_DURATION, SOLVER_RUNS
from cas.schedule.solver import BuiltModel

log = get_logger(__name__)

#: CP-SAT's seed. Any fixed value would do; what matters is that it is fixed and recorded.
RANDOM_SEED = 20260806

#: Statuses that carry a usable assignment. `FEASIBLE` is a timeout that found something,
#: which is a good plan that is merely unproven — exactly what a 5-second budget is for.
USABLE = frozenset({cp_model.OPTIMAL, cp_model.FEASIBLE})


@dataclass(frozen=True)
class SolveStats:
    """What happened, honestly. Feeds the metrics, the audit trail, and T3.8."""

    status: str
    wall_time_s: float
    #: Total forecast emissions of the plan, in gCO2eq. None when no assignment was found.
    objective_gco2: float | None
    branches: int
    conflicts: int
    jobs: int
    variables: int
    #: True when this plan came from a previous tick rather than from this solve.
    fell_back: bool = False

    @property
    def usable(self) -> bool:
        return self.objective_gco2 is not None or self.fell_back


@dataclass(frozen=True)
class Plan:
    """A placement per job, keyed by slot **start time** rather than slot index.

    Timestamps on purpose: the grid origin moves every tick, so an index means something
    different five minutes later. A warm start that reused stale indices would hint the
    solver towards the wrong slots and be worse than no hint at all.
    """

    placements: dict[UUID, datetime] = field(default_factory=dict)
    #: Jobs the model could not place. Still queued, still the guard's responsibility.
    unplaceable: tuple[UUID, ...] = ()
    stats: SolveStats | None = None

    def slot_for(self, job_id: UUID) -> datetime | None:
        return self.placements.get(job_id)


class SolverRunner:
    """Solves a built model within a budget, and always yields something usable."""

    def __init__(self, *, time_limit_s: float, workers: int | None = None) -> None:
        if time_limit_s <= 0:
            raise ValueError(f"time_limit_s must be positive, got {time_limit_s}")
        self._time_limit_s = time_limit_s
        self._workers = workers if workers is not None else _default_workers()

    @property
    def workers(self) -> int:
        """Exposed because T3.8 records it alongside every timing.

        A benchmark that does not state its worker count is not comparable with another
        one, and the p95 target is meaningless without it.
        """
        return self._workers

    def solve(self, built: BuiltModel, *, previous: Plan | None = None) -> Plan:
        """Solve `built`, warm-started from `previous` where the two overlap."""
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self._time_limit_s
        solver.parameters.num_search_workers = self._workers
        solver.parameters.random_seed = RANDOM_SEED

        hinted = _add_warm_start(built, previous)
        status = solver.solve(built.model)
        status_name = solver.status_name(status)

        SOLVER_DURATION.observe(solver.wall_time)
        SOLVER_RUNS.labels(status=status_name).inc()

        if status in USABLE:
            return self._plan_from(built, solver, status_name, hinted=hinted)

        return self._fallback(built, solver, status_name, previous)

    def _plan_from(
        self,
        built: BuiltModel,
        solver: cp_model.CpSolver,
        status_name: str,
        *,
        hinted: int,
    ) -> Plan:
        placements = {
            job_id: built.grid.slot_start(index)
            for job_id, slots in built.variables.items()
            for index, var in slots.items()
            if solver.value(var)
        }
        # Back out of the integer scaling: every reported number is in gCO2eq.
        objective_gco2 = solver.objective_value / built.scale
        stats = SolveStats(
            status=status_name,
            wall_time_s=solver.wall_time,
            objective_gco2=objective_gco2,
            branches=solver.num_branches,
            conflicts=solver.num_conflicts,
            jobs=len(built.variables),
            variables=sum(len(slots) for slots in built.variables.values()),
        )
        log.info(
            "solver.solved",
            status=status_name,
            wall_time_s=round(solver.wall_time, 4),
            objective_gco2=round(objective_gco2, 3),
            jobs=stats.jobs,
            variables=stats.variables,
            hinted=hinted,
            unplaceable=len(built.unplaceable),
        )
        return Plan(placements=placements, unplaceable=built.unplaceable, stats=stats)

    def _fallback(
        self,
        built: BuiltModel,
        solver: cp_model.CpSolver,
        status_name: str,
        previous: Plan | None,
    ) -> Plan:
        """No assignment this tick. Carry forward what still applies.

        The previous plan is filtered to jobs the model still knows about — a stale
        placement for a job that has since been dispatched or rejected would put a
        finished job back in the schedule.

        An empty result here is a legitimate answer, not a failure to return one: nothing
        is scheduled, every job stays queued, and the guard dispatches each as its bound
        arrives. Carbon-blind, deadline-safe.
        """
        carried = {
            job_id: slot
            for job_id, slot in (previous.placements if previous else {}).items()
            if job_id in built.variables
        }
        stats = SolveStats(
            status=status_name,
            wall_time_s=solver.wall_time,
            objective_gco2=None,
            branches=solver.num_branches,
            conflicts=solver.num_conflicts,
            jobs=len(built.variables),
            variables=sum(len(slots) for slots in built.variables.values()),
            fell_back=True,
        )
        log.error(
            "solver.no_assignment",
            status=status_name,
            wall_time_s=round(solver.wall_time, 4),
            jobs=stats.jobs,
            carried_forward=len(carried),
            action=(
                "fell back to the last known good plan; the Deadline Safety Guard still "
                "governs dispatch and no deadline is at risk from this"
            ),
            note=(
                "INFEASIBLE means capacity cannot hold jobs that each fit individually, "
                "or the formulation is wrong. It is not a routine outcome."
                if status_name == "INFEASIBLE"
                else "UNKNOWN means the time limit expired before any solution was found."
            ),
        )
        return Plan(placements=carried, unplaceable=built.unplaceable, stats=stats)


def _add_warm_start(built: BuiltModel, previous: Plan | None) -> int:
    """Hint the solver towards the previous plan. Returns how many hints were usable.

    Only for jobs still in the model whose old slot is still offered. A hint pointing at a
    slot that pruning has since removed is not merely useless — CP-SAT would spend search
    effort discovering it is invalid.
    """
    if previous is None or not previous.placements:
        return 0

    hinted = 0
    for job_id, slot_start in previous.placements.items():
        slots = built.variables.get(job_id)
        if slots is None:
            continue
        index = built.grid.slot_index(slot_start)
        if index is None or index not in slots:
            continue
        built.model.add_hint(slots[index], 1)
        hinted += 1
    return hinted


def _default_workers() -> int:
    """`cpu_count - 1`, leaving a core for everything else in the process.

    The scheduler shares its process with the API and the collector; handing every core to
    CP-SAT would make a 5-second solve stall the health endpoint that is meant to notice
    it.
    """
    return max(1, (os.cpu_count() or 2) - 1)
