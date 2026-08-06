"""CP-SAT formulation (T3.3).

The DoD asks for two exact assertions, and both are here: a 20-job scenario whose optimum
is computed by hand rather than read off a run, and a capacity-tight scenario where no
slot may exceed capacity. "Exact" is the point — an approximate assertion on an optimiser
passes for a solver that is merely in the neighbourhood, which is the same solver that
quietly puts a job in the wrong window.

Scenarios are built from literal lists, never from the database, so the expected answer
can be reasoned about on paper.
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from ortools.sat.python import cp_model

from cas.core.errors import SolverError
from cas.schedule.slots import SlotGrid
from cas.schedule.solver import (
    RESOURCE_SCALE,
    SCALE,
    BuiltModel,
    Capacity,
    SolverJob,
    build_model,
    intensity_by_slot,
    slot_cost,
)

ORIGIN = datetime(2026, 7, 1, tzinfo=UTC)
ROOMY = Capacity(cores=64, mem_gb=256)


def at(hours: float) -> datetime:
    return ORIGIN + timedelta(hours=hours)


def job(
    *,
    release: datetime = ORIGIN,
    deadline: datetime,
    duration_h: float = 1.0,
    cpu_cores: float = 1.0,
    mem_gb: float = 1.0,
    energy_kwh: float = 1.0,
) -> SolverJob:
    return SolverJob(
        job_id=uuid4(),
        release=release,
        deadline=deadline,
        duration_h=duration_h,
        cpu_cores=cpu_cores,
        mem_gb=mem_gb,
        energy_kwh=energy_kwh,
    )


def solve(built: BuiltModel) -> tuple[cp_model.CpSolver, int]:
    """Solve to proven optimality.

    No time limit and a single worker: these tests assert on *the* optimum, so a run that
    stopped early would be asserting on whatever the search happened to reach. One worker
    also makes the result reproducible, which matters when the assertion is exact.
    """
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(built.model)
    assert status == cp_model.OPTIMAL, solver.status_name(status)
    return solver, status


def placements(solver: cp_model.CpSolver, built: BuiltModel) -> dict[UUID, int]:
    return {
        job_id: index
        for job_id, slots in built.variables.items()
        for index, var in slots.items()
        if solver.value(var)
    }


class TestKnownOptimum:
    """The DoD's first assertion: 20 jobs, a hand-computed optimum, solved exactly."""

    @staticmethod
    def _scenario() -> tuple[list[SolverJob], dict[int, float], SlotGrid, Capacity]:
        """20 identical 1-hour jobs, 24 slots, 4 cores of capacity.

        Intensity rises 10 gCO2eq/kWh per slot from 100, so the slots are strictly
        ordered by cost and there is exactly one optimal *set* of slots. Capacity of 4
        cores against 1-core jobs allows 4 jobs per slot, so 20 jobs need 5 slots.

        The cheapest 5 slots are 0..4 at 100, 110, 120, 130, 140. Each job carries 1 kWh,
        so the optimum is:

            4 * (100 + 110 + 120 + 130 + 140) = 4 * 600 = 2400 gCO2eq
        """
        grid = SlotGrid(origin=ORIGIN, count=24)
        intensity = {index: 100.0 + 10.0 * index for index in range(24)}
        jobs = [job(deadline=at(24)) for _ in range(20)]
        return jobs, intensity, grid, Capacity(cores=4, mem_gb=64)

    def test_the_objective_equals_the_hand_computed_optimum(self):
        jobs, intensity, grid, capacity = self._scenario()
        built = build_model(jobs=jobs, intensity=intensity, capacity=capacity, grid=grid)

        solver, _ = solve(built)

        # Exact, not approximate. The objective is in scaled integers.
        assert solver.objective_value == 2400.0 * SCALE

    def test_the_plan_uses_exactly_the_five_cheapest_slots(self):
        jobs, intensity, grid, capacity = self._scenario()
        built = build_model(jobs=jobs, intensity=intensity, capacity=capacity, grid=grid)

        solver, _ = solve(built)
        chosen = placements(solver, built)

        assert sorted(chosen.values()) == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4

    def test_every_job_is_placed_exactly_once(self):
        """`add_exactly_one`, not `<= 1`.

        An unplaced job contributes zero to the objective, so a model that merely permits
        placement has an optimum of scheduling nothing at all — and it would report a
        beautiful carbon figure while doing no work.
        """
        jobs, intensity, grid, capacity = self._scenario()
        built = build_model(jobs=jobs, intensity=intensity, capacity=capacity, grid=grid)

        solver, _ = solve(built)

        assert len(placements(solver, built)) == 20
        assert built.unplaceable == ()

    def test_a_deferrable_job_moves_to_the_cheap_window(self):
        """The behaviour the whole project claims, in its smallest form."""
        grid = SlotGrid(origin=ORIGIN, count=6)
        intensity = {0: 300.0, 1: 300.0, 2: 300.0, 3: 100.0, 4: 300.0, 5: 300.0}
        single = job(deadline=at(6))
        built = build_model(jobs=[single], intensity=intensity, capacity=ROOMY, grid=grid)

        solver, _ = solve(built)

        assert placements(solver, built)[single.job_id] == 3
        assert solver.objective_value == 100.0 * SCALE

    def test_a_tight_deadline_beats_a_cheap_slot(self):
        """Carbon never overrides a deadline, even inside the optimiser.

        The cheap slot at index 3 is unreachable for a job due at 02:00, so pruning
        removes it before the objective ever sees it.
        """
        grid = SlotGrid(origin=ORIGIN, count=6)
        intensity = {0: 300.0, 1: 200.0, 2: 100.0, 3: 10.0, 4: 10.0, 5: 10.0}
        urgent = job(deadline=at(2))
        built = build_model(jobs=[urgent], intensity=intensity, capacity=ROOMY, grid=grid)

        solver, _ = solve(built)

        assert placements(solver, built)[urgent.job_id] == 1
        assert set(built.variables[urgent.job_id]) == {0, 1}


class TestCapacity:
    """The DoD's second assertion: capacity is never exceeded in any slot."""

    def test_capacity_is_charged_over_occupancy_not_over_start_slots(self):
        """The sharpest test in this file.

        Two 90-minute 1-core jobs against 1 core of capacity, on a 4-slot grid. A job
        started at slot 0 occupies slots 0 and 1; started at 1 it occupies 1 and 2. The
        only disjoint pair of starts is (0, 2).

        A model that charged capacity only at the start slot would happily place them at
        0 and 1 — two jobs running simultaneously through slot 1 on a one-core cluster,
        in a plan that passes every other check.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = dict.fromkeys(range(4), 100.0)
        first = job(deadline=at(4), duration_h=1.5)
        second = job(deadline=at(4), duration_h=1.5)

        built = build_model(
            jobs=[first, second],
            intensity=intensity,
            capacity=Capacity(cores=1, mem_gb=8),
            grid=grid,
        )
        solver, _ = solve(built)
        chosen = placements(solver, built)

        assert sorted(chosen.values()) == [0, 2]

    def test_no_slot_exceeds_capacity_in_a_tight_scenario(self):
        """Checked by replaying occupancy against the solution, not by trusting the model.

        Re-deriving usage from the chosen starts is the whole point: it verifies the
        constraint expresses what it is supposed to, rather than that CP-SAT respects the
        constraint it was given (which it always does).
        """
        grid = SlotGrid(origin=ORIGIN, count=12)
        # A pronounced trough at slots 5-6, so the cheap-slot pressure is real and
        # capacity is what stops everything piling in.
        intensity = {index: (50.0 if index in {5, 6} else 400.0) for index in range(12)}
        capacity = Capacity(cores=8, mem_gb=32)
        jobs = [job(deadline=at(12), duration_h=2.0, cpu_cores=3.0, mem_gb=12.0) for _ in range(6)]

        built = build_model(jobs=jobs, intensity=intensity, capacity=capacity, grid=grid)
        solver, _ = solve(built)
        chosen = placements(solver, built)

        used_cores = dict.fromkeys(range(12), 0.0)
        used_mem = dict.fromkeys(range(12), 0.0)
        for solver_job in jobs:
            start = chosen[solver_job.job_id]
            for index in grid.occupied_slots(start, solver_job.duration_h):
                used_cores[index] += solver_job.cpu_cores
                used_mem[index] += solver_job.mem_gb

        assert max(used_cores.values()) <= capacity.cores
        assert max(used_mem.values()) <= capacity.mem_gb
        # And the trough really was contested — otherwise the assertions above are
        # vacuous. Two 3-core jobs is the most 8 cores can hold, since a third would need
        # 9: capacity binds on job granularity, not on the headroom left over.
        assert used_cores[5] == 6.0
        assert used_cores[5] + 3.0 > capacity.cores

    def test_memory_constrains_independently_of_cores(self):
        # Cores are roomy; memory is the binding dimension. A model that only constrained
        # cores would pass every core-based test while overcommitting RAM.
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = {0: 10.0, 1: 400.0, 2: 400.0, 3: 400.0}
        jobs = [job(deadline=at(4), cpu_cores=1.0, mem_gb=8.0) for _ in range(3)]

        built = build_model(
            jobs=jobs,
            intensity=intensity,
            capacity=Capacity(cores=64, mem_gb=16),
            grid=grid,
        )
        solver, _ = solve(built)
        chosen = placements(solver, built)

        # 16 GB of capacity fits two 8 GB jobs, so only two can take the cheap slot 0.
        assert sorted(chosen.values()).count(0) == 2

    def test_fractional_cores_survive_integer_scaling(self):
        """0.5 cores is a legitimate request, and CP-SAT is integer-only.

        With `RESOURCE_SCALE` = 100 a half core is 50 units, so three of them (150) fit
        under a 2-core capacity (200) and four (200) exactly reach it.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = {0: 10.0, 1: 400.0, 2: 400.0, 3: 400.0}
        jobs = [job(deadline=at(4), cpu_cores=0.5, mem_gb=1.0) for _ in range(5)]

        built = build_model(
            jobs=jobs,
            intensity=intensity,
            capacity=Capacity(cores=2, mem_gb=64),
            grid=grid,
        )
        solver, _ = solve(built)

        assert sorted(placements(solver, built).values()).count(0) == 4
        assert RESOURCE_SCALE == 100


class TestPruning:
    def test_variables_exist_only_for_feasible_slots(self):
        """The performance story for T3.8, asserted rather than assumed.

        A 4-hour job due at 06:00 on a 24-slot grid can start at 0, 1 or 2 — three
        variables, not twenty-four.
        """
        grid = SlotGrid(origin=ORIGIN, count=24)
        intensity = dict.fromkeys(range(24), 100.0)
        long_job = job(deadline=at(6), duration_h=4.0)

        built = build_model(jobs=[long_job], intensity=intensity, capacity=ROOMY, grid=grid)

        assert set(built.variables[long_job.job_id]) == {0, 1, 2}

    def test_slots_before_release_are_never_offered(self):
        grid = SlotGrid(origin=ORIGIN, count=8)
        intensity = dict.fromkeys(range(8), 100.0)
        late = job(release=at(3), deadline=at(8))

        built = build_model(jobs=[late], intensity=intensity, capacity=ROOMY, grid=grid)

        assert min(built.variables[late.job_id]) == 3

    def test_a_slot_with_no_forecast_is_not_offered(self):
        """A cost computed over a partial window understates the slots we know least.

        Charging only the forecast half of a job's run would make an unforecast window
        look cheap, which is precisely backwards.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = {0: 100.0, 2: 100.0, 3: 100.0}  # slot 1 missing
        spanning = job(deadline=at(4), duration_h=2.0)

        built = build_model(jobs=[spanning], intensity=intensity, capacity=ROOMY, grid=grid)

        # Starts 0 and 1 both touch slot 1, so only start 2 survives.
        assert set(built.variables[spanning.job_id]) == {2}


class TestUnplaceableJobs:
    def test_a_job_with_no_feasible_slot_is_reported_not_dropped(self):
        """It stays the scheduler's responsibility.

        Silently omitting it produces a plan that looks complete while one job waits
        forever — the exact shape of a missed deadline nobody notices. The Safety Guard
        governs it instead (ARCHITECTURE §7).
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = dict.fromkeys(range(4), 100.0)
        impossible = job(deadline=at(4), duration_h=10.0)

        built = build_model(jobs=[impossible], intensity=intensity, capacity=ROOMY, grid=grid)

        assert built.unplaceable == (impossible.job_id,)
        assert impossible.job_id not in built.variables

    def test_the_rest_of_the_queue_still_solves(self):
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = {0: 400.0, 1: 400.0, 2: 50.0, 3: 400.0}
        placeable = job(deadline=at(4))
        impossible = job(deadline=at(4), duration_h=10.0)

        built = build_model(
            jobs=[placeable, impossible], intensity=intensity, capacity=ROOMY, grid=grid
        )
        solver, _ = solve(built)

        assert placements(solver, built) == {placeable.job_id: 2}

    def test_a_model_with_nothing_placeable_still_builds(self):
        # An empty objective is legal; raising here would take the tick down over a
        # queue state that is unusual but not wrong.
        grid = SlotGrid(origin=ORIGIN, count=4)
        built = build_model(
            jobs=[job(deadline=at(4), duration_h=10.0)],
            intensity=dict.fromkeys(range(4), 100.0),
            capacity=ROOMY,
            grid=grid,
        )

        solver = cp_model.CpSolver()
        assert solver.solve(built.model) in {cp_model.OPTIMAL, cp_model.FEASIBLE}


class TestSlotCost:
    def test_a_single_slot_job_costs_energy_times_intensity(self):
        grid = SlotGrid(origin=ORIGIN, count=4)
        one_hour = job(deadline=at(4), energy_kwh=2.0)

        cost = slot_cost(one_hour, grid=grid, start_index=1, intensity={1: 150.0})

        assert cost == pytest.approx(300.0)

    def test_a_spanning_job_is_integrated_over_the_slots_it_occupies(self):
        """D-029: the cost integrates, it does not charge everything at the start slot.

        A 2-hour job carrying 2 kWh, half in each slot: 1 kWh at 100 plus 1 kWh at 300 is
        400 gCO2eq. Charging both hours at the starting slot's 100 would report 200 —
        and would rank a job that starts cheap and runs into a peak as though it were
        cheap throughout.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        spanning = job(deadline=at(4), duration_h=2.0, energy_kwh=2.0)

        cost = slot_cost(spanning, grid=grid, start_index=0, intensity={0: 100.0, 1: 300.0})

        assert cost == pytest.approx(400.0)
        # What the literal task-spec objective would have produced.
        assert cost != pytest.approx(2.0 * 100.0)

    def test_a_missing_slot_yields_no_cost(self):
        grid = SlotGrid(origin=ORIGIN, count=4)
        spanning = job(deadline=at(4), duration_h=2.0)

        assert slot_cost(spanning, grid=grid, start_index=0, intensity={0: 100.0}) is None


class TestObjectiveScaling:
    def test_a_scale_too_coarse_to_rank_slots_is_refused(self):
        """Rounding must never be what picks the plan.

        With `scale=1` the costs here round to the same integer, so the solver would be
        choosing between slots on a tie-break rather than on carbon — and the plan would
        look exactly as deliberate as a good one.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = {0: 100.0, 1: 100.0001, 2: 100.0002, 3: 100.0003}
        jobs = [job(deadline=at(4), energy_kwh=0.001) for _ in range(3)]

        with pytest.raises(SolverError, match="too coarse"):
            build_model(jobs=jobs, intensity=intensity, capacity=ROOMY, grid=grid, scale=1)

    def test_a_flat_forecast_is_not_a_scaling_error(self):
        """Every slot genuinely equal is a flat grid, not a precision problem.

        Raising here would make the scheduler refuse to run on exactly the days its own
        premise does not apply — which it should handle quietly, not by falling over.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        intensity = dict.fromkeys(range(4), 100.0)

        built = build_model(
            jobs=[job(deadline=at(4))],
            intensity=intensity,
            capacity=ROOMY,
            grid=grid,
            scale=1,
        )

        assert built.scale == 1

    def test_the_default_scale_handles_a_realistic_queue(self):
        # 100 jobs at realistic energy and a 1 gCO2eq/kWh difference between slots.
        grid = SlotGrid(origin=ORIGIN, count=24)
        intensity = {index: 100.0 + index for index in range(24)}
        jobs = [job(deadline=at(24), energy_kwh=0.38) for _ in range(100)]

        built = build_model(jobs=jobs, intensity=intensity, capacity=ROOMY, grid=grid)

        assert built.scale == SCALE

    def test_a_non_positive_scale_is_refused(self):
        with pytest.raises(ValueError, match="scale must be positive"):
            build_model(
                jobs=[],
                intensity={},
                capacity=ROOMY,
                grid=SlotGrid(origin=ORIGIN, count=4),
                scale=0,
            )


class TestIntensityBySlot:
    def test_half_hourly_points_are_averaged_into_hourly_slots(self):
        grid = SlotGrid(origin=ORIGIN, count=2)
        points = {
            ORIGIN: 100.0,
            ORIGIN + timedelta(minutes=30): 200.0,
            ORIGIN + timedelta(hours=1): 300.0,
        }

        assert intensity_by_slot(grid, points) == {0: 150.0, 1: 300.0}

    def test_points_beyond_the_horizon_are_ignored_not_clamped(self):
        """Folding them into the last slot would corrupt the slot most contested.

        A 48-hour forecast against a 48-slot grid routinely produces a point at the far
        edge, and the last slot is where the longest-deferred jobs compete.
        """
        grid = SlotGrid(origin=ORIGIN, count=2)
        points = {ORIGIN: 100.0, ORIGIN + timedelta(hours=5): 999.0}

        assert intensity_by_slot(grid, points) == {0: 100.0}

    def test_an_empty_forecast_maps_to_an_empty_grid(self):
        grid = SlotGrid(origin=ORIGIN, count=2)

        assert intensity_by_slot(grid, {}) == {}
