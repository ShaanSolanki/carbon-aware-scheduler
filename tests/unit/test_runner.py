"""Solver runner (T3.4).

The DoD is one scenario: a large queue against a 0.1-second limit still yields a usable
plan, and the status is recorded honestly. Both halves matter — a runner that returned a
plan while claiming OPTIMAL would be worse than one that returned nothing, because the
dishonesty would reach the thesis.

The rest of the file covers the statuses CP-SAT can return and what each one must do.
"""

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from ortools.sat.python import cp_model

from cas.schedule.runner import USABLE, Plan, SolverRunner, SolveStats
from cas.schedule.slots import SlotGrid
from cas.schedule.solver import Capacity, SolverJob, build_model

ORIGIN = datetime(2026, 7, 1, tzinfo=UTC)
ROOMY = Capacity(cores=64, mem_gb=256)


def at(hours: float) -> datetime:
    return ORIGIN + timedelta(hours=hours)


def job(
    *,
    deadline: datetime,
    release: datetime = ORIGIN,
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


def small_model(*, count: int = 1, capacity: Capacity = ROOMY):
    grid = SlotGrid(origin=ORIGIN, count=6)
    intensity = {0: 300.0, 1: 300.0, 2: 300.0, 3: 100.0, 4: 300.0, 5: 300.0}
    jobs = [job(deadline=at(6)) for _ in range(count)]
    return jobs, build_model(jobs=jobs, intensity=intensity, capacity=capacity, grid=grid)


class TestNormalSolves:
    def test_a_solvable_model_yields_the_optimal_placement(self):
        jobs, built = small_model()

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.placements[jobs[0].job_id] == at(3)
        assert plan.stats is not None
        assert plan.stats.status == "OPTIMAL"
        assert plan.stats.fell_back is False

    def test_the_objective_is_reported_in_gco2_not_scaled_integers(self):
        """Every number that leaves this module is in the unit the thesis prints.

        Reporting the scaled integer would put a figure 1000x too large into a log line
        and, eventually, into a results table.
        """
        _, built = small_model()

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.stats is not None
        assert plan.stats.objective_gco2 == pytest.approx(100.0)

    def test_placements_are_timestamps_not_slot_indices(self):
        """The grid origin moves every tick, so an index means something else in 5
        minutes. Storing indices would make a warm start hint at the wrong slots."""
        jobs, built = small_model()

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert isinstance(plan.placements[jobs[0].job_id], datetime)

    def test_stats_record_the_shape_of_the_problem(self):
        _, built = small_model(count=3)

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.stats is not None
        assert plan.stats.jobs == 3
        assert plan.stats.variables == 18  # 3 jobs x 6 feasible slots
        assert plan.stats.wall_time_s >= 0.0

    def test_unplaceable_jobs_are_carried_onto_the_plan(self):
        # They are not scheduled and not forgotten — T3.5 leaves them QUEUED.
        grid = SlotGrid(origin=ORIGIN, count=4)
        impossible = job(deadline=at(4), duration_h=10.0)
        built = build_model(
            jobs=[impossible],
            intensity=dict.fromkeys(range(4), 100.0),
            capacity=ROOMY,
            grid=grid,
        )

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.unplaceable == (impossible.job_id,)


class TestTimeLimit:
    def test_a_tiny_limit_on_a_large_queue_still_returns_a_usable_plan(self):
        """The DoD.

        400 jobs over 48 slots with tight capacity, against 0.1 seconds. Whether CP-SAT
        proves optimality in that budget is not the point — the point is that a plan comes
        back and the status says what actually happened.
        """
        grid = SlotGrid(origin=ORIGIN, count=48)
        intensity = {index: 100.0 + (index % 7) * 40.0 for index in range(48)}
        jobs = [job(deadline=at(48), duration_h=2.0, cpu_cores=2.0, mem_gb=8.0) for _ in range(400)]
        built = build_model(
            jobs=jobs,
            intensity=intensity,
            capacity=Capacity(cores=32, mem_gb=128),
            grid=grid,
        )

        plan = SolverRunner(time_limit_s=0.1, workers=2).solve(built)

        assert plan.stats is not None
        assert plan.stats.usable
        # Honest: whatever CP-SAT actually returned, not a flattering label.
        assert plan.stats.status in {"OPTIMAL", "FEASIBLE", "UNKNOWN"}
        if plan.stats.status in {"OPTIMAL", "FEASIBLE"}:
            assert len(plan.placements) == 400
            assert plan.stats.fell_back is False

    def test_a_feasible_result_is_used_not_discarded(self):
        """`FEASIBLE` is a good plan that ran out of time to prove itself.

        Discarding it and falling back would throw away the entire point of having a time
        limit rather than solving to optimality every tick.
        """
        assert cp_model.FEASIBLE in USABLE
        assert cp_model.OPTIMAL in USABLE
        assert cp_model.INFEASIBLE not in USABLE
        assert cp_model.UNKNOWN not in USABLE

    def test_a_non_positive_time_limit_is_refused(self):
        # Zero would mean "no budget", which CP-SAT reads as unlimited — the opposite of
        # what a caller passing 0 intends, and a tick that never returns.
        with pytest.raises(ValueError, match="must be positive"):
            SolverRunner(time_limit_s=0)


class TestInfeasible:
    @staticmethod
    def _infeasible():
        """Two jobs that each fit alone but cannot both be placed.

        A 4-slot grid, both jobs 4 hours long, so each has exactly one feasible start
        (slot 0) — and capacity holds only one of them.
        """
        grid = SlotGrid(origin=ORIGIN, count=4)
        jobs = [job(deadline=at(4), duration_h=4.0, cpu_cores=4.0, mem_gb=8.0) for _ in range(2)]
        return jobs, build_model(
            jobs=jobs,
            intensity=dict.fromkeys(range(4), 100.0),
            capacity=Capacity(cores=4, mem_gb=8),
            grid=grid,
        )

    def test_infeasible_never_returns_nothing(self):
        """The module's central promise.

        "No plan" is not something a caller can act on. An empty plan is: nothing is
        scheduled, every job stays queued, and the Safety Guard dispatches each as its
        bound arrives — carbon-blind but deadline-safe.
        """
        _, built = self._infeasible()

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.stats is not None
        assert plan.stats.status == "INFEASIBLE"
        assert plan.placements == {}

    def test_the_status_is_recorded_rather_than_disguised(self):
        _, built = self._infeasible()

        plan = SolverRunner(time_limit_s=5.0).solve(built)

        assert plan.stats is not None
        assert plan.stats.objective_gco2 is None
        assert plan.stats.fell_back is True

    def test_a_previous_plan_is_carried_forward(self):
        jobs, built = self._infeasible()
        previous = Plan(placements={jobs[0].job_id: at(0), jobs[1].job_id: at(0)})

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=previous)

        assert plan.placements == {jobs[0].job_id: at(0), jobs[1].job_id: at(0)}

    def test_stale_placements_are_dropped_from_the_fallback(self):
        """A job that has since been dispatched, rejected, or completed is gone from the
        model. Carrying its old slot forward would put finished work back in the
        schedule."""
        jobs, built = self._infeasible()
        previous = Plan(placements={jobs[0].job_id: at(0), uuid4(): at(2)})

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=previous)

        assert set(plan.placements) == {jobs[0].job_id}


class TestWarmStart:
    def test_a_previous_placement_is_hinted_when_it_is_still_offered(self):
        """Verified by solving, not by inspecting the model.

        A hint cannot change the optimum, so the assertion is that the plan is still
        correct with one applied — a hint that broke the answer would be far worse than
        no warm start at all.
        """
        jobs, built = small_model()
        previous = Plan(placements={jobs[0].job_id: at(3)})

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=previous)

        assert plan.placements[jobs[0].job_id] == at(3)

    def test_a_hint_pointing_at_a_pruned_slot_is_skipped(self):
        """Not merely useless — CP-SAT would spend search effort finding it invalid.

        The job here is due at 02:00, so slot 3 no longer exists for it after pruning.
        """
        grid = SlotGrid(origin=ORIGIN, count=6)
        urgent = job(deadline=at(2))
        built = build_model(
            jobs=[urgent],
            intensity={0: 300.0, 1: 200.0, 2: 100.0, 3: 10.0, 4: 10.0, 5: 10.0},
            capacity=ROOMY,
            grid=grid,
        )
        previous = Plan(placements={urgent.job_id: at(3)})

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=previous)

        assert plan.placements[urgent.job_id] == at(1)

    def test_a_hint_for_an_unknown_job_is_skipped(self):
        _, built = small_model()
        previous = Plan(placements={uuid4(): at(0)})

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=previous)

        assert plan.stats is not None
        assert plan.stats.status == "OPTIMAL"

    def test_no_previous_plan_is_fine(self):
        jobs, built = small_model()

        plan = SolverRunner(time_limit_s=5.0).solve(built, previous=None)

        assert plan.placements[jobs[0].job_id] == at(3)


class TestSolveStats:
    def test_a_fallback_counts_as_usable(self):
        """`usable` asks "can the caller proceed", not "did the solve succeed".

        T3.5 persists a plan either way; the distinction it needs is `fell_back`.
        """
        stats = SolveStats(
            status="INFEASIBLE",
            wall_time_s=0.01,
            objective_gco2=None,
            branches=0,
            conflicts=0,
            jobs=2,
            variables=2,
            fell_back=True,
        )

        assert stats.usable

    def test_workers_default_to_one_below_the_cpu_count(self):
        """The scheduler shares its process with the API and the collector.

        Handing every core to CP-SAT would let a 5-second solve stall the health endpoint
        meant to notice it.
        """
        runner = SolverRunner(time_limit_s=1.0)

        assert runner.workers == max(1, (os.cpu_count() or 2) - 1)
