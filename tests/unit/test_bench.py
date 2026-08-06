"""Benchmark harness (T3.8).

Small scenarios only. The real 500-job measurement is run by hand and committed to
`eval/reports/bench/`; a test suite that spent minutes solving would stop being run, and a
benchmark nobody runs measures nothing.

What is tested here is the harness itself: that it is reproducible, that its percentiles
are honest, and — most importantly — that it cannot report a pass for a run that produced
no plan.
"""

import json
from pathlib import Path

import pytest

from cas.schedule.bench import (
    BENCH_ORIGIN,
    DEFAULT_HEADROOM,
    P95_TARGET_S,
    BenchResult,
    build_scenario,
    run_benchmark,
    write_report,
)


class TestScenario:
    def test_the_same_seed_gives_the_same_scenario(self):
        """A benchmark whose scenario drifts measures the scenario as much as the solver.

        Two runs of "we made it faster" on different problems is not a comparison.
        """
        first, intensity_a, _, capacity_a = build_scenario(jobs=20, slots=24, seed=7)
        second, intensity_b, _, capacity_b = build_scenario(jobs=20, slots=24, seed=7)

        assert [(j.duration_h, j.cpu_cores, j.release) for j in first] == [
            (j.duration_h, j.cpu_cores, j.release) for j in second
        ]
        assert intensity_a == intensity_b
        assert capacity_a == capacity_b

    def test_different_seeds_give_different_scenarios(self):
        first, *_ = build_scenario(jobs=20, slots=24, seed=7)
        second, *_ = build_scenario(jobs=20, slots=24, seed=8)

        assert [j.release for j in first] != [j.release for j in second]

    def test_the_origin_is_fixed_not_the_wall_clock(self):
        """Otherwise two runs an hour apart draw different feasible slots from one seed."""
        jobs, _, grid, _ = build_scenario(jobs=5, slots=24, seed=7)

        assert grid.origin == BENCH_ORIGIN
        assert all(job.release >= BENCH_ORIGIN for job in jobs)

    def test_releases_land_on_slot_boundaries(self):
        """Sub-slot precision is discarded by `feasible_slots` anyway, and quantising
        makes the duplicate jobs real queues are full of actually visible to symmetry
        breaking."""
        jobs, _, _, _ = build_scenario(jobs=50, slots=24, seed=7)

        assert all(job.release.minute == 0 and job.release.second == 0 for job in jobs)

    def test_more_headroom_means_more_capacity(self):
        _, _, _, tight = build_scenario(jobs=50, slots=24, seed=7, headroom=2.5)
        _, _, _, loose = build_scenario(jobs=50, slots=24, seed=7, headroom=8.0)

        assert loose.cores > tight.cores

    def test_capacity_always_fits_the_widest_job(self):
        # Otherwise the instance is infeasible for a reason that has nothing to do with
        # scheduling, and the benchmark would be timing a proof of impossibility.
        jobs, _, _, capacity = build_scenario(jobs=50, slots=24, seed=7, headroom=1.0)

        assert capacity.cores >= max(job.cpu_cores for job in jobs)

    def test_the_intensity_curve_is_double_peaked(self):
        """Matching the measured UK shape (D-023), not a convenient sine wave."""
        _, intensity, grid, _ = build_scenario(jobs=5, slots=24, seed=7)
        by_hour = {grid.slot_start(i).hour: v for i, v in intensity.items()}

        assert by_hour[18] > by_hour[13]  # evening peak above the midday solar dip
        assert by_hour[8] > by_hour[3]  # morning peak above the overnight minimum


class TestResultReporting:
    def _result(self, **overrides) -> BenchResult:
        base = {
            "jobs": 10,
            "slots": 24,
            "runs": 5,
            "seed": 1,
            "workers": 2,
            "time_limit_s": 2.0,
            "p50_s": 0.5,
            "p95_s": 1.0,
            "p99_s": 1.2,
            "mean_s": 0.6,
            "max_s": 1.2,
            "variables": 100,
            "variables_unpruned": 240,
            "statuses": {"OPTIMAL": 5},
        }
        return BenchResult(**(base | overrides))

    def test_a_fast_run_that_planned_nothing_does_not_pass(self):
        """The check the whole harness turns on.

        CP-SAT stops when it is told to, so a run that finds nothing still returns at the
        budget. Timing alone would report "p95 1.0s, target met" for a scheduler that
        planned not one job.
        """
        nothing_found = self._result(statuses={"UNKNOWN": 5})

        assert nothing_found.p95_s <= P95_TARGET_S
        assert not nothing_found.meets_target

    def test_an_infeasible_run_does_not_pass_either(self):
        assert not self._result(statuses={"INFEASIBLE": 5}).meets_target

    def test_a_partial_run_does_not_pass(self):
        assert not self._result(statuses={"OPTIMAL": 3, "UNKNOWN": 2}).meets_target

    def test_a_genuinely_fast_solve_passes(self):
        assert self._result().meets_target

    def test_a_slow_solve_fails_even_when_every_run_planned(self):
        assert not self._result(p95_s=5.0).meets_target

    def test_the_pruning_ratio_is_reported(self):
        # ARCHITECTURE §6 makes pruning the performance story, so a solve that got fast
        # because the model got small is a different fact from a better search.
        assert self._result().pruning_ratio == pytest.approx(1 - 100 / 240)

    def test_the_report_records_enough_to_reproduce_the_run(self, tmp_path: Path):
        path = write_report(self._result(), tmp_path / "bench" / "solver.json")
        payload = json.loads(path.read_text(encoding="utf-8"))

        # A benchmark number without its seed, worker count and budget is not a number
        # anybody can check or compare against.
        assert {"seed", "workers", "time_limit_s", "jobs", "slots", "runs"} <= set(payload)
        assert payload["meets_target"] is True


class TestSmallRun:
    def test_a_tiny_benchmark_produces_ordered_percentiles(self):
        result = run_benchmark(jobs=8, slots=12, runs=3, seed=3, time_limit_s=2.0)

        assert result.p50_s <= result.p95_s <= result.p99_s <= result.max_s
        assert result.runs == 3
        assert result.headroom == DEFAULT_HEADROOM

    def test_pruning_actually_removes_variables(self):
        result = run_benchmark(jobs=8, slots=12, runs=2, seed=3, time_limit_s=2.0)

        assert result.variables < result.variables_unpruned
