"""The replay harness (T6.2).

**Determinism is the DoD, and it is the reason any number in the results chapter can be
believed.** A replay that drifted between runs would make every figure in the thesis
unreproducible, and it would drift silently — the numbers would still look plausible.

The rest of this file tests the properties that make the *comparison* valid rather than
merely repeatable:

- the baseline is never handicapped by the simulation (it dispatches at the submission
  instant, and consumes no slack);
- both arms are scored by the same accounting;
- a dispatch the cluster had no room for is recorded as a capacity outcome and not as a
  deadline violation, because the guard's claim is about *releasing* on time.

Inputs are built inline rather than read from the committed snapshot, so these stay fast
and do not depend on a database or a trained model.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.core.settings import EnergySettings, GuardSettings, SchedulerSettings
from cas.eval.replay import (
    ReplayInputs,
    capacity_for,
    compare,
    run_carbon,
    run_fcfs,
)
from cas.eval.trace import TraceJob

T0 = datetime(2026, 6, 1, tzinfo=UTC)


def _inputs(*, dirty_first: bool = True) -> ReplayInputs:
    """A day of intensity with one clean trough, and forecasts that see it correctly.

    The curve is square rather than smooth so the right answer is unambiguous: everything
    that can reach the trough should, and a test that failed would name a specific hour.
    """
    observed: dict[datetime, float] = {}
    for half_hour in range(96):  # two days, half-hourly
        ts = T0 + timedelta(minutes=30 * half_hour)
        clean = 6 <= ts.hour < 12 if not dirty_first else 12 <= ts.hour < 18
        observed[ts] = 50.0 if clean else 300.0

    forecasts: dict[datetime, dict[datetime, float]] = {}
    sigma: dict[datetime, float] = {}
    for hour in range(48):
        issued = T0 + timedelta(hours=hour)
        # A perfect forecast: the point of these tests is the harness, not the model.
        forecasts[issued] = {
            slot: value
            for slot, value in observed.items()
            if issued <= slot <= issued + timedelta(hours=48) and slot.minute == 0
        }
        sigma[issued] = 10.0

    return ReplayInputs(region="TEST", observed=observed, forecasts=forecasts, sigma=sigma)


def _trace(count: int = 6, *, slack_h: float = 10.0) -> list[TraceJob]:
    jobs = []
    for n in range(count):
        submitted = T0 + timedelta(hours=n)
        jobs.append(
            TraceJob(
                ref=f"t-{n:03d}",
                job_class="etl",
                submitted_at=submitted.isoformat(),
                duration_est_s=3600,
                cpu_cores=2,
                mem_gb=4,
                deadline=(submitted + timedelta(hours=1 + slack_h)).isoformat(),
                slack_h=slack_h,
            )
        )
    return jobs


@pytest.fixture
def settings():
    return SchedulerSettings(), EnergySettings(), GuardSettings()


class TestItIsDeterministic:
    """The DoD: same inputs, byte-identical output."""

    def test_the_carbon_arm_repeats_exactly(self, settings):
        scheduler, energy, guard = settings
        trace, inputs = _trace(), _inputs()
        capacity = capacity_for(trace)

        runs = [
            run_carbon(
                trace, inputs, scheduler=scheduler, energy=energy, guard=guard, capacity=capacity
            )
            for _ in range(2)
        ]

        # `reproducible` rather than `metrics`: solver latency is a wall-clock measurement
        # of this machine, not a result, and it is the one thing that legitimately differs.
        # Every placement, every emission figure and every count must match exactly.
        assert runs[0].reproducible == runs[1].reproducible
        assert runs[0].jobs == runs[1].jobs

    def test_the_baseline_repeats_exactly(self, settings):
        scheduler, energy, _ = settings
        trace, inputs = _trace(), _inputs()
        capacity = capacity_for(trace)

        first = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)
        second = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)

        assert first.reproducible == second.reproducible
        assert first.jobs == second.jobs

    def test_job_ids_are_derived_from_the_reference(self):
        """Not `uuid4()`. The solver keys on UUIDs, so random ones would make every run
        different in a way that only shows up as an unreproducible result."""
        from cas.eval.replay import job_uuid

        assert job_uuid("t-000") == job_uuid("t-000")
        assert job_uuid("t-000") != job_uuid("t-001")


class TestTheBaselineIsNotHandicapped:
    def test_fcfs_dispatches_at_the_submission_instant(self, settings):
        """Any delay here would be a saving handed to the carbon arm for free."""
        scheduler, energy, _ = settings
        trace, inputs = _trace(), _inputs()

        result = run_fcfs(
            trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity_for(trace)
        )

        for record in result.jobs:
            assert record["dispatched_at"] == record["submitted_at"]

    def test_fcfs_consumes_no_slack(self, settings):
        scheduler, energy, _ = settings
        trace, inputs = _trace(), _inputs()

        result = run_fcfs(
            trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity_for(trace)
        )

        assert result.metrics["mean_slack_consumed_h"] == 0.0

    def test_capacity_is_sized_so_the_baseline_never_queues(self, settings):
        """The rule that makes FCFS a baseline rather than a scheduling policy of its own."""
        scheduler, energy, _ = settings
        trace, inputs = _trace(count=12), _inputs()

        result = run_fcfs(
            trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity_for(trace)
        )

        assert result.metrics["deadline_violations"] == 0
        assert result.metrics["never_ran"] == 0


class TestTheComparisonIsHonest:
    def test_the_carbon_arm_moves_work_into_the_clean_window(self, settings):
        """The whole point, on a curve where the right answer is unambiguous."""
        scheduler, energy, guard = settings
        trace, inputs = _trace(slack_h=14.0), _inputs()
        capacity = capacity_for(trace)

        baseline = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)
        carbon = run_carbon(
            trace, inputs, scheduler=scheduler, energy=energy, guard=guard, capacity=capacity
        )
        table = compare(baseline, carbon)

        assert table["carbon_reduction"] > 0
        assert table["carbon_violations"] == 0

    def test_both_arms_run_every_job(self, settings):
        """`never_ran` is a harness failure, not a saving.

        Emissions a job did not produce because the simulation lost it would otherwise look
        exactly like emissions it avoided.
        """
        scheduler, energy, guard = settings
        trace, inputs = _trace(count=8), _inputs()
        capacity = capacity_for(trace)

        baseline = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)
        carbon = run_carbon(
            trace, inputs, scheduler=scheduler, energy=energy, guard=guard, capacity=capacity
        )

        assert baseline.metrics["never_ran"] == 0
        assert carbon.metrics["never_ran"] == 0
        assert baseline.metrics["dispatched"] == len(trace)
        assert carbon.metrics["dispatched"] == len(trace)

    def test_the_reduction_is_derived_from_the_two_totals(self, settings):
        """So it can never disagree with the figures printed beside it."""
        scheduler, energy, guard = settings
        trace, inputs = _trace(), _inputs()
        capacity = capacity_for(trace)

        baseline = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)
        carbon = run_carbon(
            trace, inputs, scheduler=scheduler, energy=energy, guard=guard, capacity=capacity
        )
        table = compare(baseline, carbon)

        expected = (
            baseline.metrics["total_gco2e"] - carbon.metrics["total_gco2e"]
        ) / baseline.metrics["total_gco2e"]

        assert table["carbon_reduction"] == pytest.approx(expected, abs=1e-4)

    def test_emissions_use_observed_intensity_not_the_forecast(self, settings):
        """Scoring the carbon arm against its own forecast would let a confidently wrong
        model report a saving it never made."""
        scheduler, energy, _ = settings
        trace = _trace(count=1)
        inputs = _inputs()
        # A forecast that claims everything is clean, over an observed curve that is not.
        lying = ReplayInputs(
            region="TEST",
            observed=inputs.observed,
            forecasts={
                issued: dict.fromkeys(points, 1.0) for issued, points in inputs.forecasts.items()
            },
            sigma=inputs.sigma,
        )

        result = run_fcfs(
            trace, lying, scheduler=scheduler, energy=energy, capacity=capacity_for(trace)
        )

        # The observed curve is 300 or 50 gCO2/kWh; a figure derived from the 1.0 forecast
        # would be two orders of magnitude smaller.
        assert result.metrics["total_gco2e"] > 1.0


class TestCapacitySizing:
    def test_it_sizes_on_peak_not_mean(self):
        """Arrivals cluster, so peak is several times mean. Sizing on the mean left the
        baseline itself missing deadlines."""
        # Six jobs all arriving at once: peak is the sum, mean over the window is far less.
        trace = [
            TraceJob(
                ref=f"burst-{n}",
                job_class="ci",
                submitted_at=T0.isoformat(),
                duration_est_s=3600,
                cpu_cores=4,
                mem_gb=8,
                deadline=(T0 + timedelta(hours=6)).isoformat(),
                slack_h=5.0,
            )
            for n in range(6)
        ]

        assert capacity_for(trace).cores == 24

    def test_a_non_positive_headroom_is_refused(self):
        with pytest.raises(ValueError, match="headroom"):
            capacity_for(_trace(), headroom=0)
