"""Admission control and safety margins (T3.2).

The rejection paths are the point. A job the system cannot finish must be refused at the
door, because once it is in the queue every downstream guarantee is already false — and
the failure is silent, which is what makes it worth this many tests.

`now` is 2026-07-01 12:00 UTC throughout, and every expected value is derived from that
by hand.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.schedule.admission import (
    AdmissionDecision,
    RejectionReason,
    evaluate_admission,
)
from cas.schedule.margin import (
    SIGMA_DIVISOR,
    forecast_sigma,
    max_margin,
    min_margin,
    safety_margin,
)

NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)
SCHEDULER = SchedulerSettings()  # 64 cores, 256 GB
GUARD = GuardSettings()  # k 1.5, min 15m, max 4h
HOUR = timedelta(hours=1)


def spec(
    *,
    deadline: datetime,
    duration_est_s: int = 3600,
    cpu_cores: float = 4,
    mem_gb: float = 16,
) -> JobSpec:
    return JobSpec(
        deadline=deadline,
        duration_est_s=duration_est_s,
        resources=ResourceEstimate(cpu_cores=cpu_cores, mem_gb=mem_gb),
    )


def admit(job: JobSpec, *, margin: timedelta = timedelta(minutes=30)) -> AdmissionDecision:
    return evaluate_admission(job, now=NOW, margin=margin, scheduler=SCHEDULER)


class TestCheckOneDeadlineInThePast:
    def test_a_past_deadline_is_rejected(self):
        decision = admit(spec(deadline=NOW - HOUR))

        assert decision.rejected
        assert decision.reason is RejectionReason.DEADLINE_IN_PAST

    def test_a_deadline_exactly_now_is_rejected(self):
        """The boundary. A job needing any time at all cannot finish in zero time.

        Admitting it would put a job in the queue that is already past its bound, which
        the guard would then report as a P0 invariant breach caused by admission itself.
        """
        decision = admit(spec(deadline=NOW))

        assert decision.reason is RejectionReason.DEADLINE_IN_PAST

    def test_the_past_deadline_check_runs_before_the_feasibility_check(self):
        """Both fail here; the reason returned must be the more fundamental one.

        A client told "cannot finish in time" will go and extend its deadline by an hour
        and be refused again. Told "your deadline is in the past", it fixes the clock.
        """
        decision = admit(spec(deadline=NOW - HOUR, duration_est_s=36000))

        assert decision.reason is RejectionReason.DEADLINE_IN_PAST

    def test_the_message_names_both_timestamps(self):
        decision = admit(spec(deadline=NOW - HOUR))

        assert NOW.isoformat() in decision.detail
        assert (NOW - HOUR).isoformat() in decision.detail


class TestCheckTwoCannotFinishInTime:
    def test_a_job_longer_than_its_window_is_rejected(self):
        # Two hours of work, one hour of window.
        decision = admit(spec(deadline=NOW + HOUR, duration_est_s=7200))

        assert decision.rejected
        assert decision.reason is RejectionReason.CANNOT_FINISH_IN_TIME

    def test_a_job_that_exactly_fills_its_window_is_admitted(self):
        """The boundary that decides whether a whole class of jobs is servable.

        One hour of work, deadline in exactly one hour: starting now it finishes at
        13:00:00, precisely on the deadline, which is the moment by which it must be
        done. Rejecting it would refuse every job submitted with an honest estimate.
        """
        decision = admit(spec(deadline=NOW + HOUR, duration_est_s=3600), margin=timedelta(0))

        assert decision.admitted

    def test_one_second_over_is_rejected(self):
        decision = admit(spec(deadline=NOW + HOUR, duration_est_s=3601))

        assert decision.reason is RejectionReason.CANNOT_FINISH_IN_TIME

    def test_the_message_quantifies_the_shortfall(self):
        # 2h of work with a 1h window overruns by exactly an hour.
        decision = admit(spec(deadline=NOW + HOUR, duration_est_s=7200))

        assert "1h" in decision.detail

    def test_the_margin_does_not_affect_this_check(self):
        """Feasibility asks whether the job can run *at all*, not whether it can wait.

        Folding the margin in here would reject jobs that are perfectly servable if
        started immediately — and the Safety Guard exists precisely to start them
        immediately when it must.
        """
        job = spec(deadline=NOW + HOUR, duration_est_s=3600)

        assert admit(job, margin=timedelta(hours=4)).admitted


class TestCheckThreeClusterCapacity:
    def test_a_job_wider_than_the_cluster_is_rejected(self):
        decision = admit(spec(deadline=NOW + 10 * HOUR, cpu_cores=128))

        assert decision.reason is RejectionReason.EXCEEDS_CLUSTER_CAPACITY

    def test_a_job_needing_more_memory_than_the_cluster_is_rejected(self):
        decision = admit(spec(deadline=NOW + 10 * HOUR, mem_gb=512))

        assert decision.reason is RejectionReason.EXCEEDS_CLUSTER_CAPACITY

    def test_a_job_exactly_filling_the_cluster_is_admitted(self):
        # It can only ever run alone, but it can run — and the scheduler's job is to
        # find it a slot, not to refuse it.
        decision = admit(spec(deadline=NOW + 10 * HOUR, cpu_cores=64, mem_gb=256))

        assert decision.admitted

    def test_both_overflowing_dimensions_are_reported_together(self):
        """So a caller fixes both at once instead of being sent round the loop twice."""
        decision = admit(spec(deadline=NOW + 10 * HOUR, cpu_cores=128, mem_gb=512))

        assert "cores" in decision.detail
        assert "GB" in decision.detail

    def test_capacity_is_checked_against_the_total_not_the_free_cluster(self):
        """The distinction the whole scheduler rests on.

        A job larger than the *cluster* can never run and is rejected. A job larger than
        what happens to be free right now is exactly what the scheduler defers — and
        rejecting those would make the system a queue-length limiter rather than a
        carbon-aware scheduler.
        """
        full_size = spec(deadline=NOW + 10 * HOUR, cpu_cores=64, mem_gb=256)

        # No notion of current occupancy is passed in at all, by design.
        assert admit(full_size).admitted


class TestAdmittedJobs:
    def test_latest_safe_start_is_deadline_minus_duration_minus_margin(self):
        # Deadline 18:00, 2h of work, 30m margin -> 15:30.
        decision = admit(
            spec(deadline=NOW + 6 * HOUR, duration_est_s=7200), margin=timedelta(minutes=30)
        )

        assert decision.latest_safe_start == datetime(2026, 7, 1, 15, 30, tzinfo=UTC)

    def test_the_margin_used_is_recorded_on_the_decision(self):
        # It goes into the audit row, and it is a reported thesis parameter.
        decision = admit(spec(deadline=NOW + 6 * HOUR), margin=timedelta(minutes=45))

        assert decision.margin == timedelta(minutes=45)

    def test_a_rejected_decision_has_no_latest_safe_start(self):
        # A bound on a job that will never run would be a live-looking value on a dead
        # row, and the guard's query filters on state rather than on this column.
        decision = admit(spec(deadline=NOW - HOUR))

        assert decision.latest_safe_start is None
        assert decision.margin is None

    def test_latest_safe_start_may_precede_now_for_a_tight_job(self):
        """Not an error, and not something admission should refuse.

        A one-hour job due in 90 minutes with a 4h margin has a bound in the past. It is
        still perfectly servable — the guard will simply dispatch it at once. Rejecting
        it would refuse feasible work because the margin, a *precaution*, could not be
        honoured.
        """
        decision = admit(
            spec(deadline=NOW + timedelta(minutes=90), duration_est_s=3600),
            margin=timedelta(hours=4),
        )

        assert decision.admitted
        assert decision.latest_safe_start is not None
        assert decision.latest_safe_start < NOW

    def test_naive_timestamps_are_refused(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            evaluate_admission(
                spec(deadline=NOW + HOUR),
                now=datetime(2026, 7, 1, 12),  # noqa: DTZ001 — the point of the test
                margin=timedelta(0),
                scheduler=SCHEDULER,
            )


class TestForecastSigma:
    def test_it_converts_a_quantile_spread_to_a_normal_equivalent_sigma(self):
        # (400 - 100) / 2.563 = 117.05...
        assert forecast_sigma(q10=100.0, q90=400.0) == pytest.approx(300.0 / SIGMA_DIVISOR)

    def test_a_zero_width_interval_gives_zero_sigma(self):
        assert forecast_sigma(q10=200.0, q90=200.0) == 0.0

    def test_an_inverted_interval_raises_rather_than_going_negative(self):
        """The one direction in which this function can cause a missed deadline.

        A negative sigma would shrink the margin, so an inverted interval — a model bug —
        would quietly make the guard *less* careful exactly when the model is least
        trustworthy.
        """
        with pytest.raises(ValueError, match="inverted"):
            forecast_sigma(q10=400.0, q90=100.0)


class TestSafetyMargin:
    """D-027: sigma is normalised against the level, and `k` is hours per unit of it.

    The literal ARCHITECTURE §7 formula multiplies an intensity by a dimensionless
    constant and clamps the result against durations, which does not typecheck. See
    `cas/schedule/margin.py` for why the normalised form is used instead.
    """

    def test_a_typical_uk_forecast_lands_between_the_clamps(self):
        # sigma 39, level 130 -> relative 0.3; 1.5 h * 0.3 = 0.45 h = 27 minutes.
        result = safety_margin(sigma=39.0, level=130.0, guard=GUARD)

        assert result == pytest.approx(timedelta(minutes=27), abs=timedelta(seconds=1))

    def test_a_more_uncertain_forecast_buys_a_wider_margin(self):
        narrow = safety_margin(sigma=20.0, level=130.0, guard=GUARD)
        wide = safety_margin(sigma=60.0, level=130.0, guard=GUARD)

        assert wide > narrow

    def test_a_confident_forecast_still_gets_the_minimum(self):
        """Dispatch latency, image pulls and scheduling delay are not in the forecast.

        A zero margin would be a claim about the executor that nothing in this system
        has measured.
        """
        assert safety_margin(sigma=0.0, level=130.0, guard=GUARD) == min_margin(GUARD)
        assert min_margin(GUARD) == timedelta(minutes=15)

    def test_a_wildly_uncertain_forecast_is_capped(self):
        # relative 2.0 -> 3h... but push it far past the cap.
        assert safety_margin(sigma=1000.0, level=100.0, guard=GUARD) == max_margin(GUARD)
        assert max_margin(GUARD) == timedelta(hours=4)

    def test_a_degenerate_level_falls_back_to_the_maximum(self):
        """A zero or negative q50 is a broken forecast, not a clean grid to trust.

        Dividing by it would either explode the margin or raise, and both are worse than
        simply being maximally careful.
        """
        assert safety_margin(sigma=10.0, level=0.0, guard=GUARD) == max_margin(GUARD)
        assert safety_margin(sigma=10.0, level=-5.0, guard=GUARD) == max_margin(GUARD)

    def test_a_negative_sigma_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            safety_margin(sigma=-1.0, level=130.0, guard=GUARD)

    def test_the_clamps_match_the_documented_architecture(self):
        # ARCHITECTURE §7 states 15m / 4h / k=1.5, and all three are reported in the
        # thesis. A silent default change would invalidate the written guarantee.
        assert (GUARD.min_margin_min, GUARD.max_margin_h, GUARD.k) == (15, 4.0, 1.5)

    def test_a_larger_k_widens_the_margin_proportionally(self):
        doubled = GuardSettings(k=3.0)

        # 0.45h at k=1.5 becomes 0.9h at k=3.0, both inside the clamp.
        assert safety_margin(sigma=39.0, level=130.0, guard=doubled) == pytest.approx(
            timedelta(minutes=54), abs=timedelta(seconds=1)
        )
