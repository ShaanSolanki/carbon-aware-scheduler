"""Domain model validation (T0.5)."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from cas.core.errors import IllegalTransitionError
from cas.core.models import (
    AttributionRecord,
    IntensityForecast,
    IntensityObservation,
    Job,
    JobSpec,
    ResourceEstimate,
    ScheduleDecision,
    WeatherObservation,
)
from cas.core.states import JobState

T0 = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)
NAIVE = datetime(2026, 3, 15, 10, 0)  # noqa: DTZ001 — the thing being rejected


def make_spec(**overrides) -> JobSpec:
    return JobSpec(
        **{
            "deadline": T0 + timedelta(hours=9),
            "duration_est_s": 3600,
            "resources": ResourceEstimate(cpu_cores=2, mem_gb=4),
            **overrides,
        }
    )


def make_job(**overrides) -> Job:
    return Job(**{"spec": make_spec(), "submitted_at": T0, **overrides})


class TestTimezoneDiscipline:
    def test_naive_timestamps_are_rejected_everywhere(self):
        # ARCHITECTURE §4 has to hold at the boundary, not just by convention.
        with pytest.raises(ValidationError, match="timezone-naive"):
            IntensityObservation(
                region="UK", ts=NAIVE, intensity_gco2_kwh=200, source="uk_nationalgrid"
            )

    def test_naive_deadline_is_rejected(self):
        with pytest.raises(ValidationError, match="timezone-naive"):
            make_spec(deadline=NAIVE)

    def test_unknown_fields_are_rejected(self):
        # extra="forbid": a typo in a payload key must fail, not be ignored.
        with pytest.raises(ValidationError):
            IntensityObservation(
                region="UK",
                ts=T0,
                intensity_gco2_kwh=200,
                source="uk",
                intesnity=1,  # typo
            )


class TestIntensityObservation:
    def test_negative_intensity_is_rejected(self):
        with pytest.raises(ValidationError):
            IntensityObservation(region="UK", ts=T0, intensity_gco2_kwh=-1, source="uk")

    def test_is_estimated_defaults_to_false(self):
        obs = IntensityObservation(region="UK", ts=T0, intensity_gco2_kwh=200, source="uk")
        assert obs.is_estimated is False


class TestIntensityForecast:
    def _forecast(self, **overrides) -> IntensityForecast:
        return IntensityForecast(
            **{
                "region": "UK",
                "ts_issued": T0,
                "ts_target": T0 + timedelta(hours=6),
                "intensity_gco2_kwh": 150.0,
                "q10": 120.0,
                "q90": 190.0,
                "source": "cas-lgbm",
                **overrides,
            }
        )

    def test_horizon(self):
        assert self._forecast().horizon == timedelta(hours=6)

    def test_cannot_target_before_issue(self):
        with pytest.raises(ValidationError, match="cannot look backwards"):
            self._forecast(ts_target=T0 - timedelta(hours=1))

    def test_inverted_band_is_rejected(self):
        with pytest.raises(ValidationError, match="exceeds q90"):
            self._forecast(q10=190.0, q90=120.0)

    def test_point_forecast_must_lie_inside_its_own_band(self):
        # The Safety Guard sizes its margin from this band; a point outside it
        # would corrupt the margin.
        with pytest.raises(ValidationError, match="outside its own"):
            self._forecast(intensity_gco2_kwh=250.0)

    def test_sigma_is_the_normal_equivalent_of_the_spread(self):
        # (190 - 120) / 2.563, because q10/q90 sit +/-1.2816 sigma from the mean.
        assert self._forecast().sigma == pytest.approx(70 / 2.563)

    def test_sigma_is_none_without_a_band(self):
        # The guard must fall back to its minimum margin, not treat an unknown
        # spread as zero.
        assert self._forecast(q10=None, q90=None).sigma is None


class TestJobSpec:
    def test_duration_converts_to_a_timedelta(self):
        assert make_spec(duration_est_s=5400).duration == timedelta(hours=1, minutes=30)

    def test_feasible_with_slack_remaining(self):
        assert make_spec().is_feasible_at(T0) is True

    def test_infeasible_when_the_deadline_is_too_close(self):
        spec = make_spec(deadline=T0 + timedelta(minutes=30), duration_est_s=3600)
        assert spec.is_feasible_at(T0) is False

    def test_feasible_at_the_exact_boundary(self):
        # Finishing precisely at the deadline is not a violation.
        spec = make_spec(deadline=T0 + timedelta(hours=1), duration_est_s=3600)
        assert spec.is_feasible_at(T0) is True

    @pytest.mark.parametrize("field", ["cpu_cores", "mem_gb"])
    def test_resources_must_be_positive(self, field: str):
        with pytest.raises(ValidationError):
            ResourceEstimate(**{"cpu_cores": 1, "mem_gb": 1, field: 0})

    def test_zero_duration_is_rejected(self):
        with pytest.raises(ValidationError):
            make_spec(duration_est_s=0)


class TestJobTransitions:
    def test_a_legal_transition_records_one_event(self):
        job = make_job()
        event = job.transition_to(JobState.QUEUED, reason="admitted")
        assert job.state is JobState.QUEUED
        assert len(job.events) == 1
        assert event.detail == {"reason": "admitted"}

    def test_an_illegal_transition_raises_and_changes_nothing(self):
        job = make_job()
        with pytest.raises(IllegalTransitionError) as exc:
            job.transition_to(JobState.RUNNING)
        assert job.state is JobState.SUBMITTED
        assert job.events == []
        # The error tells the caller what *was* possible.
        assert exc.value.context["allowed"] == ["FAILED", "QUEUED", "REJECTED"]

    def test_decision_context_is_carried_into_the_event(self):
        # CONVENTIONS §6: every scheduling decision is logged with its reason.
        job = make_job()
        job.transition_to(JobState.QUEUED)
        event = job.transition_to(
            JobState.SCHEDULED,
            reason="cleanest feasible window",
            slot="2026-03-16T02:00:00Z",
            predicted_intensity_gco2_kwh=88,
        )
        assert event.detail["slot"] == "2026-03-16T02:00:00Z"
        assert event.detail["predicted_intensity_gco2_kwh"] == 88

    def test_dispatch_and_completion_are_timestamped(self):
        job = make_job()
        job.transition_to(JobState.QUEUED)
        dispatched = job.transition_to(JobState.DISPATCHED, at=T0 + timedelta(hours=2))
        job.transition_to(JobState.RUNNING)
        job.transition_to(JobState.COMPLETED, at=T0 + timedelta(hours=3))
        assert job.dispatched_at == dispatched.ts
        assert job.completed_at == T0 + timedelta(hours=3)

    def test_rejection_reason_is_retained(self):
        job = make_job()
        job.transition_to(JobState.REJECTED, reason="deadline precedes duration")
        assert job.rejection_reason == "deadline precedes duration"

    def test_requeueing_clears_a_stale_plan(self):
        job = make_job()
        job.transition_to(JobState.QUEUED)
        job.transition_to(JobState.SCHEDULED)
        job.assigned_slot = T0 + timedelta(hours=5)
        job.assigned_region = "UK"
        job.transition_to(JobState.QUEUED, reason="re-optimised")
        assert job.assigned_slot is None
        assert job.assigned_region is None

    def test_naive_transition_time_is_rejected(self):
        job = make_job()
        with pytest.raises(ValueError, match="timezone-naive"):
            job.transition_to(JobState.QUEUED, at=NAIVE)

    def test_is_live_tracks_the_guards_responsibility(self):
        job = make_job()
        assert job.is_live is False
        job.transition_to(JobState.QUEUED)
        assert job.is_live is True
        job.transition_to(JobState.DISPATCHED)
        assert job.is_live is False

    def test_job_exposes_spec_fields_for_convenience(self):
        job = make_job()
        assert job.deadline == job.spec.deadline
        assert job.duration == timedelta(hours=1)
        assert job.resources.cpu_cores == 2


class TestScheduleDecision:
    def test_predicted_emissions_are_energy_times_intensity(self):
        decision = ScheduleDecision(
            job_id=make_job().id,
            slot_start=T0 + timedelta(hours=4),
            region="UK",
            predicted_intensity_gco2_kwh=100.0,
            energy_kwh=2.5,
        )
        assert decision.predicted_gco2 == pytest.approx(250.0)
        assert decision.forced is False


class TestAttributionRecord:
    def _record(self, **overrides) -> AttributionRecord:
        return AttributionRecord(
            **{
                "job_id": make_job().id,
                "region": "UK",
                "energy_kwh": 2.0,
                "actual_gco2": 150.0,
                "counterfactual_gco2": 400.0,
                "avoided_gco2": 250.0,
                "slack_consumed_h": 5.0,
                "actual_start": T0 + timedelta(hours=5),
                "baseline_start": T0,
                "runtime_s": 3600,
                "computed_at": T0 + timedelta(hours=6),
                **overrides,
            }
        )

    def test_saving_ratio(self):
        assert self._record().saving_ratio == pytest.approx(0.625)

    def test_inconsistent_avoided_figure_is_rejected(self):
        # A mismatch means the two arms were integrated over inconsistent
        # intervals, which would misreport the headline number.
        with pytest.raises(ValidationError, match="does not equal"):
            self._record(avoided_gco2=999.0)

    def test_float_noise_is_tolerated(self):
        self._record(avoided_gco2=250.0 + 1e-9)

    def test_a_negative_saving_is_permitted(self):
        # Deferring can lose: the grid may get dirtier than forecast. Reporting
        # that honestly matters more than a tidy invariant (CONVENTIONS §10).
        record = self._record(actual_gco2=500.0, counterfactual_gco2=400.0, avoided_gco2=-100.0)
        assert record.saving_ratio < 0

    def test_zero_counterfactual_does_not_divide_by_zero(self):
        record = self._record(actual_gco2=0.0, counterfactual_gco2=0.0, avoided_gco2=0.0)
        assert record.saving_ratio == 0.0


class TestWeatherObservation:
    def test_measures_are_individually_optional(self):
        obs = WeatherObservation(region="UK", ts=T0, source="open-meteo", wind_mps=8.2)
        assert obs.solar_irradiance_wm2 is None
        assert obs.temp_c is None

    def test_negative_wind_is_rejected(self):
        with pytest.raises(ValidationError):
            WeatherObservation(region="UK", ts=T0, source="open-meteo", wind_mps=-1)

    def test_negative_temperature_is_allowed(self):
        assert (
            WeatherObservation(region="UK", ts=T0, source="open-meteo", temp_c=-8.0).temp_c == -8.0
        )
