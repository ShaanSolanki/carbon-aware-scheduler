"""Energy and emissions arithmetic (T3.1, ARCHITECTURE §8).

Every expected number below is computed by hand and shown in a comment, because these are
the numbers the thesis reports. A test that asserts whatever the code returned would
confirm the code is self-consistent and nothing else.

The reference allocation throughout is **4 cores, 16 GB**, against the documented default
coefficients (W_PER_CORE 15, W_PER_GB 3, BASE_W 50, PUE 1.2):

    power_w = 4*15 + 16*3 + 50 = 60 + 48 + 50 = 158 W
"""

import inspect
from datetime import UTC, datetime

import pytest

from cas.core.errors import DataQualityError
from cas.core.models import ResourceEstimate
from cas.core.settings import EnergySettings
from cas.schedule.energy import (
    EmissionsBreakdown,
    avoided_gco2,
    counterfactual_emissions,
    estimate_energy_kwh,
    estimate_power_w,
    integrate_emissions,
)

RESOURCES = ResourceEstimate(cpu_cores=4, mem_gb=16)
DEFAULTS = EnergySettings()


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 7, 1, hour, minute, tzinfo=UTC)


class TestPowerAndEnergy:
    def test_power_is_cores_plus_memory_plus_base(self):
        # 4*15 + 16*3 + 50 = 158 W
        assert estimate_power_w(RESOURCES, DEFAULTS) == pytest.approx(158.0)

    def test_energy_applies_pue(self):
        # 158 W * 2 h / 1000 * 1.2 = 0.3792 kWh
        assert estimate_energy_kwh(RESOURCES, 2.0, DEFAULTS) == pytest.approx(0.3792)

    def test_pue_is_not_optional(self):
        """PUE lives inside `estimate_energy_kwh` rather than at reporting time.

        If a caller could forget it, some footprints would be reported 20% low and the
        inconsistency would never announce itself.
        """
        without_pue = EnergySettings(pue=1.0)
        with_pue = estimate_energy_kwh(RESOURCES, 2.0, DEFAULTS)

        assert with_pue == pytest.approx(estimate_energy_kwh(RESOURCES, 2.0, without_pue) * 1.2)

    def test_the_coefficients_match_the_documented_architecture(self):
        # ARCHITECTURE §8 states these four defaults and T6.5's sensitivity analysis
        # varies them from here. A silent drift would invalidate that analysis.
        assert (DEFAULTS.w_per_core, DEFAULTS.w_per_gb) == (15.0, 3.0)
        assert (DEFAULTS.base_w, DEFAULTS.pue) == (50.0, 1.2)

    def test_a_zero_duration_run_uses_no_energy(self):
        assert estimate_energy_kwh(RESOURCES, 0.0, DEFAULTS) == 0.0

    def test_a_negative_duration_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            estimate_energy_kwh(RESOURCES, -1.0, DEFAULTS)


class TestIntegration:
    """`integrate_emissions` — the reason the project's central claim is measurable."""

    def test_a_run_filling_two_periods_exactly(self):
        """10:00 to 11:00 with 2 kWh, half in each 30-minute period.

        1.0 kWh * 100 + 1.0 kWh * 300 = 400 gCO2.
        """
        result = integrate_emissions(
            start=ts(10),
            end=ts(11),
            energy_kwh=2.0,
            intensity={ts(10): 100.0, ts(10, 30): 300.0},
        )

        assert result.total_gco2 == pytest.approx(400.0)
        assert len(result.slices) == 2
        # Energy-weighted mean: 400 gCO2 / 2 kWh = 200.
        assert result.mean_intensity == pytest.approx(200.0)

    def test_an_unaligned_run_splits_at_period_boundaries(self):
        """10:15 to 11:45 — the case the docstring promises: 15/30/30/15 minutes.

        Total 1.5 h, so the energy shares are 1/6, 1/3, 1/3, 1/6:

            1.0 kWh * (100/6 + 200/3 + 300/3 + 400/6)
          = 16.6667 + 66.6667 + 100.0 + 66.6667
          = 250.0 gCO2
        """
        result = integrate_emissions(
            start=ts(10, 15),
            end=ts(11, 45),
            energy_kwh=1.0,
            intensity={
                ts(10): 100.0,
                ts(10, 30): 200.0,
                ts(11): 300.0,
                ts(11, 30): 400.0,
            },
        )

        assert result.total_gco2 == pytest.approx(250.0)

        durations = [hours for _, hours, _, _ in result.slices]
        assert durations == pytest.approx([0.25, 0.5, 0.5, 0.25])

        starts = [start for start, _, _, _ in result.slices]
        assert starts == [ts(10, 15), ts(10, 30), ts(11), ts(11, 30)]

    def test_a_run_shorter_than_one_period_stays_in_one_slice(self):
        # 10:05 to 10:20 is wholly inside the 10:00 period: 1 kWh * 100 = 100 gCO2.
        result = integrate_emissions(
            start=ts(10, 5), end=ts(10, 20), energy_kwh=1.0, intensity={ts(10): 100.0}
        )

        assert result.total_gco2 == pytest.approx(100.0)
        assert len(result.slices) == 1

    def test_a_run_crossing_one_boundary_is_charged_at_both_intensities(self):
        """The whole argument of the project, in one assertion.

        10:20 to 10:40 straddles 10:30. Twenty minutes total, 10 in each period, so the
        energy splits evenly: 0.5 kWh * 100 + 0.5 kWh * 500 = 300 gCO2. Charging the whole
        run at the starting period's 100 would report 100 — a third of the truth.
        """
        result = integrate_emissions(
            start=ts(10, 20),
            end=ts(10, 40),
            energy_kwh=1.0,
            intensity={ts(10): 100.0, ts(10, 30): 500.0},
        )

        assert result.total_gco2 == pytest.approx(300.0)

    def test_integration_differs_from_multiplying_by_a_mean(self):
        """A regression guard on the design, not on an implementation detail.

        Here the two agree only because the energy happens to be uniform across equal
        slices; make the slices unequal and they diverge. This test pins the unequal case
        so that "just multiply by the average" can never quietly return.
        """
        intensity = {ts(17): 100.0, ts(17, 30): 500.0}
        # 17:00 to 17:40: 30 min at 100, 10 min at 500. Shares 3/4 and 1/4.
        # 1.0 * (0.75*100 + 0.25*500) = 75 + 125 = 200 gCO2.
        result = integrate_emissions(
            start=ts(17), end=ts(17, 40), energy_kwh=1.0, intensity=intensity
        )

        naive_mean = (100.0 + 500.0) / 2  # 300 — what averaging would have said

        assert result.total_gco2 == pytest.approx(200.0)
        assert result.total_gco2 != pytest.approx(naive_mean)

    def test_a_zero_length_run_emits_nothing(self):
        result = integrate_emissions(start=ts(10), end=ts(10), energy_kwh=5.0, intensity={})

        assert result.total_gco2 == 0.0
        assert result.slices == ()

    def test_an_end_before_start_is_refused(self):
        with pytest.raises(ValueError, match="precedes start"):
            integrate_emissions(start=ts(11), end=ts(10), energy_kwh=1.0, intensity={})

    def test_naive_timestamps_are_refused(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            integrate_emissions(
                start=datetime(2026, 7, 1, 10),  # noqa: DTZ001 — the point of the test
                end=ts(11),
                energy_kwh=1.0,
                intensity={},
            )


class TestMissingObservations:
    """A gap must fail loudly. This is the honesty boundary of the whole results chapter."""

    def test_a_missing_period_raises_rather_than_being_skipped(self):
        # 10:30 is absent. Skipping it would report 100 gCO2 for a run that emitted more,
        # and nothing downstream would know the figure was partial.
        with pytest.raises(DataQualityError, match="missing"):
            integrate_emissions(
                start=ts(10),
                end=ts(11),
                energy_kwh=2.0,
                intensity={ts(10): 100.0},
            )

    def test_the_error_says_which_period_is_missing(self):
        with pytest.raises(DataQualityError) as excinfo:
            integrate_emissions(
                start=ts(10),
                end=ts(11, 30),
                energy_kwh=1.0,
                intensity={ts(10): 100.0},
            )

        # Two gaps (10:30 and 11:00), and the message names the first — enough to go and
        # backfill it without re-running anything.
        assert excinfo.value.context["missing_periods"] == 2
        assert excinfo.value.context["first_missing"] == ts(10, 30).isoformat()


class TestCounterfactual:
    def test_it_integrates_from_the_submission_moment(self):
        """Run-on-arrival at 18:00 for one hour: 1 kWh * 400 + ... over two half hours.

        0.5 kWh * 400 + 0.5 kWh * 360 = 200 + 180 = 380 gCO2.
        """
        result = counterfactual_emissions(
            submitted_at=ts(18),
            duration_h=1.0,
            energy_kwh=1.0,
            intensity={ts(18): 400.0, ts(18, 30): 360.0},
        )

        assert result.total_gco2 == pytest.approx(380.0)
        assert result.slices[0][0] == ts(18)

    def test_it_uses_observed_intensity_so_the_saving_is_falsifiable(self):
        """ARCHITECTURE §8's rule, pinned by signature rather than by comment.

        `counterfactual_emissions` takes a single intensity mapping and the caller supplies
        observed values. There is deliberately no forecast parameter: a saving computed
        against a prediction cannot be checked by anyone, including us.
        """
        params = set(inspect.signature(counterfactual_emissions).parameters)

        assert params == {"submitted_at", "duration_h", "energy_kwh", "intensity"}


class TestAvoidedEmissions:
    def test_deferring_into_a_cleaner_window_shows_a_saving(self):
        # Submitted into the 18:00 peak (400), scheduled into the 03:00 trough (100),
        # 1 kWh either way: 400 - 100 = 300 gCO2 avoided.
        counterfactual = integrate_emissions(
            start=ts(18),
            end=ts(19),
            energy_kwh=1.0,
            intensity={ts(18): 400.0, ts(18, 30): 400.0},
        )
        actual = integrate_emissions(
            start=ts(3),
            end=ts(4),
            energy_kwh=1.0,
            intensity={ts(3): 100.0, ts(3, 30): 100.0},
        )

        assert avoided_gco2(counterfactual, actual) == pytest.approx(300.0)

    def test_a_worse_outcome_reports_a_negative_saving(self):
        """The test that keeps the results chapter honest.

        The scheduler defers on a *forecast*, and forecasts are wrong sometimes. When a job
        lands in a window dirtier than the moment it arrived, the avoided figure is
        negative and stays negative. Clamping it at zero would turn the aggregate into a
        sum of successes with the failures deleted — which is how a modest real saving
        becomes an impressive fictional one.
        """
        counterfactual = integrate_emissions(
            start=ts(3),
            end=ts(4),
            energy_kwh=1.0,
            intensity={ts(3): 100.0, ts(3, 30): 100.0},
        )
        actual = integrate_emissions(
            start=ts(18),
            end=ts(19),
            energy_kwh=1.0,
            intensity={ts(18): 400.0, ts(18, 30): 400.0},
        )

        assert avoided_gco2(counterfactual, actual) == pytest.approx(-300.0)

    def test_an_unmoved_job_avoids_nothing(self):
        breakdown = integrate_emissions(
            start=ts(10),
            end=ts(11),
            energy_kwh=1.0,
            intensity={ts(10): 200.0, ts(10, 30): 200.0},
        )

        assert avoided_gco2(breakdown, breakdown) == 0.0


class TestBreakdown:
    def test_mean_intensity_of_a_zero_energy_run_is_zero_not_a_crash(self):
        # Reachable: a job whose duration rounds to nothing. A ZeroDivisionError inside a
        # reporting path would take down a request that had already succeeded.
        assert EmissionsBreakdown(total_gco2=0.0, energy_kwh=0.0, slices=()).mean_intensity == 0.0

    def test_slice_gco2_sums_to_the_total(self):
        result = integrate_emissions(
            start=ts(10, 15),
            end=ts(11, 45),
            energy_kwh=1.0,
            intensity={
                ts(10): 100.0,
                ts(10, 30): 200.0,
                ts(11): 300.0,
                ts(11, 30): 400.0,
            },
        )

        assert sum(gco2 for _, _, _, gco2 in result.slices) == pytest.approx(result.total_gco2)
