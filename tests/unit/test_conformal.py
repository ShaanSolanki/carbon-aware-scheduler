"""Split-conformal interval calibration (T2.4 remedy).

The property under test is the one the guarantee rests on: after fitting, each tail
carries the mass it is supposed to. The tests construct data whose correct answer is
known by arithmetic, because a calibration routine that is merely *plausible* is worth
nothing — the Safety Guard's margin comes from this interval (ARCHITECTURE §7).
"""

import math
from datetime import UTC, datetime

import pytest

from cas.forecast.conformal import (
    DEFAULT_TARGET_COVERAGE,
    ConformalAdjustment,
    fit,
)

START = datetime(2026, 6, 1, tzinfo=UTC)
END = datetime(2026, 6, 30, tzinfo=UTC)


def sample(
    *, n: int = 1000, below: int = 0, above: int = 0, spread: float = 10.0
) -> tuple[list[float], list[float], list[float]]:
    """`n` points with exactly `below` under q10 and `above` over q90.

    Everything else sits inside. Constructed so the correct offsets are computable by
    hand rather than by running the code and recording what it said.
    """
    q10 = [100.0] * n
    q90 = [200.0] * n
    actual: list[float] = []
    for index in range(n):
        if index < below:
            actual.append(100.0 - spread)  # under the lower bound by `spread`
        elif index < below + above:
            actual.append(200.0 + spread)  # over the upper bound by `spread`
        else:
            actual.append(150.0)
    return q10, q90, actual


def fitted(**kwargs: int | float) -> ConformalAdjustment:
    q10, q90, actual = sample(**kwargs)  # type: ignore[arg-type]
    adjustment = fit(q10=q10, q90=q90, actual=actual, start=START, end=END)
    assert adjustment is not None
    return adjustment


def coverage_after(adjustment: ConformalAdjustment, **kwargs: int | float) -> float:
    q10, q90, actual = sample(**kwargs)  # type: ignore[arg-type]
    inside = 0
    for lo, hi, value in zip(q10, q90, actual, strict=True):
        low, high = adjustment.apply(lo, hi)
        if low <= value <= high:
            inside += 1
    return inside / len(actual)


class TestTheGuarantee:
    def test_a_too_narrow_interval_is_widened_to_target_coverage(self):
        """The defect this exists to fix.

        30% of observations outside the interval — coverage 70% against a nominal 80%.
        After adjustment the same points must be covered at least 80% of the time.
        """
        adjustment = fitted(below=150, above=150)

        assert adjustment.raw_coverage == pytest.approx(0.70)
        assert coverage_after(adjustment, below=150, above=150) >= DEFAULT_TARGET_COVERAGE

    def test_the_adjustment_is_asymmetric_when_the_defect_is(self):
        """The real failure was one-sided: 27.2% above q90, 7.7% below q10.

        A single symmetric width would have to widen the lower bound too, which was
        already close to correct — and the Safety Guard's margin comes from this spread,
        so an interval wider than the evidence requires costs real deadline slack.
        """
        adjustment = fitted(below=20, above=250)

        assert adjustment.upper_offset > adjustment.lower_offset
        assert adjustment.upper_offset > 0

    def test_an_already_wide_interval_is_tightened(self):
        """A negative offset is a legitimate result.

        With only 2% of points outside, the interval is wider than the data supports.
        Clamping offsets at zero would leave it permanently loose.
        """
        adjustment = fitted(below=10, above=10)

        assert adjustment.raw_coverage == pytest.approx(0.98)
        assert adjustment.lower_offset < 0
        assert adjustment.upper_offset < 0

    def test_a_correctly_calibrated_interval_is_barely_moved(self):
        # 10% each side already. The adjustment should be near zero rather than
        # wandering because it was asked to do something.
        adjustment = fitted(below=100, above=100, spread=1.0)

        assert abs(adjustment.lower_offset) <= 1.0
        assert abs(adjustment.upper_offset) <= 1.0

    def test_the_finite_sample_correction_is_conservative(self):
        """`ceil((n + 1) * level)`, not the plain empirical quantile.

        The `+1` is what turns an asymptotic statement into a finite-sample coverage
        guarantee. It biases the offset slightly outward, which is the correct direction
        for a safety input: erring wide costs slack, erring narrow costs a deadline.
        """
        adjustment = fitted(n=100, below=15, above=15)

        assert coverage_after(adjustment, n=100, below=15, above=15) >= DEFAULT_TARGET_COVERAGE


class TestGuards:
    def test_a_calibration_set_too_small_to_fit_returns_nothing(self):
        """Better no adjustment than one fitted to a handful of points.

        Two tail quantiles from five observations would add noise while looking like
        rigour, so `fit` declines and the raw interval is reported as-is.
        """
        q10, q90, actual = sample(n=5)

        assert fit(q10=q10, q90=q90, actual=actual, start=START, end=END) is None

    def test_mismatched_input_lengths_are_refused(self):
        with pytest.raises(ValueError, match="same length"):
            fit(q10=[1.0, 2.0], q90=[3.0], actual=[2.0], start=START, end=END)

    def test_an_impossible_target_coverage_is_refused(self):
        q10, q90, actual = sample()

        with pytest.raises(ValueError, match="target_coverage"):
            fit(q10=q10, q90=q90, actual=actual, start=START, end=END, target_coverage=1.0)

    def test_the_bounds_never_come_out_inverted(self):
        """The one pathological case worth guarding.

        A large negative lower offset against a tight raw interval could otherwise put
        the lower bound above the upper — which is not a narrow interval, it is
        nonsense, and everything downstream would treat it as a real band.
        """
        adjustment = ConformalAdjustment(
            lower_offset=-100.0,
            upper_offset=-100.0,
            target_coverage=0.8,
            calibration_n=1000,
            calibration_start=START.isoformat(),
            calibration_end=END.isoformat(),
            raw_coverage=1.0,
            raw_below_q10=0.0,
            raw_above_q90=0.0,
        )

        low, high = adjustment.apply(100.0, 110.0)

        assert low <= high


class TestProvenance:
    def test_it_records_what_was_wrong_not_only_the_fix(self):
        """The report shows both numbers, so the defect stays visible.

        A conformal adjustment that silently replaced a bad coverage figure would hide
        exactly the problem it exists to correct.
        """
        adjustment = fitted(below=150, above=150)

        assert adjustment.raw_coverage == pytest.approx(0.70)
        assert adjustment.raw_below_q10 == pytest.approx(0.15)
        assert adjustment.raw_above_q90 == pytest.approx(0.15)
        assert adjustment.calibration_n == 1000
        assert adjustment.calibration_start.startswith("2026-06-01")

    def test_the_description_names_the_direction_of_each_offset(self):
        adjustment = fitted(below=20, above=250)

        description = adjustment.describe()

        assert "lower bound" in description and "upper bound" in description
        assert "raw coverage" in description

    def test_it_serialises_for_the_metrics_file(self):
        # The adjustment is part of a reported result, so it has to land in
        # metrics.json alongside the coverage it produced.
        payload = fitted(below=150, above=150).to_dict()

        assert set(payload) >= {
            "lower_offset",
            "upper_offset",
            "target_coverage",
            "calibration_n",
            "raw_coverage",
        }
        assert all(not math.isnan(v) for v in (payload["lower_offset"], payload["upper_offset"]))
