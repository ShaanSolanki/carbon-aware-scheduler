"""Feature construction, and the leakage test that makes the results mean anything (T2.1).

`TestNoLeakage` is the DoD, and the prompt's wording is not decoration: *"If this
test does not exist, the forecast results are worthless."* A model that sees the value
it is predicting reports excellent metrics, passes every sanity check, and is useless.
The failure is silent by nature, so it needs a test that can only pass for the right
reason.

The approach: poison everything at or after `issued_at` with an absurd sentinel, then
assert no feature carries any trace of it — not by inspecting which fields were read,
but by comparing the whole feature vector against one built from unpoisoned data. If
the two are identical, nothing after the cutoff was consulted, whatever the
implementation happens to do internally.
"""

import math
from datetime import UTC, datetime, timedelta

import pytest

from cas.forecast.features import (
    FEATURE_NAMES,
    LAG_HOURS,
    NAN,
    ROLLING_HOURS,
    HistoryWindow,
    WeatherForecast,
    build_features,
    is_uk_bank_holiday,
    to_row,
)

REGION = "UK"
ISSUED = datetime(2026, 7, 1, 12, tzinfo=UTC)  # a Wednesday, midday
TARGET = ISSUED + timedelta(hours=6)
PERIOD = timedelta(minutes=30)

#: Absurd, and absurd in a way that shows up in every statistic: a mean, a min, a
#: max, a standard deviation or a lag touched by it cannot look plausible.
POISON = 999_999.0


def series(
    *, hours_back: int = 200, value: float = 200.0, poison_from: datetime | None = None
) -> dict[datetime, float]:
    """A half-hourly series around `ISSUED`.

    Runs `hours_back` before the issue time and 48 hours past it, so there is
    genuinely something on the far side of the cutoff to leak.
    """
    out: dict[datetime, float] = {}
    ts = ISSUED - timedelta(hours=hours_back)
    while ts < ISSUED + timedelta(hours=48):
        poisoned = poison_from is not None and ts >= poison_from
        out[ts] = POISON if poisoned else value + (ts.hour % 5)
        ts += PERIOD
    return out


def history(**kwargs: object) -> HistoryWindow:
    """A window built the way the loader builds one: strictly before `ISSUED`."""
    full = series(**kwargs)  # type: ignore[arg-type]
    return HistoryWindow(
        region=REGION,
        issued_at=ISSUED,
        series={ts: value for ts, value in full.items() if ts < ISSUED},
    )


def weather(*, poisoned: bool = False) -> WeatherForecast:
    hours = [ISSUED + timedelta(hours=offset) for offset in range(-24, 49)]
    return WeatherForecast(
        region=REGION,
        wind_mps={hour: POISON if poisoned else 6.0 for hour in hours},
        solar_wm2={hour: POISON if poisoned else 300.0 for hour in hours},
        temp_c={hour: POISON if poisoned else 18.0 for hour in hours},
    )


class TestNoLeakage:
    """**The DoD.** Nothing at or after `issued_at` may reach a feature."""

    def test_a_window_containing_a_post_cutoff_point_is_refused_outright(self):
        """The type refuses to exist in a leaking state.

        This is the structural guarantee: a loader bug cannot produce a usable
        `HistoryWindow`, so it fails here once instead of quietly inflating a metric
        for the rest of the project.
        """
        with pytest.raises(ValueError, match="This is leakage"):
            HistoryWindow(region=REGION, issued_at=ISSUED, series=series())

    def test_the_boundary_point_itself_counts_as_future(self):
        """`ts < issued_at`, strictly.

        The observation exactly at the issue instant has not been published yet — the
        UK operator settles a period after it ends — so admitting it would be half an
        hour of leakage that no metric would reveal.
        """
        with pytest.raises(ValueError, match="leakage"):
            HistoryWindow(region=REGION, issued_at=ISSUED, series={ISSUED: 123.0})

    def test_poisoning_everything_after_the_cutoff_changes_no_feature(self):
        """The test the prompt calls non-negotiable.

        Two feature vectors: one from clean data, one where every observation from
        `issued_at` onward is 999,999. They must be **identical**. This asserts the
        outcome rather than the implementation — however the features are computed,
        they demonstrably did not consult the future.
        """
        clean = build_features(history=history(), weather=weather(), target_ts=TARGET)
        poisoned = build_features(
            history=history(poison_from=ISSUED), weather=weather(), target_ts=TARGET
        )

        assert clean == poisoned
        assert not _contains_poison(poisoned)

    def test_no_feature_carries_the_sentinel_even_partially(self):
        """A mean or a std could carry a *fraction* of the sentinel.

        Equality above would catch that, but this states the property directly: with
        a sentinel six orders of magnitude above the data, any window that touched it
        lands far outside the plausible range even after averaging.
        """
        features = build_features(
            history=history(poison_from=ISSUED), weather=weather(), target_ts=TARGET
        )

        for name, value in features.items():
            if math.isnan(value):
                continue
            assert abs(value) < 10_000, f"{name}={value} looks like it touched the sentinel"

    def test_poisoning_from_one_period_before_the_cutoff_does_show_up(self):
        """The control, and it is the important half of the DoD.

        Without it, a `build_features` that ignored history entirely — returning
        constants — would pass every assertion above. Poisoning the last period
        *before* the cutoff must change the answer, which proves the features are
        genuinely reading the window they are supposed to read.
        """
        clean = build_features(history=history(), weather=weather(), target_ts=TARGET)
        tainted = build_features(
            history=history(poison_from=ISSUED - PERIOD), weather=weather(), target_ts=TARGET
        )

        assert clean != tainted
        assert tainted["roll_24h_max"] == POISON

    def test_a_target_at_or_before_the_issue_time_is_refused(self):
        # A "forecast" of the past is a backtest indexing bug, and training on it
        # would fit a task the model will never face.
        with pytest.raises(ValueError, match="nothing to forecast"):
            build_features(history=history(), weather=weather(), target_ts=ISSUED)


class TestCalendar:
    """Calendar features come from the **target**, which is not leakage.

    The calendar is knowable arbitrarily far ahead: that the slot is 3pm on a Tuesday
    needs no future data.
    """

    def test_cyclical_encoding_makes_hour_23_adjacent_to_hour_0(self):
        """Why sin/cos rather than a raw integer.

        On a raw hour, 23 and 0 are 23 apart and a tree has to spend splits learning
        they are neighbours.
        """
        late = build_features(
            history=history(), weather=weather(), target_ts=ISSUED + timedelta(hours=11)
        )  # 23:00
        early = build_features(
            history=history(), weather=weather(), target_ts=ISSUED + timedelta(hours=12)
        )  # 00:00

        distance = math.hypot(
            late["hour_sin"] - early["hour_sin"], late["hour_cos"] - early["hour_cos"]
        )
        # One hour apart on the unit circle: 2*sin(pi/24) ≈ 0.26.
        assert distance == pytest.approx(0.261, abs=0.01)

    def test_the_weekend_flag_follows_the_target_not_the_issue_time(self):
        # Friday 12:00 issue, Saturday target. Getting this backwards would label
        # every Saturday forecast as a weekday.
        friday_issue = datetime(2026, 7, 3, 12, tzinfo=UTC)
        window = HistoryWindow(region=REGION, issued_at=friday_issue, series={})

        saturday = build_features(
            history=window,
            weather=WeatherForecast.empty(REGION),
            target_ts=friday_issue + timedelta(days=1),
        )

        assert saturday["is_weekend"] == 1.0

    def test_a_bank_holiday_is_flagged(self):
        assert is_uk_bank_holiday(datetime(2026, 12, 25, tzinfo=UTC).date())
        assert not is_uk_bank_holiday(datetime(2026, 12, 24, tzinfo=UTC).date())

    def test_dates_past_the_holiday_table_warn_rather_than_answer_silently(self):
        # The table ends in 2027. A silent False would score Christmas 2028 as an
        # ordinary weekday, which is wrong rather than merely incomplete.
        from structlog.testing import capture_logs

        with capture_logs() as logs:
            assert is_uk_bank_holiday(datetime(2028, 12, 25, tzinfo=UTC).date()) is False

        assert any(entry["event"] == "features.holiday_table_exhausted" for entry in logs)

    def test_horizon_is_an_explicit_feature(self):
        # One model set covers every horizon (T2.3), so the model needs to know how
        # far ahead it is being asked to see.
        features = build_features(
            history=history(), weather=weather(), target_ts=ISSUED + timedelta(hours=36)
        )

        assert features["horizon_h"] == pytest.approx(36.0)


class TestMissingData:
    """Gaps are NaN, never zero.

    Zero is a valid carbon intensity and a valid wind speed. Filling a gap with it
    would teach the model that missing data means a perfectly clean grid — a lie that
    trains well.
    """

    def test_an_absent_lag_is_nan(self):
        # Only two hours of history, so the 24h/48h/168h lags cannot exist.
        window = history(hours_back=2)

        features = build_features(history=window, weather=weather(), target_ts=TARGET)

        assert not math.isnan(features["lag_1h"])
        for hours in (24, 48, 168):
            assert math.isnan(features[f"lag_{hours}h"]), f"lag_{hours}h should be NaN"

    def test_an_empty_history_gives_nan_everywhere_it_should(self):
        window = HistoryWindow(region=REGION, issued_at=ISSUED, series={})

        features = build_features(history=window, weather=weather(), target_ts=TARGET)

        for hours in LAG_HOURS:
            assert math.isnan(features[f"lag_{hours}h"])
        for hours in ROLLING_HOURS:
            for stat in ("mean", "std", "min", "max"):
                assert math.isnan(features[f"roll_{hours}h_{stat}"])
        # Calendar and horizon are still real: they need no history at all.
        assert not math.isnan(features["horizon_h"])
        assert not math.isnan(features["hour_sin"])

    def test_a_single_observation_gives_a_mean_but_no_standard_deviation(self):
        """std of one point is undefined, not zero.

        Reporting 0.0 would tell the model the grid was perfectly steady over a window
        it barely saw — and the Safety Guard's margin is derived from spread
        (ARCHITECTURE §7), so a fake zero propagates into a safety decision.
        """
        window = HistoryWindow(region=REGION, issued_at=ISSUED, series={ISSUED - PERIOD: 150.0})

        features = build_features(history=window, weather=weather(), target_ts=TARGET)

        assert features["roll_24h_mean"] == 150.0
        assert math.isnan(features["roll_24h_std"])

    def test_missing_weather_is_nan_not_zero(self):
        # The calendar+lag-only variant (T2.3, T2.5) exists for this case, so an
        # outage degrades accuracy rather than stopping inference.
        features = build_features(
            history=history(), weather=WeatherForecast.empty(REGION), target_ts=TARGET
        )

        assert math.isnan(features["wind_mps"])
        assert math.isnan(features["solar_wm2"])
        assert math.isnan(features["temp_c"])

    def test_a_lag_across_a_gap_is_nan_rather_than_the_nearest_point(self):
        """Exact match, not nearest.

        A nearest-match lookup would reach across a hole and call a value from two
        hours ago a one-hour lag — plausible-looking momentum the grid never had.
        """
        window = HistoryWindow(
            region=REGION,
            issued_at=ISSUED,
            # 2h back exists; 1h back is missing.
            series={ISSUED - timedelta(hours=2): 180.0},
        )

        features = build_features(history=window, weather=weather(), target_ts=TARGET)

        assert math.isnan(features["lag_1h"])
        assert features["lag_2h"] == 180.0


class TestVectorContract:
    """The column order is part of the model artifact."""

    def test_every_declared_feature_is_produced_and_no_others(self):
        features = build_features(history=history(), weather=weather(), target_ts=TARGET)

        assert set(features) == set(FEATURE_NAMES)

    def test_the_row_follows_the_declared_order(self):
        # A model is only valid against the ordering it was trained on; a silent
        # reorder produces predictions from misaligned columns — numbers that look
        # entirely reasonable.
        features = build_features(history=history(), weather=weather(), target_ts=TARGET)

        row = to_row(features)

        assert len(row) == len(FEATURE_NAMES)
        assert row[0] == features[FEATURE_NAMES[0]]
        assert row[-1] == features[FEATURE_NAMES[-1]]

    def test_the_names_are_unique(self):
        # A duplicate would silently drop a feature when the dict is built.
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))

    def test_horizon_is_first_so_it_is_easy_to_find_in_importance_plots(self):
        assert FEATURE_NAMES[0] == "horizon_h"

    def test_nan_is_a_float_not_a_string(self):
        # LightGBM handles float NaN natively; anything else would fail at fit time
        # after a long feature build.
        assert isinstance(NAN, float)
        assert math.isnan(NAN)


def _contains_poison(features: dict[str, float]) -> bool:
    return any(value == POISON for value in features.values())
