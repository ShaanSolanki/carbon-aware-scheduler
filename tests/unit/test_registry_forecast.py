"""Model registry, caching, and the inference degradation path (T2.5).

The DoD is `TestDegradation`: with weather unavailable, inference still returns
predictions, **and the result says which variant produced them**. That second half is
the part that matters — a degraded forecast is useful, but one indistinguishable from a
healthy forecast is a trap, because the accuracy it is being trusted with is different.

Models are trained on a small synthetic dataset rather than loaded from the real
artifacts: the registry's job is resolution, caching and fallback, none of which depend
on the model being good.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from cas.forecast import conformal
from cas.forecast.conformal import ConformalAdjustment
from cas.forecast.dataset import Dataset
from cas.forecast.features import FEATURE_NAMES, HistoryWindow, WeatherForecast
from cas.forecast.model import VARIANT_FULL, VARIANT_NO_WEATHER, save, train
from cas.forecast.registry import (
    MIN_WEATHER_COVERAGE,
    ModelRegistry,
    choose_variant,
    current_slot,
    forecast_with_fallback,
    horizon_targets,
    predict,
)

REGION = "UK"
ISSUED = datetime(2026, 7, 1, 12, tzinfo=UTC)
PERIOD = timedelta(minutes=30)


def synthetic_dataset(*, region: str = REGION) -> Dataset:
    """A small learnable dataset, local to this file on purpose.

    `test_model.py` has its own; importing across test modules would couple two suites
    through a helper neither owns, and this one only needs to be trainable — the
    registry's job is resolution, caching and fallback, none of which depend on the
    model being any good.
    """
    dataset = Dataset(region=region)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for issue_index in range(120):
        issued = base + timedelta(hours=3 * issue_index)
        for horizon in range(1, 9):
            target = issued + timedelta(hours=horizon * 6)
            label = 100.0 + 40.0 * ((target.hour % 12) / 12.0) + horizon * 0.5
            dataset.rows.append(
                [
                    float(horizon * 6)
                    if name == "horizon_h"
                    else label - 5.0
                    if name.startswith(("lag_", "roll_"))
                    else float(target.weekday())
                    for name in FEATURE_NAMES
                ]
            )
            dataset.labels.append(label)
            dataset.issued_at.append(issued)
            dataset.target_ts.append(target)
    return dataset


def history(hours: int = 200) -> HistoryWindow:
    series = {}
    ts = ISSUED - timedelta(hours=hours)
    while ts < ISSUED:
        series[ts] = 150.0 + (ts.hour % 7)
        ts += PERIOD
    return HistoryWindow(region=REGION, issued_at=ISSUED, series=series)


def weather(*, hours: int = 48, gap_after: int | None = None) -> WeatherForecast:
    """Weather covering `hours` ahead, optionally truncated after `gap_after`."""
    wind: dict[datetime, float | None] = {}
    solar: dict[datetime, float | None] = {}
    temp: dict[datetime, float | None] = {}
    for offset in range(hours + 1):
        if gap_after is not None and offset > gap_after:
            break
        hour = (ISSUED + timedelta(hours=offset)).replace(minute=0, second=0, microsecond=0)
        wind[hour] = 6.0
        solar[hour] = 250.0
        temp[hour] = 17.0
    return WeatherForecast(region=REGION, wind_mps=wind, solar_wm2=solar, temp_c=temp)


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    """A registry holding both variants at one version."""
    dataset = synthetic_dataset(region=REGION)
    for variant in (VARIANT_FULL, VARIANT_NO_WEATHER):
        save(train(dataset, seed=42, variant=variant), tmp_path, "20260805T1200-seed42")
    return ModelRegistry(tmp_path)


@pytest.fixture
def full_only(tmp_path: Path) -> ModelRegistry:
    dataset = synthetic_dataset(region=REGION)
    save(train(dataset, seed=42, variant=VARIANT_FULL), tmp_path, "20260805T1200-seed42")
    return ModelRegistry(tmp_path)


class TestDegradation:
    """**The DoD.** Weather down, predictions still returned, variant reported."""

    def test_a_forecast_still_comes_back_with_no_weather_at_all(self, registry: ModelRegistry):
        targets = horizon_targets(ISSUED, 24)

        result = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=WeatherForecast.empty(REGION),
            targets=targets,
        )

        assert len(result.predictions) == len(targets)
        assert all(prediction.q50 > 0 for prediction in result.predictions)

    def test_the_result_names_the_variant_that_served_it(self, registry: ModelRegistry):
        """The half of the DoD that matters.

        A degraded forecast is useful. One that looks identical to a healthy forecast is
        a trap: whoever consumes it is trusting an accuracy it does not have.
        """
        healthy = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=weather(),
            targets=horizon_targets(ISSUED, 24),
        )
        degraded = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=WeatherForecast.empty(REGION),
            targets=horizon_targets(ISSUED, 24),
        )

        assert healthy.model_variant == VARIANT_FULL
        assert not healthy.degraded
        assert degraded.model_variant == VARIANT_NO_WEATHER
        assert degraded.degraded
        assert degraded.degradation_reason is not None
        assert "weather" in degraded.degradation_reason

    def test_the_fallback_is_logged_at_warning(self, registry: ModelRegistry):
        # Degraded but handled (CONVENTIONS §6). Silent degradation is the failure mode.
        with capture_logs() as logs:
            forecast_with_fallback(
                registry=registry,
                region=REGION,
                history=history(),
                weather=WeatherForecast.empty(REGION),
                targets=horizon_targets(ISSUED, 24),
            )

        events = [entry for entry in logs if entry["event"] == "registry.degraded_to_no_weather"]
        assert len(events) == 1
        assert events[0]["log_level"] == "warning"

    def test_partial_weather_is_withheld_rather_than_passed_through(self, registry: ModelRegistry):
        """Once degraded, the no-weather model gets NO weather.

        Feeding it the partial columns it was never trained on would be worse than
        feeding it none: the variant exists precisely to operate without them.
        """
        targets = horizon_targets(ISSUED, 48)

        result = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=weather(gap_after=4),  # ~10% of a 48h horizon
            targets=targets,
        )

        assert result.model_variant == VARIANT_NO_WEATHER
        assert result.degraded

    def test_a_missing_variant_falls_back_to_the_other_one(self, full_only: ModelRegistry):
        """A `full`-only registry must still answer when weather is gone.

        Refusing would let a missing training run stop inference, which is the opposite
        of what a degradation path is for.
        """
        result = forecast_with_fallback(
            registry=full_only,
            region=REGION,
            history=history(),
            weather=WeatherForecast.empty(REGION),
            targets=horizon_targets(ISSUED, 12),
        )

        assert result.model_variant == VARIANT_FULL
        assert result.degraded
        assert result.degradation_reason is not None
        assert "no no_weather model available" in result.degradation_reason


class TestVariantChoice:
    def test_full_weather_coverage_keeps_the_full_model(self):
        variant, reason = choose_variant(weather(), horizon_targets(ISSUED, 24))

        assert variant == VARIANT_FULL
        assert reason is None

    def test_a_single_missing_hour_does_not_flip_the_variant(self):
        """Coverage, not presence.

        Swapping models over one missing hour in 48 would make the served variant flap
        between requests, and every consumer would see accuracy change for no reason.
        """
        targets = horizon_targets(ISSUED, 48)
        thin = weather(gap_after=46)

        variant, reason = choose_variant(thin, targets)

        assert variant == VARIANT_FULL
        assert reason is None

    def test_coverage_below_the_floor_degrades(self):
        targets = horizon_targets(ISSUED, 48)

        variant, reason = choose_variant(weather(gap_after=10), targets)

        assert variant == VARIANT_NO_WEATHER
        assert reason is not None
        assert f"{MIN_WEATHER_COVERAGE:.0%}" in reason

    def test_the_decision_is_made_from_coverage_not_from_an_exception(self):
        """A weather source can succeed and still return a short series.

        The collector being behind looks exactly like that, and a try/except around the
        fetch would never notice — the `full` model would quietly get NaN for most of
        its weather columns.
        """
        targets = horizon_targets(ISSUED, 48)
        # A successful-looking forecast that covers a quarter of the horizon.
        variant, reason = choose_variant(weather(gap_after=12), targets)

        assert variant == VARIANT_NO_WEATHER
        assert reason is not None and "covers only" in reason


class TestCalibrationIsServed:
    def test_a_stored_adjustment_widens_the_served_interval(self, registry: ModelRegistry):
        """The point of persisting the adjustment (T2.4 → T2.5).

        Serving the raw interval would hand the Safety Guard the 65%-coverage band the
        gate rejected: the evaluation would be honest and the deployment would not.
        """
        targets = horizon_targets(ISSUED, 6)
        before = predict(
            loaded=registry.load(REGION, VARIANT_FULL),
            history=history(),
            weather=weather(),
            targets=targets,
        )

        adjustment = ConformalAdjustment(
            lower_offset=5.0,
            upper_offset=20.0,
            target_coverage=0.8,
            calibration_n=1000,
            calibration_start=ISSUED.isoformat(),
            calibration_end=ISSUED.isoformat(),
            raw_coverage=0.65,
            raw_below_q10=0.08,
            raw_above_q90=0.27,
        )
        conformal.save(adjustment, registry.directory(REGION, VARIANT_FULL, "20260805T1200-seed42"))
        registry.clear()

        after = predict(
            loaded=registry.load(REGION, VARIANT_FULL),
            history=history(),
            weather=weather(),
            targets=targets,
        )

        assert after[0].q10 == pytest.approx(before[0].q10 - 5.0)
        assert after[0].q90 == pytest.approx(before[0].q90 + 20.0)
        # The point forecast must not move: it calibrates the interval, and shifting q50
        # would change an accuracy number measured without it.
        assert after[0].q50 == pytest.approx(before[0].q50)

    def test_a_missing_calibration_is_reported_separately_from_a_variant_fallback(
        self, registry: ModelRegistry
    ):
        """Two flags, because they weaken different guarantees.

        A freshly trained model has no adjustment, so its *interval* is the raw one the
        gate rejected — but its *accuracy* is the healthy `full` variant. Merging both
        into one boolean would tell a caller something is wrong without saying which of
        its two guarantees is weaker, and the remedies differ: retrain, versus backtest.
        """
        result = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=weather(),
            targets=horizon_targets(ISSUED, 6),
        )

        assert result.model_variant == VARIANT_FULL
        assert not result.degraded  # accuracy path is fine
        assert not result.calibrated  # interval path is not
        assert not result.healthy
        assert any("uncalibrated" in caveat for caveat in result.caveats)

    def test_both_problems_at_once_are_both_reported(self, registry: ModelRegistry):
        result = forecast_with_fallback(
            registry=registry,
            region=REGION,
            history=history(),
            weather=WeatherForecast.empty(REGION),
            targets=horizon_targets(ISSUED, 6),
        )

        assert len(result.caveats) == 2  # neither hides the other

    def test_an_unreadable_adjustment_is_a_miss_not_a_crash(self, registry: ModelRegistry):
        directory = registry.directory(REGION, VARIANT_FULL, "20260805T1200-seed42")
        (directory / conformal.FILENAME).write_text("not json", encoding="utf-8")
        registry.clear()

        loaded = registry.load(REGION, VARIANT_FULL)

        assert loaded.adjustment is None  # degraded, not broken


class TestResolutionAndCaching:
    def test_latest_resolves_to_the_newest_version(self, tmp_path: Path):
        dataset = synthetic_dataset(region=REGION)
        for version in ("20260801T0900-seed42", "20260805T1200-seed42"):
            save(train(dataset, seed=42), tmp_path, version)
        registry = ModelRegistry(tmp_path)

        # Version strings sort chronologically by construction (T2.3) — the reason that
        # format was chosen over a counter.
        assert registry.latest_version(REGION, VARIANT_FULL) == "20260805T1200-seed42"
        assert registry.load(REGION, VARIANT_FULL).version == "20260805T1200-seed42"

    def test_a_second_load_comes_from_cache(self, registry: ModelRegistry):
        # A scheduler tick reloading three model files every 60 seconds would spend its
        # budget on I/O for files that cannot change under a version.
        first = registry.load(REGION, VARIANT_FULL)
        second = registry.load(REGION, VARIANT_FULL)

        assert first is second

    def test_clearing_the_cache_forces_a_reload(self, registry: ModelRegistry):
        first = registry.load(REGION, VARIANT_FULL)
        registry.clear()

        assert registry.load(REGION, VARIANT_FULL) is not first

    def test_a_missing_region_fails_with_an_actionable_message(self, registry: ModelRegistry):
        with pytest.raises(FileNotFoundError, match="cas train"):
            registry.load("ZZ", VARIANT_FULL)

    def test_versions_are_empty_rather_than_raising_for_an_unknown_region(
        self, registry: ModelRegistry
    ):
        assert registry.versions("ZZ", VARIANT_FULL) == []


class TestTargetGrid:
    def test_targets_are_half_hourly_and_exclude_the_issue_instant(self):
        targets = horizon_targets(ISSUED, 2)

        # A "forecast" of the issue instant is a lookup, not a forecast.
        assert targets[0] == ISSUED + PERIOD
        assert targets[-1] == ISSUED + timedelta(hours=2)
        assert len(targets) == 4

    def test_the_slot_floors_to_the_settlement_period(self):
        # Every request inside the same half hour asks the same question, which is what
        # makes the T2.6 cache possible.
        assert current_slot(datetime(2026, 7, 1, 12, 17, tzinfo=UTC)) == datetime(
            2026, 7, 1, 12, 0, tzinfo=UTC
        )
        assert current_slot(datetime(2026, 7, 1, 12, 47, tzinfo=UTC)) == datetime(
            2026, 7, 1, 12, 30, tzinfo=UTC
        )

    def test_an_empty_target_list_predicts_nothing(self, registry: ModelRegistry):
        assert (
            predict(
                loaded=registry.load(REGION, VARIANT_FULL),
                history=history(),
                weather=weather(),
                targets=[],
            )
            == []
        )
