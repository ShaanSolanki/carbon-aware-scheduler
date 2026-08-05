"""Model registry and the inference degradation path (T2.5, M2).

Two jobs, and the second is the interesting one.

**Load by version, cached.** Boosters are deserialised once per process and kept. A
scheduler tick that reloaded three model files from disk every 60 seconds would spend
most of its budget on I/O, and the files never change under a version.

**Fall back automatically when weather is unavailable.** This is the inference-side
partner of T1.6's degradation ladder. If the weather a forecast needs is missing — the
source is down, or the collector has not caught up — the `full` model would receive NaN
for its weather columns. LightGBM would happily produce a number, and that number would
be a `full` model operating outside the conditions it was trained for. The
`no_weather` variant was trained for exactly this, so the registry uses it and **says
which variant answered**.

That last part is not decoration. A degraded forecast is still useful; a degraded
forecast that looks identical to a healthy one is a trap, because the accuracy it is
being trusted with is different.

**The served interval is the calibrated one.** Whatever conformal adjustment a backtest
fitted (T2.4) is loaded from the model directory and applied. Serving the raw interval
would hand the Safety Guard the 65%-coverage band that the gate rejected — the
evaluation would be honest and the deployment would not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow
from cas.forecast import conformal
from cas.forecast.baselines import Prediction
from cas.forecast.conformal import ConformalAdjustment
from cas.forecast.features import (
    HistoryWindow,
    WeatherForecast,
    build_features,
    to_row,
)
from cas.forecast.model import VARIANT_FULL, VARIANT_NO_WEATHER, ModelMetadata, QuantileModels
from cas.forecast.model import load as load_models

log = get_logger(__name__)

#: Below this share of weather-covered targets, the `full` model is operating outside
#: its training conditions and the degraded variant is used instead. Not zero: a single
#: missing hour in a 48-hour horizon is noise, and swapping models over it would make
#: the served variant flap.
MIN_WEATHER_COVERAGE = 0.80


@dataclass(frozen=True)
class LoadedModel:
    """A model set plus the calibration that makes its interval usable."""

    models: QuantileModels
    version: str
    adjustment: ConformalAdjustment | None

    @property
    def variant(self) -> str:
        return self.models.variant

    @property
    def metadata(self) -> ModelMetadata:
        return self.models.metadata

    @property
    def calibrated(self) -> bool:
        return self.adjustment is not None


@dataclass
class ForecastResult:
    """A forecast and an honest account of how it was produced.

    **Two independent health flags, deliberately not merged.** They degrade different
    things and different consumers care about different ones:

    * `degraded` — the model variant fell back because weather was unavailable. This
      affects the **point forecast's accuracy**, which is what the scheduler optimises
      against.
    * `calibrated` — whether a conformal adjustment is being applied. This affects the
      **interval**, which is what the Deadline Safety Guard derives its margin from
      (ARCHITECTURE §7).

    A single boolean would tell a caller something is wrong without saying which of its
    two guarantees is weaker, and the two have different remedies: retrain, versus run a
    backtest.
    """

    region: str
    issued_at: datetime
    model_variant: str
    model_version: str
    #: The interval is conformal-adjusted (T2.4). False means the raw interval is being
    #: served — the one the calibration gate rejected at 65% coverage.
    calibrated: bool
    predictions: list[Prediction] = field(default_factory=list)
    #: The variant fell back. Accuracy path only.
    degraded: bool = False
    degradation_reason: str | None = None

    @property
    def healthy(self) -> bool:
        """Neither guarantee is weakened."""
        return not self.degraded and self.calibrated

    @property
    def caveats(self) -> list[str]:
        """Everything a consumer should know, in one place.

        So an API response or a log line cannot report one problem and forget the other.
        """
        notes: list[str] = []
        if self.degraded and self.degradation_reason:
            notes.append(f"degraded accuracy: {self.degradation_reason}")
        if not self.calibrated:
            notes.append(
                "interval is uncalibrated: no conformal adjustment stored for this model, "
                "so the q10-q90 band is the raw one — run `cas backtest` to calibrate"
            )
        return notes

    @property
    def horizon_h(self) -> float:
        if not self.predictions:
            return 0.0
        return (self.predictions[-1].target_ts - self.issued_at).total_seconds() / 3600.0


class ModelRegistry:
    """Resolves and caches model artifacts under a root directory."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._cache: dict[tuple[str, str, str], LoadedModel] = {}

    def directory(self, region: str, variant: str, version: str) -> Path:
        return self._root / region / variant / version

    def versions(self, region: str, variant: str) -> list[str]:
        """Available versions, oldest first.

        Sorted lexically, which is chronological because `version_for` formats
        timestamps that way (T2.3) — the reason that format was chosen.
        """
        directory = self._root / region / variant
        if not directory.is_dir():
            return []
        return sorted(child.name for child in directory.iterdir() if child.is_dir())

    def latest_version(self, region: str, variant: str) -> str | None:
        versions = self.versions(region, variant)
        return versions[-1] if versions else None

    def load(self, region: str, variant: str, version: str | None = None) -> LoadedModel:
        """Load a model set, from cache when already read.

        `version=None` means latest. Resolved to a concrete version before caching, so
        "latest" cannot silently serve a stale entry after a new model is trained.
        """
        resolved = version or self.latest_version(region, variant)
        if resolved is None:
            raise FileNotFoundError(
                f"no {variant} model for {region} under {self._root}. Run `cas train` first."
            )

        key = (region, variant, resolved)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        directory = self.directory(region, variant, resolved)
        boosters, metadata = load_models(directory)
        adjustment = conformal.load(directory)
        if adjustment is None:
            # Not an error, but worth a line: an uncalibrated interval is the one the
            # T2.4 gate rejected, and the Safety Guard consumes it.
            log.warning(
                "registry.model_not_calibrated",
                region=region,
                variant=variant,
                version=resolved,
                effect="the raw interval will be served; run `cas backtest` to calibrate",
            )

        loaded = LoadedModel(
            models=QuantileModels(
                region=metadata.region,
                variant=metadata.variant,
                boosters=boosters,
                metadata=metadata,
            ),
            version=resolved,
            adjustment=adjustment,
        )
        self._cache[key] = loaded
        log.info(
            "registry.model_loaded",
            region=region,
            variant=variant,
            version=resolved,
            calibrated=loaded.calibrated,
        )
        return loaded

    def clear(self) -> None:
        """Drop the in-memory cache. For tests, and for a reload signal later."""
        self._cache.clear()


def predict(
    *,
    loaded: LoadedModel,
    history: HistoryWindow,
    weather: WeatherForecast,
    targets: list[datetime],
) -> list[Prediction]:
    """Forecasts for `targets`, with the calibrated interval applied.

    The adjustment is applied to q10/q90 and never to q50: it calibrates the *interval*,
    and moving the point forecast would change an accuracy number that was measured
    without it (D-026).
    """
    if not targets:
        return []

    rows = [
        to_row(build_features(history=history, weather=weather, target_ts=target))
        for target in targets
    ]
    quantiles = loaded.models.quantile_predictions(rows)

    predictions: list[Prediction] = []
    for index, target in enumerate(targets):
        q10 = quantiles[0.1][index]
        q50 = quantiles[0.5][index]
        q90 = quantiles[0.9][index]
        if loaded.adjustment is not None:
            q10, q90 = loaded.adjustment.apply(q10, q90)
        predictions.append(Prediction(target_ts=target, q50=q50, q10=q10, q90=q90))
    return predictions


def choose_variant(
    weather: WeatherForecast,
    targets: list[datetime],
    *,
    min_coverage: float = MIN_WEATHER_COVERAGE,
) -> tuple[str, str | None]:
    """Which variant to use, and why if it is the degraded one.

    Decided from how much of the horizon weather actually covers rather than from
    whether the weather source raised. A source can return successfully with a short
    series — the collector being behind looks exactly like that — and the `full` model
    would then be fed NaN for most of its weather columns.
    """
    if not targets:
        return VARIANT_FULL, None

    hours = {target.replace(minute=0, second=0, microsecond=0) for target in targets}
    covered = sum(1 for hour in hours if weather.wind_mps.get(hour) is not None)
    coverage = covered / len(hours)

    if coverage >= min_coverage:
        return VARIANT_FULL, None
    return VARIANT_NO_WEATHER, (
        f"weather covers only {coverage:.0%} of the horizon "
        f"({covered}/{len(hours)} hours), below the {min_coverage:.0%} floor"
    )


def forecast_with_fallback(
    *,
    registry: ModelRegistry,
    region: str,
    history: HistoryWindow,
    weather: WeatherForecast,
    targets: list[datetime],
    version: str | None = None,
) -> ForecastResult:
    """Forecast, degrading to the no-weather variant when weather is thin.

    Falls back a second time if the preferred variant is missing entirely — a `full`
    model that was never trained should not stop inference when a `no_weather` one
    exists. Both degradations are recorded on the result.
    """
    variant, reason = choose_variant(weather, targets)
    if reason is not None:
        log.warning(
            "registry.degraded_to_no_weather", region=region, reason=reason, variant=variant
        )
        # Withheld deliberately: passing partial weather to a model trained without it
        # would feed columns it never saw.
        weather = WeatherForecast.empty(region)

    try:
        loaded = registry.load(region, variant, version)
    except FileNotFoundError as exc:
        alternative = VARIANT_NO_WEATHER if variant == VARIANT_FULL else VARIANT_FULL
        log.warning(
            "registry.variant_missing",
            region=region,
            wanted=variant,
            falling_back_to=alternative,
            error=str(exc),
        )
        loaded = registry.load(region, alternative, version)
        if loaded.variant == VARIANT_NO_WEATHER:
            weather = WeatherForecast.empty(region)
        reason = (reason + "; " if reason else "") + f"no {variant} model available"

    predictions = predict(loaded=loaded, history=history, weather=weather, targets=targets)
    return ForecastResult(
        region=region,
        issued_at=history.issued_at,
        model_variant=loaded.variant,
        model_version=loaded.version,
        calibrated=loaded.calibrated,
        predictions=predictions,
        # `degraded` tracks the variant fallback only. A missing calibration is reported
        # through `calibrated`, because the two weaken different guarantees and have
        # different remedies.
        degraded=reason is not None,
        degradation_reason=reason,
    )


def horizon_targets(
    issued_at: datetime, horizon_h: int, *, step_minutes: int = 30
) -> list[datetime]:
    """The target grid a forecast request covers.

    Half-hourly to match storage granularity (ARCHITECTURE §4), starting one step after
    the issue time — a "forecast" of the issue instant is a lookup, not a forecast.
    """
    step = timedelta(minutes=step_minutes)
    end = issued_at + timedelta(hours=horizon_h)
    targets: list[datetime] = []
    target = issued_at + step
    while target <= end:
        targets.append(target)
        target += step
    return targets


def current_slot(moment: datetime | None = None, *, slot_minutes: int = 30) -> datetime:
    """The settlement slot `moment` falls in — the cache key for T2.6.

    Flooring to the slot is what makes a forecast cacheable: every request inside the
    same half hour is asking the same question, and re-running inference per request
    would burn CPU to produce identical numbers.
    """
    now = moment or utcnow()
    minute = (now.minute // slot_minutes) * slot_minutes
    return now.replace(minute=minute, second=0, microsecond=0)
