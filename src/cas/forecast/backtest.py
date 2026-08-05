"""Walk-forward backtest and the calibration gate (T2.4, RESULTS-CONTRACT §2).

Rolling-origin evaluation: for each issue time on a grid across the evaluation
window, forecast 1-48 hours ahead and compare against what actually happened. The
loop is **one issue at a time**, exactly as deployment works — the model, the three
baselines and the observed values are assembled per issue rather than as columns of a
matrix, because a matrix is where an off-by-one silently shifts a whole series.

**Calibration is a correctness gate, not a metric.** ARCHITECTURE §7 derives the
Deadline Safety Guard's margin from the quantile spread. If the q10-q90 interval
covers 55% of observations instead of 80%, the guard's margin is systematically too
small and the zero-violation guarantee is resting on the `MIN_MARGIN` floor rather
than on the model. So this reports coverage as a pass/fail against a tolerance, and
T2.4's DoD says to fix it before Phase 3 if it is far off.

**Training cut, stated once.** The model is trained once on data before the evaluation
window and never retrained inside it — a *fixed pre-eval cut* rather than periodic
retraining. That is the pessimistic choice: a deployed system would retrain weekly and
would therefore do somewhat better than these numbers on the later part of the window.
Saying so is more useful than claiming the optimistic version.

⚠️ The evaluation window must start after the model metadata's `train_end`, **not**
after the `--end` passed to `cas train`. Labels extend up to 48h past the last issue
time, so those two differ by two days, and using the flag would score training data
as if it were unseen. `run_backtest` refuses to start before `train_end`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.timeutil import ensure_utc
from cas.data.profile import load_profile
from cas.forecast import conformal
from cas.forecast.baselines import (
    PersistenceForecaster,
    Prediction,
    SeasonalAverageForecaster,
    load_official_forecast,
)
from cas.forecast.conformal import DEFAULT_CALIBRATION_FRACTION, ConformalAdjustment
from cas.forecast.features import WeatherForecast, build_features, to_row
from cas.forecast.loader import load_history, load_targets, load_weather_forecast
from cas.forecast.model import QuantileModels

log = get_logger(__name__)

#: Horizons RESULTS-CONTRACT §2 names explicitly.
REPORTED_HORIZONS: tuple[int, ...] = (6, 24, 48)

#: Nominal coverage of the q10-q90 interval.
NOMINAL_COVERAGE = 0.80

#: How far empirical coverage may sit from nominal before the gate fails. ±5 points
#: is tight enough that a systematically narrow interval is caught, and loose enough
#: not to fail on sampling noise over a few thousand points.
COVERAGE_TOLERANCE = 0.05

DEFAULT_ISSUE_STRIDE_H = 6
DEFAULT_MAX_HORIZON_H = 48

MODEL_NAME = "cas_lightgbm"


@dataclass(frozen=True)
class HorizonMetrics:
    horizon_h: int
    mae: float
    rmse: float
    n: int


@dataclass
class ForecasterMetrics:
    """Errors for one forecaster, overall and at the reported horizons."""

    name: str
    n: int
    mae: float
    rmse: float
    by_horizon: dict[int, HorizonMetrics] = field(default_factory=dict)
    #: How many of the evaluated targets this forecaster could speak to at all.
    #: Reported because the official baseline usually covers far fewer, and a metric
    #: over a different sample is not comparable to one over the full window.
    coverage_of_targets: float = 1.0


@dataclass
class Calibration:
    """Empirical coverage of the q10-q90 interval, and the gate's verdict."""

    n: int
    coverage: float
    nominal: float = NOMINAL_COVERAGE
    tolerance: float = COVERAGE_TOLERANCE
    #: Four bins, not a true PIT: with only three quantiles the full predictive CDF
    #: is unavailable, so this is the honest approximation — the share of observations
    #: below q10, between q10 and q50, between q50 and q90, and above q90. Expected
    #: proportions are 0.10 / 0.40 / 0.40 / 0.10.
    bins: dict[str, float] = field(default_factory=dict)
    expected_bins: dict[str, float] = field(
        default_factory=lambda: {
            "below_q10": 0.10,
            "q10_to_q50": 0.40,
            "q50_to_q90": 0.40,
            "above_q90": 0.10,
        }
    )

    @property
    def passed(self) -> bool:
        return abs(self.coverage - self.nominal) <= self.tolerance

    @property
    def verdict(self) -> str:
        if self.passed:
            return f"PASS — {self.coverage:.1%} against a nominal {self.nominal:.0%}"
        direction = "too narrow" if self.coverage < self.nominal else "too wide"
        return (
            f"FAIL — {self.coverage:.1%} against a nominal {self.nominal:.0%}: the interval is "
            f"{direction}. The Safety Guard derives its margin from this spread "
            "(ARCHITECTURE §7), so this must be fixed before Phase 3."
        )


@dataclass
class BacktestReport:
    region: str
    model_variant: str
    model_seed: int
    model_train_end: str
    eval_start: str
    eval_end: str
    issue_stride_h: int
    issues_evaluated: int
    forecasters: dict[str, ForecasterMetrics] = field(default_factory=dict)
    #: Coverage of the **adjusted** interval — the gate.
    calibration: Calibration | None = None
    #: Coverage of the **raw** model interval over the same evaluation points. Kept so
    #: the report shows what was wrong, not only that it was fixed: a conformal
    #: adjustment that silently replaced a bad number would hide the defect it exists
    #: to correct.
    calibration_raw: Calibration | None = None
    #: The fitted adjustment itself, not a dict of it — the CLI persists this object
    #: beside the model so inference serves the same interval the gate measured.
    #: `asdict` flattens it for `metrics.json`.
    conformal: ConformalAdjustment | None = None

    @property
    def passed(self) -> bool:
        """The gate. Calibration is the only pass/fail condition here.

        Accuracy is a *result*, not a gate: a model that loses to a baseline is a
        finding to report (CONVENTIONS §10.2), whereas a mis-calibrated interval is a
        safety input that is wrong.
        """
        return self.calibration is not None and self.calibration.passed

    def beats(self, baseline: str, horizon: int) -> bool | None:
        """Whether the model's MAE is lower than `baseline`'s at `horizon`."""
        model = self.forecasters.get(MODEL_NAME)
        other = self.forecasters.get(baseline)
        if model is None or other is None:
            return None
        mine = model.by_horizon.get(horizon)
        theirs = other.by_horizon.get(horizon)
        if mine is None or theirs is None:
            return None
        return mine.mae < theirs.mae

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, default=str) + "\n"

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8", newline="\n")
        return path


@dataclass
class _Accumulator:
    """Running errors for one forecaster, so nothing is held in memory twice."""

    name: str
    absolute: list[float] = field(default_factory=list)
    squared: list[float] = field(default_factory=list)
    by_horizon: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    predicted_targets: int = 0

    def add(self, horizon_h: int, error: float) -> None:
        self.absolute.append(abs(error))
        self.squared.append(error * error)
        if horizon_h in REPORTED_HORIZONS:
            self.by_horizon.setdefault(horizon_h, []).append((abs(error), error * error))

    def finish(self, evaluated_targets: int) -> ForecasterMetrics:
        return ForecasterMetrics(
            name=self.name,
            n=len(self.absolute),
            mae=_mean(self.absolute),
            rmse=_mean(self.squared) ** 0.5 if self.squared else 0.0,
            by_horizon={
                horizon: HorizonMetrics(
                    horizon_h=horizon,
                    mae=_mean([a for a, _ in pairs]),
                    rmse=_mean([s for _, s in pairs]) ** 0.5 if pairs else 0.0,
                    n=len(pairs),
                )
                for horizon, pairs in sorted(self.by_horizon.items())
            },
            coverage_of_targets=(
                self.predicted_targets / evaluated_targets if evaluated_targets else 0.0
            ),
        )


async def run_backtest(
    session: AsyncSession,
    *,
    models: QuantileModels,
    region: str,
    eval_start: datetime,
    eval_end: datetime,
    issue_stride_h: int = DEFAULT_ISSUE_STRIDE_H,
    max_horizon_h: int = DEFAULT_MAX_HORIZON_H,
    calibration_fraction: float = DEFAULT_CALIBRATION_FRACTION,
) -> BacktestReport:
    """Evaluate the model and all three baselines over `[eval_start, eval_end)`.

    The window is split in two. The first `calibration_fraction` of issue times fits
    the conformal interval adjustment; the rest produces every reported number. The
    split exists because fitting the adjustment on the evaluation points would be
    calibrating on the test set — a subtler cousin of the leakage T2.1 prevents, and one
    that would make the reported coverage meaningless while looking rigorous.

    Refuses to start before the model's `train_end`, because that is the mistake this
    whole exercise cannot survive — and the two dates a caller is likely to confuse
    differ by two days, not by an obvious margin.
    """
    eval_start = ensure_utc(eval_start, name="eval_start")
    eval_end = ensure_utc(eval_end, name="eval_end")
    if eval_end <= eval_start:
        raise ValueError("eval_end must be after eval_start")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction must be in [0, 1), got {calibration_fraction}")

    train_end = datetime.fromisoformat(models.metadata.train_end)
    if eval_start < train_end:
        raise ValueError(
            f"eval_start {eval_start.isoformat()} is before the model's train_end "
            f"{train_end.isoformat()}. Labels extend up to {max_horizon_h}h past the last "
            "training issue, so this would score training data as unseen. Start after "
            "train_end, not after the --end passed to `cas train`."
        )

    observed = await load_targets(
        session, region, eval_start, eval_end + timedelta(hours=max_horizon_h)
    )
    if not observed:
        raise ValueError(f"no observations for {region} over the evaluation window")

    profile = await load_profile(session, region)

    step = timedelta(hours=issue_stride_h)
    all_issues = _issue_grid(eval_start, eval_end, step)
    calibration_issues, evaluation_issues = _interleaved_split(all_issues, calibration_fraction)
    if not evaluation_issues:
        raise ValueError(
            "the calibration split left no issue times to evaluate; widen the window or "
            "lower calibration_fraction"
        )

    # --- pass one: fit the conformal adjustment on held-out issues -------
    adjustment = None
    if calibration_issues:
        fitted = await _collect_intervals(
            session, models, region, calibration_issues, observed, max_horizon_h
        )
        adjustment = conformal.fit(
            q10=fitted[0],
            q90=fitted[1],
            actual=fitted[2],
            start=calibration_issues[0],
            end=calibration_issues[-1],
        )

    # --- pass two: score everything on the remaining issues -------------
    accumulators = {
        name: _Accumulator(name=name)
        for name in (MODEL_NAME, "persistence", "seasonal_average", "official")
    }
    raw = _IntervalTally()
    adjusted = _IntervalTally()
    evaluated_targets = 0
    issues = 0

    for issued_at in evaluation_issues:
        targets = _targets_at(issued_at, max_horizon_h, observed)
        if not targets:
            continue
        history = await load_history(session, region, issued_at)
        if not history.series:
            continue

        issues += 1
        evaluated_targets += len(targets)

        # --- our model -------------------------------------------------
        weather = (
            await load_weather_forecast(session, region, targets)
            if models.variant == "full"
            else WeatherForecast.empty(region)
        )
        rows = [
            to_row(build_features(history=history, weather=weather, target_ts=target))
            for target in targets
        ]
        quantiles = models.quantile_predictions(rows)

        for index, target in enumerate(targets):
            horizon = round((target - issued_at).total_seconds() / 3600)
            actual = observed[target]
            q10, q50, q90 = (
                quantiles[0.1][index],
                quantiles[0.5][index],
                quantiles[0.9][index],
            )
            accumulators[MODEL_NAME].add(horizon, q50 - actual)
            accumulators[MODEL_NAME].predicted_targets += 1

            raw.add(actual, q10, q50, q90)
            lo, hi = adjustment.apply(q10, q90) if adjustment else (q10, q90)
            adjusted.add(actual, lo, q50, hi)

        # --- baselines, through the same interface ---------------------
        official = await load_official_forecast(session, region, issued_at, targets)
        for forecaster in (
            PersistenceForecaster(history),
            SeasonalAverageForecaster(profile),
            official,
        ):
            _score(accumulators[forecaster.name], forecaster.predict(targets), observed, issued_at)

    report = BacktestReport(
        region=region,
        model_variant=models.variant,
        model_seed=models.metadata.seed,
        model_train_end=models.metadata.train_end,
        eval_start=eval_start.isoformat(),
        eval_end=eval_end.isoformat(),
        issue_stride_h=issue_stride_h,
        issues_evaluated=issues,
        forecasters={
            name: acc.finish(evaluated_targets)
            for name, acc in accumulators.items()
            if acc.absolute
        },
        calibration=adjusted.finish(),
        calibration_raw=raw.finish(),
        conformal=adjustment,
    )

    log.info(
        "backtest.done",
        region=region,
        calibration_issues=len(calibration_issues),
        evaluated_issues=issues,
        targets=evaluated_targets,
        raw_coverage=round(raw.finish().coverage, 4),
        adjusted_coverage=round(adjusted.finish().coverage, 4),
        calibration_passed=report.passed,
        model_mae=round(report.forecasters[MODEL_NAME].mae, 3),
    )
    return report


@dataclass
class _IntervalTally:
    """Running interval coverage, so raw and adjusted are counted the same way."""

    hits: int = 0
    n: int = 0
    bins: dict[str, int] = field(
        default_factory=lambda: {
            "below_q10": 0,
            "q10_to_q50": 0,
            "q50_to_q90": 0,
            "above_q90": 0,
        }
    )

    def add(self, actual: float, low: float, mid: float, high: float) -> None:
        self.n += 1
        if low <= actual <= high:
            self.hits += 1
        self.bins[_bin_of(actual, low, mid, high)] += 1

    def finish(self) -> Calibration:
        return Calibration(
            n=self.n,
            coverage=self.hits / self.n if self.n else 0.0,
            bins={key: count / self.n if self.n else 0.0 for key, count in self.bins.items()},
        )


def _interleaved_split(
    issues: list[datetime], fraction: float
) -> tuple[list[datetime], list[datetime]]:
    """Take every k-th issue for conformal calibration, not a leading block.

    **This was a chronological split and it did not work.** Fitting on the first 30% of
    the window (June) and evaluating on the rest (July) left coverage at 70.1% instead of
    80%, because split conformal's guarantee requires the calibration and evaluation
    samples to be *exchangeable* — and carbon intensity is seasonal, so a June residual
    distribution does not describe a July one. The offsets came out systematically too
    small for a more volatile evaluation period.

    Interleaving fixes the exchangeability problem: both sets now span the whole window
    with the same seasonal coverage.

    **Why this is not leakage.** The model is fixed before either set exists — trained
    entirely before `eval_start` — so nothing here fits model weights. What is fitted is
    two scalars, one per tail, from residuals the model has never seen. Interleaving
    would be wrong if the *model* were being fitted on adjacent points, because a
    neighbouring half-hour carries almost the same history; a single tail offset cannot
    memorise an individual evaluation point.
    """
    if fraction <= 0.0:
        return [], list(issues)
    stride = max(2, round(1.0 / fraction))
    calibration = issues[::stride]
    evaluation = [issue for index, issue in enumerate(issues) if index % stride != 0]
    return calibration, evaluation


def _issue_grid(start: datetime, end: datetime, step: timedelta) -> list[datetime]:
    grid: list[datetime] = []
    moment = start
    while moment < end:
        grid.append(moment)
        moment += step
    return grid


def _targets_at(
    issued_at: datetime, max_horizon_h: int, observed: dict[datetime, float]
) -> list[datetime]:
    return [
        issued_at + timedelta(hours=h)
        for h in range(1, max_horizon_h + 1)
        if issued_at + timedelta(hours=h) in observed
    ]


async def _collect_intervals(
    session: AsyncSession,
    models: QuantileModels,
    region: str,
    issues: list[datetime],
    observed: dict[datetime, float],
    max_horizon_h: int,
) -> tuple[list[float], list[float], list[float]]:
    """`(q10, q90, actual)` over `issues` — the conformal calibration sample."""
    lows: list[float] = []
    highs: list[float] = []
    actuals: list[float] = []

    for issued_at in issues:
        targets = _targets_at(issued_at, max_horizon_h, observed)
        if not targets:
            continue
        history = await load_history(session, region, issued_at)
        if not history.series:
            continue

        weather = (
            await load_weather_forecast(session, region, targets)
            if models.variant == "full"
            else WeatherForecast.empty(region)
        )
        rows = [
            to_row(build_features(history=history, weather=weather, target_ts=target))
            for target in targets
        ]
        quantiles = models.quantile_predictions(rows)
        for index, target in enumerate(targets):
            lows.append(quantiles[0.1][index])
            highs.append(quantiles[0.9][index])
            actuals.append(observed[target])

    return lows, highs, actuals


def _score(
    accumulator: _Accumulator,
    predictions: list[Prediction],
    observed: dict[datetime, float],
    issued_at: datetime,
) -> None:
    for prediction in predictions:
        actual = observed.get(prediction.target_ts)
        if actual is None:
            continue
        horizon = round((prediction.target_ts - issued_at).total_seconds() / 3600)
        accumulator.add(horizon, prediction.q50 - actual)
        accumulator.predicted_targets += 1


def _bin_of(actual: float, q10: float, q50: float, q90: float) -> str:
    if actual < q10:
        return "below_q10"
    if actual < q50:
        return "q10_to_q50"
    if actual <= q90:
        return "q50_to_q90"
    return "above_q90"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
