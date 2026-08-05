"""Turning stored history into a training matrix (T2.3).

The loop here is the expensive part of the whole phase, and it is expensive for a
reason worth defending: **one `HistoryWindow` per issue time**, rebuilt from scratch,
rather than one big dataframe with shifted columns.

A shifted-column dataframe is faster and is how this is usually done. It is also
where leakage lives: a `shift(-1)` in place of a `shift(1)`, or a rolling window that
includes its own row, produces a matrix that looks perfect and trains a model that
cannot work. Building each row through the same `build_features` the live path uses
means the training matrix and the inference path cannot drift apart — and the T2.1
poison test covers both at once.

**Sampling.** Every half-hour of two years is 35,040 issue times, and each one would
generate up to 96 rows (48 hours at half-hourly targets) — 3.4 million rows. That is
neither necessary nor honest: consecutive issue times share almost all their history,
so the extra rows add correlation rather than information. Issues are sampled on a
grid (default every 3 hours) and targets on a coarser one, which keeps the matrix in
the hundreds of thousands and makes each row carry something new.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.timeutil import ensure_utc
from cas.forecast.features import FEATURE_NAMES, WeatherForecast, build_features, to_row
from cas.forecast.loader import load_history, load_targets, load_weather_forecast

log = get_logger(__name__)

#: Hours between issue times. Consecutive half-hourly issues share 167.5 of their
#: 168 hours of history, so a finer grid buys correlation, not information.
DEFAULT_ISSUE_STRIDE_H = 3

#: Hours between forecast targets within one issue. Every horizon from 1h to 48h is
#: represented across the dataset because the issue grid slides.
DEFAULT_TARGET_STRIDE_H = 1

#: Longest horizon the model is asked to cover, matching `forecast.horizon_h`.
DEFAULT_MAX_HORIZON_H = 48


@dataclass
class Dataset:
    """A feature matrix and its labels, with the provenance to reproduce it."""

    region: str
    feature_names: tuple[str, ...] = FEATURE_NAMES
    rows: list[list[float]] = field(default_factory=list)
    labels: list[float] = field(default_factory=list)
    #: Kept per row so the backtest can group errors by horizon and by issue time
    #: without recomputing anything.
    issued_at: list[datetime] = field(default_factory=list)
    target_ts: list[datetime] = field(default_factory=list)
    #: Issue times that produced no usable row at all, and why.
    skipped_issues: int = 0

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def span(self) -> tuple[datetime, datetime] | None:
        if not self.target_ts:
            return None
        return min(self.issued_at), max(self.target_ts)

    def horizons(self) -> list[float]:
        return [
            (target - issued).total_seconds() / 3600.0
            for issued, target in zip(self.issued_at, self.target_ts, strict=True)
        ]


async def build_dataset(
    session: AsyncSession,
    region: str,
    *,
    start: datetime,
    end: datetime,
    issue_stride_h: int = DEFAULT_ISSUE_STRIDE_H,
    target_stride_h: int = DEFAULT_TARGET_STRIDE_H,
    max_horizon_h: int = DEFAULT_MAX_HORIZON_H,
    include_weather: bool = True,
) -> Dataset:
    """Build a training matrix over issue times in `[start, end)`.

    `include_weather=False` produces the calendar+lag-only variant the degradation
    path needs (T2.5). It is the same code with weather withheld rather than a second
    feature builder, so the two variants cannot diverge — and it doubles as the
    pessimistic bound for the perfect-weather problem in D-024.
    """
    start = ensure_utc(start, name="start")
    end = ensure_utc(end, name="end")

    # Labels for the whole span in one query. The per-issue loop is already the
    # expensive part; a query per row would make it absurd.
    observed = await load_targets(session, region, start, end + timedelta(hours=max_horizon_h))
    if not observed:
        log.warning("dataset.no_observations", region=region)
        return Dataset(region=region)

    dataset = Dataset(region=region)
    issue_step = timedelta(hours=issue_stride_h)
    target_step = timedelta(hours=target_stride_h)

    issued_at = start
    while issued_at < end:
        targets = _targets_for(issued_at, target_step, max_horizon_h, observed)
        if not targets:
            dataset.skipped_issues += 1
            issued_at += issue_step
            continue

        history = await load_history(session, region, issued_at)
        if not history.series:
            # No history at all means every lag and rolling feature is NaN. The model
            # can technically train on that, but the row teaches it nothing except the
            # calendar — so it is dropped and counted rather than silently included.
            dataset.skipped_issues += 1
            issued_at += issue_step
            continue

        weather = (
            await load_weather_forecast(session, region, targets)
            if include_weather
            else WeatherForecast.empty(region)
        )

        for target in targets:
            features = build_features(history=history, weather=weather, target_ts=target)
            dataset.rows.append(to_row(features))
            dataset.labels.append(observed[target])
            dataset.issued_at.append(issued_at)
            dataset.target_ts.append(target)

        issued_at += issue_step

    log.info(
        "dataset.built",
        region=region,
        rows=len(dataset),
        skipped_issues=dataset.skipped_issues,
        start=start.isoformat(),
        end=end.isoformat(),
        include_weather=include_weather,
    )
    return dataset


def _targets_for(
    issued_at: datetime,
    step: timedelta,
    max_horizon_h: int,
    observed: dict[datetime, float],
) -> list[datetime]:
    """Targets within the horizon that actually have an observed value.

    A target with no observation cannot be a training row — there is nothing to learn
    against — and including it with a substituted label would teach the model whatever
    the substitution was.
    """
    targets: list[datetime] = []
    target = issued_at + step
    horizon_end = issued_at + timedelta(hours=max_horizon_h)
    while target <= horizon_end:
        if target in observed:
            targets.append(target)
        target += step
    return targets
