"""The three forecast baselines (T2.2, M2).

A model is only as impressive as what it is compared against, so the baselines are
built with the same care as the model — and behind the same interface, so the
backtest harness (T2.4) cannot accidentally treat them more leniently than it treats
us.

1. **Persistence.** "It will be what it is now." Trivial and surprisingly hard to
   beat at short horizons. Named in the synopsis.
2. **Seasonal average.** The T1.6 profile. Named in the synopsis.
3. **The operator's own forecast.** Not named in the synopsis, and included anyway
   because the UK National Grid publishes one — and RESULTS-CONTRACT §5.1 is blunt
   about why: *"An examiner who finds the official forecast exists and was not
   mentioned will treat the whole thesis as suspect."*

**The fairness rule, and it is the one thing here that can silently invalidate a
results table.** The official baseline may only read issues with
`ts_issued <= issued_at`. Reading a later issue would hand the baseline information
our model does not have, at which point the comparison measures nothing. The query
enforces it and a test asserts it.

⚠️ **The official baseline has almost no history to be evaluated over, and that is
not a bug.** The UK API serves only its *current* forward 48-hour forecast — there is
no endpoint for "what did you predict on 2025-03-01". Historical official forecasts
can only be captured by a collector that was running at the time, and ours was not.
So this baseline is evaluable only over the window since collection started, which
grows by a day every day. T2.4 reports the window length alongside the metric rather
than quietly comparing over different periods. See D-025.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.tables import OfficialForecastRow
from cas.core.timeutil import ensure_utc
from cas.data.profile import SeasonalProfile
from cas.forecast.features import HistoryWindow

log = get_logger(__name__)


@dataclass(frozen=True)
class Prediction:
    """One forecast point.

    `q10`/`q90` are optional because two of the three baselines have no notion of an
    interval. Reporting a fabricated band for them would make the calibration figure
    (T2.4) compare our honest uncertainty against invented certainty.
    """

    target_ts: datetime
    q50: float
    q10: float | None = None
    q90: float | None = None

    @property
    def has_interval(self) -> bool:
        return self.q10 is not None and self.q90 is not None


class Forecaster(Protocol):
    """What the backtest harness needs. The model implements this too (T2.3)."""

    name: str

    def predict(self, targets: list[datetime]) -> list[Prediction]:
        """Forecasts for `targets`, in the same order.

        Synchronous and data-free by design: everything a forecaster needs is handed
        to its constructor, already cut off at `issued_at`. A `predict` that could
        fetch would be a `predict` that could fetch the answer.
        """
        ...


class PersistenceForecaster:
    """ "It will be what it is now."

    The last observation before `issued_at`, repeated for every horizon. Trivial, and
    genuinely hard to beat at 1-3h — which is exactly why it is the baseline the
    synopsis names. A model that cannot beat this has learned nothing.
    """

    name = "persistence"

    def __init__(self, history: HistoryWindow) -> None:
        self._history = history
        self._latest = _latest_value(history)

    def predict(self, targets: list[datetime]) -> list[Prediction]:
        if self._latest is None:
            # No history means no forecast, rather than a zero that would look like a
            # perfectly clean grid and score well against a clean night.
            return []
        latest = self._latest
        return [
            Prediction(target_ts=ensure_utc(target, name="target"), q50=latest)
            for target in targets
        ]


class SeasonalAverageForecaster:
    """The T1.6 profile: the mean for this `(month, day_type, hour)` bucket.

    Stronger than persistence at long horizons, because a daily shape that repeats is
    most of what there is to know 48 hours out. Also the second baseline the synopsis
    names, and the same profile the degradation ladder falls back to — so beating it
    is what justifies having a model at all rather than just serving the profile.
    """

    name = "seasonal_average"

    def __init__(self, profile: SeasonalProfile) -> None:
        self._profile = profile

    def predict(self, targets: list[datetime]) -> list[Prediction]:
        predictions: list[Prediction] = []
        for target in targets:
            moment = ensure_utc(target, name="target")
            value = self._profile.value_at(moment)
            if value is None:
                # A bucket with no history is omitted rather than filled, for the
                # same reason as in T1.6: a partial baseline must be visibly partial.
                continue
            predictions.append(Prediction(target_ts=moment, q50=value))
        return predictions


class OfficialForecaster:
    """The system operator's own published forecast, as it stood at `issued_at`.

    Built on generation mix and plant scheduling data that is not in the public API,
    so it should beat us at short horizons. RESULTS-CONTRACT §5.1 turns that into the
    justification for the work: a UK deployment could just consume this forecast, and
    the model's value is for regions where no official forecast is published — which
    includes India.
    """

    name = "official"

    def __init__(self, issues: dict[datetime, float]) -> None:
        #: `ts_target -> intensity`, already restricted to issues at or before the
        #: issue time by `load_official_forecast`.
        self._by_target = issues

    def predict(self, targets: list[datetime]) -> list[Prediction]:
        predictions: list[Prediction] = []
        for target in targets:
            moment = ensure_utc(target, name="target")
            value = self._by_target.get(moment)
            if value is None:
                continue
            predictions.append(Prediction(target_ts=moment, q50=value))
        return predictions

    @property
    def covered_targets(self) -> int:
        """How many targets this baseline can actually speak to.

        Reported because it is usually far fewer than the other baselines — see the
        module docstring — and a metric computed over a different window is not
        comparable to one computed over the full period.
        """
        return len(self._by_target)


async def load_official_forecast(
    session: AsyncSession,
    region: str,
    issued_at: datetime,
    targets: list[datetime],
) -> OfficialForecaster:
    """The most recent official issue **at or before** `issued_at`, per target.

    This is the fairness rule, in SQL. `ts_issued <= issued_at` is the whole point: a
    later issue would give the baseline information our model does not have, and the
    resulting comparison would measure nothing while looking entirely reasonable.

    Per target rather than one issue for all: the operator republishes every half
    hour, so at `issued_at` the freshest available prediction for a target 6h out and
    one 48h out may come from different issues — and taking the freshest for each is
    what the operator's own consumer would see.
    """
    issued_at = ensure_utc(issued_at, name="issued_at")
    if not targets:
        return OfficialForecaster({})

    wanted = {ensure_utc(target, name="target") for target in targets}

    stmt = (
        select(
            OfficialForecastRow.ts_target,
            OfficialForecastRow.intensity_gco2_kwh,
            OfficialForecastRow.ts_issued,
        )
        .where(
            OfficialForecastRow.region == region,
            # The fairness rule.
            OfficialForecastRow.ts_issued <= issued_at,
            OfficialForecastRow.ts_target.in_(sorted(wanted)),
        )
        # Freshest issue last, so the dict comprehension below keeps it.
        .order_by(OfficialForecastRow.ts_target, OfficialForecastRow.ts_issued)
    )

    rows = (await session.execute(stmt)).all()
    by_target: dict[datetime, float] = {}
    for ts_target, value, _ts_issued in rows:
        by_target[ensure_utc(ts_target)] = float(value)

    if len(by_target) < len(wanted):
        # Expected, not exceptional: historical official forecasts exist only for
        # the window since collection started (D-025).
        log.info(
            "baselines.official_partial",
            region=region,
            issued_at=issued_at.isoformat(),
            have=len(by_target),
            want=len(wanted),
            reason="the operator publishes no historical forecast archive",
        )
    return OfficialForecaster(by_target)


def _latest_value(history: HistoryWindow) -> float | None:
    """The most recent observation in the window, or None if it is empty."""
    if not history.series:
        return None
    return history.series[max(history.series)]
