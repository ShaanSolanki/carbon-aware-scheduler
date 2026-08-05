"""Leakage-safe feature construction (T2.1, M2).

Everything in this module exists to make one class of bug impossible rather than
merely forbidden. A forecast model that sees the value it is predicting will show
excellent metrics, pass every sanity check, and be worthless — and the mistake is
usually one line in a data-loading function nobody re-reads.

**The mechanism.** Features are built from a `HistoryWindow`, and a `HistoryWindow`
can only be constructed by a loader that filters `ts < issued_at` in SQL. The
feature code never holds a database session, so it *cannot* reach a carbon
observation from after the issue time even by accident. Leakage is a type error
here, not a discipline.

**One legitimate exception, stated explicitly because it looks like leakage.**
Weather is taken at `target_ts`, from the weather *forecast*. A real deployment
genuinely has tomorrow's weather forecast, so using it is entitled. What it must
never be is tomorrow's weather *archive* — that is the same mistake wearing a
different hat, so the loader takes weather from a forecast-shaped source and the
distinction is recorded in the thesis (RESULTS-CONTRACT §2).

**Missing features are NaN, never zero.** Zero is a valid carbon intensity and a
valid wind speed, so filling a gap with it would teach the model that a missing lag
means a perfectly clean grid. LightGBM handles NaN natively; that is why this is
safe as well as honest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from cas.core.logging import get_logger
from cas.core.timeutil import ensure_utc

log = get_logger(__name__)

#: Lag offsets, in hours before `issued_at`. 1-3h captures momentum, 24h and 168h
#: capture the daily and weekly shape the T1.8 figures showed are real, and 48h
#: gives the model a second daily reference so a single odd day cannot dominate.
LAG_HOURS: tuple[int, ...] = (1, 2, 3, 24, 48, 168)

#: Rolling windows, in hours ending at `issued_at`. One day and one week — the two
#: periodicities visible in `weekly_curve_UK.png` and `daily_curve_UK.png`.
ROLLING_HOURS: tuple[int, ...] = (24, 168)

#: Storage granularity, and therefore the step a rolling window walks.
SLOT_MINUTES = 30


@dataclass(frozen=True)
class HistoryWindow:
    """Carbon observations strictly before `issued_at`.

    The only way features get access to past intensity. Construct it with
    `load_history`, which enforces the cutoff in SQL — this class deliberately does
    not hold a session, so no feature can widen the window later.
    """

    region: str
    issued_at: datetime
    #: `ts -> intensity`. Every key satisfies `ts < issued_at`, checked on
    #: construction rather than trusted.
    series: Mapping[datetime, float]

    def __post_init__(self) -> None:
        late = [ts for ts in self.series if ts >= self.issued_at]
        if late:
            # A hard failure, not a filter. Silently dropping the offending points
            # would hide a loader bug that would otherwise be caught here once.
            raise ValueError(
                f"HistoryWindow for {self.region} contains {len(late)} observation(s) at or "
                f"after issued_at={self.issued_at.isoformat()}; the earliest is "
                f"{min(late).isoformat()}. This is leakage."
            )

    def at(self, moment: datetime) -> float | None:
        """The observation exactly at `moment`, or None.

        Exact match rather than nearest: a nearest-match lookup would happily return
        a point from the other side of a gap and call it a 1-hour lag.
        """
        return self.series.get(moment)

    def window(self, hours: int) -> list[float]:
        """Values in `[issued_at - hours, issued_at)`."""
        start = self.issued_at - timedelta(hours=hours)
        return [value for ts, value in self.series.items() if start <= ts < self.issued_at]


@dataclass(frozen=True)
class WeatherForecast:
    """Weather values at target times, from a forecast source.

    Separate type from `HistoryWindow` because the two obey opposite rules, and a
    single "data" object holding both would make the difference invisible at the
    point where it matters.
    """

    region: str
    wind_mps: Mapping[datetime, float | None]
    solar_wm2: Mapping[datetime, float | None]
    temp_c: Mapping[datetime, float | None]

    @classmethod
    def empty(cls, region: str) -> WeatherForecast:
        """No weather available — every feature becomes NaN.

        The calendar+lag-only model variant (T2.3, T2.5) is trained for exactly this
        situation, so an outage degrades accuracy instead of stopping inference.
        """
        return cls(region=region, wind_mps={}, solar_wm2={}, temp_c={})


#: The feature vector's column order. **Load-bearing**: a model artifact is only
#: valid against the exact ordering it was trained on, so this tuple is what
#: `metadata.json` records (T2.3) and what inference asserts against. Appending is
#: safe; reordering or removing invalidates every stored model.
FEATURE_NAMES: tuple[str, ...] = (
    "horizon_h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
    *(f"lag_{hours}h" for hours in LAG_HOURS),
    *(f"roll_{hours}h_{stat}" for hours in ROLLING_HOURS for stat in ("mean", "std", "min", "max")),
    "wind_mps",
    "solar_wm2",
    "temp_c",
)

NAN = float("nan")


def build_features(
    *,
    history: HistoryWindow,
    weather: WeatherForecast,
    target_ts: datetime,
) -> dict[str, float]:
    """One feature row for predicting `target_ts` as of `history.issued_at`.

    Returns a plain dict keyed by `FEATURE_NAMES`. Values are floats, with `NaN`
    wherever the underlying data is missing.
    """
    target_ts = ensure_utc(target_ts, name="target_ts")
    issued_at = history.issued_at
    if target_ts <= issued_at:
        # A "forecast" of the past is either a bug or a backtest indexing error, and
        # both are worth failing on: it would train the model on a task it will
        # never face.
        raise ValueError(
            f"target_ts {target_ts.isoformat()} is not after issued_at "
            f"{issued_at.isoformat()}; there is nothing to forecast"
        )

    features: dict[str, float] = {
        "horizon_h": (target_ts - issued_at).total_seconds() / 3600.0,
        **_calendar(target_ts),
        **_lags(history),
        **_rolling(history),
        **_weather(weather, target_ts),
    }

    missing = set(FEATURE_NAMES) - set(features)
    extra = set(features) - set(FEATURE_NAMES)
    if missing or extra:
        # The model artifact is bound to FEATURE_NAMES, so a mismatch here would
        # produce predictions from misaligned columns — numbers that look fine.
        raise ValueError(f"feature set mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    return features


def to_row(features: Mapping[str, float]) -> list[float]:
    """Order a feature mapping into the model's column order."""
    return [features[name] for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------


def _calendar(target_ts: datetime) -> dict[str, float]:
    """Calendar features **of the target**, which is not leakage.

    Knowing that the slot being predicted is 3pm on a Tuesday in January requires no
    future information — the calendar is knowable arbitrarily far ahead. This is the
    one group computed from `target_ts` rather than `issued_at`.

    Cyclical encoding rather than a raw integer, because hour 23 and hour 0 are
    adjacent on a grid and one apart in a tree split. A tree *can* learn the wrap
    from a raw hour, but only by spending splits on it.
    """
    return {
        **_cyclical("hour", target_ts.hour + target_ts.minute / 60.0, 24.0),
        **_cyclical("dow", float(target_ts.weekday()), 7.0),
        **_cyclical("month", float(target_ts.month - 1), 12.0),
        "is_weekend": float(target_ts.weekday() >= 5),
        "is_holiday": float(is_uk_bank_holiday(target_ts.date())),
    }


def _cyclical(name: str, value: float, period: float) -> dict[str, float]:
    angle = 2.0 * math.pi * value / period
    return {f"{name}_sin": math.sin(angle), f"{name}_cos": math.cos(angle)}


def _lags(history: HistoryWindow) -> dict[str, float]:
    """Intensity at fixed offsets before `issued_at`.

    Missing lags stay NaN. A gap in the series is a real condition — the T1.7 gate
    reports them — and filling one with the series mean would invent momentum the
    grid did not have.
    """
    features: dict[str, float] = {}
    for hours in LAG_HOURS:
        value = history.at(history.issued_at - timedelta(hours=hours))
        features[f"lag_{hours}h"] = NAN if value is None else value
    return features


def _rolling(history: HistoryWindow) -> dict[str, float]:
    """Mean, std, min and max over windows ending at `issued_at`.

    `std` needs two points; with fewer, it is NaN rather than 0.0. Reporting zero
    variance for a single observation would tell the model the grid was perfectly
    steady during a window it barely saw.
    """
    features: dict[str, float] = {}
    for hours in ROLLING_HOURS:
        values = history.window(hours)
        prefix = f"roll_{hours}h"
        if not values:
            features.update(
                {
                    f"{prefix}_mean": NAN,
                    f"{prefix}_std": NAN,
                    f"{prefix}_min": NAN,
                    f"{prefix}_max": NAN,
                }
            )
            continue
        features[f"{prefix}_mean"] = sum(values) / len(values)
        features[f"{prefix}_std"] = _std(values)
        features[f"{prefix}_min"] = min(values)
        features[f"{prefix}_max"] = max(values)
    return features


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return NAN
    mean = sum(values) / len(values)
    # Sample standard deviation (n-1): the window is a sample of the grid's behaviour,
    # not the whole population, and the Safety Guard's margin is derived from spread
    # (ARCHITECTURE §7) — so under-reporting it would narrow a safety decision.
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return float(variance**0.5)


def _weather(weather: WeatherForecast, target_ts: datetime) -> dict[str, float]:
    """Weather **at the target**, from a forecast — legitimate, and it looks like leakage.

    A deployed scheduler has tomorrow's weather forecast, so the model is entitled to
    it. Taking the same values from the weather *archive* would be leakage wearing a
    different hat, which is why the loader reads them from a forecast-shaped source
    and the thesis states the distinction.

    Weather is hourly while carbon is half-hourly, so a 30-minute target falls
    between weather points; the value is read from the containing hour rather than
    interpolated, because interpolation would invent a reading.
    """
    hour = target_ts.replace(minute=0, second=0, microsecond=0)
    return {
        "wind_mps": _or_nan(weather.wind_mps.get(hour)),
        "solar_wm2": _or_nan(weather.solar_wm2.get(hour)),
        "temp_c": _or_nan(weather.temp_c.get(hour)),
    }


def _or_nan(value: float | None) -> float:
    return NAN if value is None else value


# ---------------------------------------------------------------------------
# UK bank holidays
# ---------------------------------------------------------------------------

#: England & Wales bank holidays, from gov.uk. A table rather than a dependency:
#: it is auditable in review, adds nothing to the lockfile, and covers the data this
#: project actually has.
#:
#: ⚠️ **Ends 2027.** Beyond that `is_holiday` silently reads False for every date,
#: which is wrong rather than merely incomplete — a Christmas Day scored as an
#: ordinary Friday. Extend it, or swap in a holidays library, before training on
#: 2028 data. Recorded in DECISIONS as a dated limitation.
UK_BANK_HOLIDAYS: frozenset[date] = frozenset(
    {
        # 2024
        date(2024, 1, 1),
        date(2024, 3, 29),
        date(2024, 4, 1),
        date(2024, 5, 6),
        date(2024, 5, 27),
        date(2024, 8, 26),
        date(2024, 12, 25),
        date(2024, 12, 26),
        # 2025
        date(2025, 1, 1),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 5),
        date(2025, 5, 26),
        date(2025, 8, 25),
        date(2025, 12, 25),
        date(2025, 12, 26),
        # 2026
        date(2026, 1, 1),
        date(2026, 4, 3),
        date(2026, 4, 6),
        date(2026, 5, 4),
        date(2026, 5, 25),
        date(2026, 8, 31),
        date(2026, 12, 25),
        date(2026, 12, 28),
        # 2027
        date(2027, 1, 1),
        date(2027, 3, 26),
        date(2027, 3, 29),
        date(2027, 5, 3),
        date(2027, 5, 31),
        date(2027, 8, 30),
        date(2027, 12, 27),
        date(2027, 12, 28),
    }
)

#: The last year the table covers. Used to warn rather than silently answer False.
HOLIDAY_TABLE_LAST_YEAR = 2027


def is_uk_bank_holiday(day: date) -> bool:
    """Whether `day` is an England & Wales bank holiday.

    Warns past the table's coverage instead of quietly returning False, so a future
    training run cannot score Christmas as an ordinary weekday in silence.
    """
    if day.year > HOLIDAY_TABLE_LAST_YEAR:
        log.warning(
            "features.holiday_table_exhausted",
            year=day.year,
            covered_to=HOLIDAY_TABLE_LAST_YEAR,
            effect="is_holiday reads False for every date past the table",
        )
    return day in UK_BANK_HOLIDAYS
