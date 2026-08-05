"""The only door to feature data (T2.1).

`features.py` cannot reach the database. This module can, and it is where the
`ts < issued_at` cutoff is applied — in SQL, once, in a function whose whole
purpose is that filter. Everything downstream receives a `HistoryWindow` that
provably cannot contain a future observation, so leakage is prevented by the shape
of the code rather than by remembering.

⚠️ **One honest limitation, and it affects a reported number.** Weather at
`target_ts` is read from the stored `weather` table. In a live deployment those
values come from Open-Meteo's *forecast* endpoint, which has error. In a **backtest**
over history they came from the *archive* — so a backtest gives the model a
**perfect** weather forecast, which no deployment has. That is not leakage of the
target, but it does make backtest MAE optimistic relative to production.

It is handled by bracketing rather than by pretending: T2.3 also trains a
calendar+lag-only variant with no weather at all, so the evaluation reports both a
perfect-weather figure (optimistic bound) and a no-weather figure (pessimistic
bound), and states that deployment accuracy sits between them. See D-024.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.tables import CarbonIntensityRow, WeatherRow
from cas.core.timeutil import ensure_utc
from cas.forecast.features import (
    LAG_HOURS,
    ROLLING_HOURS,
    HistoryWindow,
    WeatherForecast,
)

log = get_logger(__name__)

#: How far back a `HistoryWindow` reaches. Derived from what the features actually
#: need — the longest lag and the longest rolling window — plus a day of slack so a
#: gap at the edge does not silently truncate the 168h window. Deriving it means a
#: new lag cannot outgrow the loader without anyone noticing.
HISTORY_LOOKBACK_H = max(max(LAG_HOURS), max(ROLLING_HOURS)) + 24


async def load_history(
    session: AsyncSession,
    region: str,
    issued_at: datetime,
    *,
    lookback_h: int = HISTORY_LOOKBACK_H,
    include_estimated: bool = False,
) -> HistoryWindow:
    """Observations in `[issued_at - lookback_h, issued_at)`.

    **`ts < issued_at` is a strict inequality and that is the whole point.** An
    observation exactly at the issue instant has not been published yet at the moment
    a forecast is issued — the UK operator settles a period after it ends — so
    including it would be a half-hour of leakage that no metric would reveal.

    `include_estimated` defaults to False: training on profile-filled values would
    teach the model to reproduce its own fallback (D-017, T1.6).
    """
    issued_at = ensure_utc(issued_at, name="issued_at")
    start = issued_at - timedelta(hours=lookback_h)

    stmt = (
        select(CarbonIntensityRow.ts, CarbonIntensityRow.intensity_gco2_kwh)
        .where(
            CarbonIntensityRow.region == region,
            CarbonIntensityRow.ts >= start,
            CarbonIntensityRow.ts < issued_at,
        )
        .order_by(CarbonIntensityRow.ts)
    )
    if not include_estimated:
        stmt = stmt.where(CarbonIntensityRow.is_estimated.is_(False))

    rows = (await session.execute(stmt)).all()
    return HistoryWindow(
        region=region,
        issued_at=issued_at,
        series={ensure_utc(ts): float(value) for ts, value in rows},
    )


async def load_weather_forecast(
    session: AsyncSession,
    region: str,
    targets: Sequence[datetime],
) -> WeatherForecast:
    """Weather at the hours containing `targets`.

    Deliberately **not** filtered by `issued_at` — see the module docstring. A
    deployment has tomorrow's weather forecast and is entitled to use it. What this
    function must never be handed is a carbon timestamp.
    """
    if not targets:
        return WeatherForecast.empty(region)

    hours = sorted(
        {
            ensure_utc(target, name="target").replace(minute=0, second=0, microsecond=0)
            for target in targets
        }
    )
    stmt = (
        select(
            WeatherRow.ts,
            WeatherRow.wind_mps,
            WeatherRow.solar_irradiance_wm2,
            WeatherRow.temp_c,
        )
        .where(
            WeatherRow.region == region,
            WeatherRow.ts >= hours[0],
            WeatherRow.ts <= hours[-1],
        )
        .order_by(WeatherRow.ts)
    )

    wind: dict[datetime, float | None] = {}
    solar: dict[datetime, float | None] = {}
    temp: dict[datetime, float | None] = {}
    for ts, wind_mps, solar_wm2, temp_c in (await session.execute(stmt)).all():
        moment = ensure_utc(ts)
        wind[moment] = None if wind_mps is None else float(wind_mps)
        solar[moment] = None if solar_wm2 is None else float(solar_wm2)
        temp[moment] = None if temp_c is None else float(temp_c)

    covered = sum(1 for hour in hours if hour in wind)
    if covered < len(hours):
        # Not an error: the calendar+lag-only variant exists for exactly this, and
        # the missing values arrive as NaN rather than as zeros.
        log.warning(
            "loader.weather_incomplete",
            region=region,
            have=covered,
            want=len(hours),
            effect="missing hours become NaN features",
        )
    return WeatherForecast(region=region, wind_mps=wind, solar_wm2=solar, temp_c=temp)


async def load_targets(
    session: AsyncSession,
    region: str,
    start: datetime,
    end: datetime,
    *,
    include_estimated: bool = False,
) -> dict[datetime, float]:
    """Observed values over `[start, end)` — the thing being predicted.

    Separate function from `load_history` and named for what it is. The training
    label and the feature history come from the same table, and a single loader
    serving both is how a cutoff gets applied to one and forgotten on the other.
    """
    start = ensure_utc(start, name="start")
    end = ensure_utc(end, name="end")

    stmt = (
        select(CarbonIntensityRow.ts, CarbonIntensityRow.intensity_gco2_kwh)
        .where(
            CarbonIntensityRow.region == region,
            CarbonIntensityRow.ts >= start,
            CarbonIntensityRow.ts < end,
        )
        .order_by(CarbonIntensityRow.ts)
    )
    if not include_estimated:
        stmt = stmt.where(CarbonIntensityRow.is_estimated.is_(False))

    return {ensure_utc(ts): float(value) for ts, value in (await session.execute(stmt)).all()}
