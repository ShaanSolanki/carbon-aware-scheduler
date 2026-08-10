"""Freeze the replay's inputs to a file (T6.2).

A replay must consult the same observations and the same predictions every time it runs,
or the numbers in the results chapter would drift whenever the database gained a row or the
model was retrained — silently, and while still looking plausible.

So the inputs are captured once, here, and committed:

- **observed intensity**, the measured series over the replay window;
- **forecast snapshots**, one per decision hour, each produced by calling the real
  `ForecastService` with `now=` set to that hour.

The `now=` is what makes a snapshot honest. `build_features` computes every feature as of
`issued_at` (T2.1), so a forecast issued for 09:00 sees only data up to 09:00 — no
hindsight, exactly what the scheduler would have had. This file is therefore a recording of
what the model really said at each moment, not a reconstruction.

Sigma is stored alongside because the Deadline Safety Guard sizes its margin from forecast
uncertainty, and a replay that used a fixed margin would not be replaying the guard.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.logging import get_logger
from cas.core.tables import CarbonIntensityRow
from cas.forecast.service import ForecastService

log = get_logger(__name__)

#: How often a forecast is issued in the replay. Matches the replay tick: one decision
#: point per hour.
ISSUE_EVERY = timedelta(hours=1)

#: Quantile spread to sigma, for a normal interval. `(q90 - q10) / 2.563` is the same
#: conversion `margin.py` uses; duplicating the constant would let the two drift.
_SIGMA_DIVISOR = 2.563


async def build(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    forecast: ForecastService,
    region: str,
    start: datetime,
    end: datetime,
    horizon_h: int = 48,
) -> dict[str, Any]:
    """Capture observations and per-hour forecast snapshots over `[start, end)`."""
    observed: dict[str, float] = {}
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(CarbonIntensityRow.ts, CarbonIntensityRow.intensity_gco2_kwh)
                .where(CarbonIntensityRow.region == region)
                # Reaches past `end` because jobs deferred near the end of the trace still
                # run, and their emissions integral needs intensity for the interval they
                # occupy. Truncating here would score that tail against nothing.
                .where(CarbonIntensityRow.ts >= start - timedelta(hours=horizon_h))
                # A week past the end, not a horizon or two. Both arms run work well
                # after the last arrival — the carbon arm defers it, and FCFS drains a
                # capacity-constrained queue — and `integrate_emissions` refuses to
                # integrate over a gap rather than silently understating the total. The
                # first replay hit exactly that, four days past the trace end.
                .where(CarbonIntensityRow.ts <= end + timedelta(days=7))
                .order_by(CarbonIntensityRow.ts)
            )
        ).all()
        for ts, value in rows:
            observed[ts.isoformat()] = round(value, 3)

    if not observed:
        raise ValueError(
            f"no observed intensity for {region} over {start.date()}..{end.date()}. "
            "Backfill it first: cas backfill --region ... --start ... --end ..."
        )

    forecasts: dict[str, dict[str, float]] = {}
    sigma: dict[str, float] = {}
    issued = start
    while issued <= end:
        try:
            response = await forecast.forecast(region, horizon_h=horizon_h, now=issued)
        except Exception as exc:
            # A missing snapshot is a real operating condition — the model may have no
            # features for that hour — and the replay treats it as "no forecast this tick",
            # which is what the live loop does. Recorded rather than silently skipped.
            log.warning("snapshot.failed", issued=issued.isoformat(), error=str(exc))
            issued += ISSUE_EVERY
            continue

        points: dict[str, float] = {}
        spreads: list[float] = []
        for point in response.points:
            ts = str(point["ts"])
            q50 = point.get("q50")
            if not isinstance(q50, (int, float)):
                continue
            points[ts] = round(float(q50), 3)
            low, high = point.get("q10"), point.get("q90")
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                spreads.append((float(high) - float(low)) / _SIGMA_DIVISOR)

        if points:
            forecasts[issued.isoformat()] = points
            if spreads:
                # The mean spread over the horizon. The guard uses the interval for the
                # slot it is deciding about, but a replay margin has to be one number per
                # tick, and the mean is the least arbitrary choice available.
                sigma[issued.isoformat()] = round(sum(spreads) / len(spreads), 4)

        issued += ISSUE_EVERY

    if not forecasts:
        raise ValueError(
            f"no forecast could be produced for {region} over the window. "
            "Is there a trained model in the model directory?"
        )

    return {
        "region": region,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "horizon_h": horizon_h,
        "issue_every_s": int(ISSUE_EVERY.total_seconds()),
        "counts": {
            "observed": len(observed),
            "snapshots": len(forecasts),
            "expected_snapshots": int((end - start) / ISSUE_EVERY) + 1,
        },
        "observed": observed,
        "forecasts": forecasts,
        "sigma": sigma,
    }


def write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
