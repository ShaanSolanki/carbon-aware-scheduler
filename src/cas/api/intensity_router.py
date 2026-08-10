"""`GET /v1/intensity` — what the grid has actually been doing (T5.5).

Observed history, for the live-signal gauge and for the curve the dispatch timeline is
drawn over.

**Observed, not forecast, and not the provider's fallback chain.** The provider (T1.6) is
built to always answer, degrading to a cached value or a seasonal profile when the live
source is down — right for scheduling, wrong for a chart labelled "what happened". A
dashboard that silently plots a seasonal average as though it were a measurement is
showing a typical Tuesday and calling it today.

Each point carries `is_estimated`, because for some regions every value is derived from a
fuel mix rather than reported (EIA, D-017). A viewer comparing two regions needs to know
that one of the lines is a model output.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api.schemas import IntensityResponse
from cas.core.db import session_scope
from cas.core.logging import get_logger
from cas.core.tables import CarbonIntensityRow
from cas.core.timeutil import utcnow

log = get_logger(__name__)

router = APIRouter()

#: A day by default — the sparkline's window. Capped at a week so a mistyped query cannot
#: ask the API to serialise two years of half-hourly rows into one response.
DEFAULT_HOURS = 24
MAX_HOURS = 168

_session_factory: async_sessionmaker[AsyncSession] | None = None


def set_session_factory(factory: async_sessionmaker[AsyncSession]) -> None:
    global _session_factory
    _session_factory = factory


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        raise RuntimeError("intensity router not configured; call set_session_factory()")
    return _session_factory


@router.get("/v1/intensity", response_model=IntensityResponse)
async def read_intensity(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
    region: Annotated[str, Query(description="Region code, e.g. UK.")],
    hours: Annotated[int, Query(ge=1, le=MAX_HOURS)] = DEFAULT_HOURS,
) -> Response:
    """Observed intensity over the last `hours`, oldest first."""
    now = utcnow()
    since = now - timedelta(hours=hours)

    async with session_scope(factory) as session:
        result = await session.execute(
            select(
                CarbonIntensityRow.ts,
                CarbonIntensityRow.intensity_gco2_kwh,
                CarbonIntensityRow.is_estimated,
                CarbonIntensityRow.source,
            )
            .where(CarbonIntensityRow.region == region)
            .where(CarbonIntensityRow.ts >= since)
            # **Upper bound, and it is not redundant.** The UK National Grid API publishes
            # forward estimates alongside settled readings, and a backfill stores whatever
            # the window contained — so this table routinely holds rows with timestamps in
            # the future. Without this clause the endpoint returned them, and the live
            # signal view drew ~60 hours under a heading that says "last 24 hours,
            # measured, not forecast", with the newest *forecast* row presented as the
            # current reading. Caught by looking at the first screenshot taken for the
            # thesis, which is the only thing that would have caught it: the series looked
            # entirely plausible.
            .where(CarbonIntensityRow.ts <= now)
            .order_by(CarbonIntensityRow.ts)
        )
        rows = result.all()

    points: list[dict[str, Any]] = [
        {
            "ts": ts.isoformat(),
            "intensity": round(value, 1),
            "is_estimated": bool(estimated),
            "source": source,
        }
        for ts, value, estimated, source in rows
    ]

    # The newest point is the "current" reading. Named explicitly rather than left as
    # `points[-1]` for the client to find, so an empty series is an explicit null instead
    # of an index error on a dashboard.
    latest = points[-1] if points else None

    return JSONResponse(
        content={
            "region": region,
            "hours": hours,
            "current": latest,
            # A window with no data is a real state — a region that was just configured, or
            # a collector that has not run. Reported as an empty series so the UI can say
            # "no data yet" rather than render an empty chart that looks like zero carbon.
            "points": points,
        }
    )
