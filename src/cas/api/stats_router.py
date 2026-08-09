"""`GET /v1/stats` (T5.3, ARCHITECTURE §10).

The results, as JSON. Thin: read, serialise.

**Every response carries `deadline_violations` and `rejected_jobs` beside the saving**, and
not as an afterthought. Both are the numbers that make the headline figure meaningful: a
scheduler can reach any carbon target by missing deadlines, and any deadline record by
refusing work. Putting them in the same object means no consumer — dashboard, thesis
table, or screenshot — can show one without the others being right there.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api.schemas import StatsResponse
from cas.attribution import stats
from cas.attribution.stats import RegionStats, Stats
from cas.core.db import session_scope
from cas.core.logging import get_logger

log = get_logger(__name__)

router = APIRouter()

_session_factory: async_sessionmaker[AsyncSession] | None = None


def set_session_factory(factory: async_sessionmaker[AsyncSession]) -> None:
    global _session_factory
    _session_factory = factory


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        raise RuntimeError("stats router not configured; call set_session_factory() at startup")
    return _session_factory


@router.get("/v1/stats", response_model=StatsResponse)
async def read_stats(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> Response:
    """Cumulative results, overall and per region."""
    async with session_scope(factory) as session:
        result = await stats.read(session)

    return JSONResponse(content=_serialise(result))


def _serialise(result: Stats) -> dict[str, Any]:
    return {
        "jobs": result.jobs,
        "avoided_gco2": round(result.avoided_gco2, 3),
        "actual_gco2": round(result.actual_gco2, 3),
        "counterfactual_gco2": round(result.counterfactual_gco2, 3),
        # The "X% reduction" headline, derived from the two figures above so it can never
        # disagree with them.
        "saving_share": round(result.saving_share, 4),
        "mean_slack_h": round(result.mean_slack_h, 3),
        "slack_consumed_h": round(result.slack_consumed_h, 3),
        # The three honesty fields. See the module docstring for why they are not optional.
        "deadline_violations": result.deadline_violations,
        "negative_jobs": result.negative_jobs,
        "rejected_jobs": result.rejected_jobs,
        "healthy": result.healthy,
        "by_region": [_serialise_region(region) for region in result.by_region],
    }


def _serialise_region(region: RegionStats) -> dict[str, Any]:
    return {
        "region": region.region,
        "jobs": region.jobs,
        "avoided_gco2": round(region.avoided_gco2, 3),
        "actual_gco2": round(region.actual_gco2, 3),
        "counterfactual_gco2": round(region.counterfactual_gco2, 3),
        "saving_share": round(region.saving_share, 4),
        "mean_slack_h": round(region.mean_slack_h, 3),
        "negative_jobs": region.negative_jobs,
    }
