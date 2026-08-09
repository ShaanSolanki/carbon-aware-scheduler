"""`GET /v1/forecast` and `/healthz` (T2.6, ARCHITECTURE §10).

Thin: parse, delegate, serialise. Everything worth testing lives in
`forecast/service.py`, where it can be exercised without an HTTP client.

Errors become RFC7807 `problem+json` with a stable `type` URI, per CONVENTIONS §3 — a
client should be able to branch on the type rather than on a message string.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import JSONResponse

# Aliased: `cas.forecast.service` has its own `ForecastResponse` dataclass, and the two
# sitting in one namespace under the same name would be a genuine trap for a reader.
from cas.api.schemas import ForecastHealthResponse, ProblemResponse
from cas.api.schemas import ForecastResponse as ForecastSchema
from cas.core.errors import CASError
from cas.core.logging import get_logger
from cas.forecast.service import DEFAULT_HORIZON_H, MAX_HORIZON_H, ForecastService

log = get_logger(__name__)

router = APIRouter()

#: Overridden at app construction; kept as a module-level hook so the router can be
#: mounted without a running service in tests that only check wiring.
_service: ForecastService | None = None


def set_service(service: ForecastService) -> None:
    # A single process-wide service, set once at startup.
    global _service
    _service = service


def get_service() -> ForecastService:
    if _service is None:
        raise RuntimeError("forecast service not configured; call set_service() at startup")
    return _service


@router.get(
    "/v1/forecast",
    response_model=ForecastSchema,
    responses={
        503: {"model": ProblemResponse, "description": "No model available for the region."}
    },
)
async def forecast(
    region: Annotated[str, Query(description="Region code, e.g. UK.")],
    horizon_h: Annotated[
        int, Query(ge=1, le=MAX_HORIZON_H, description="Hours ahead.")
    ] = DEFAULT_HORIZON_H,
    service: ForecastService = Depends(get_service),  # noqa: B008 - FastAPI's DI idiom
) -> Response:
    """Point forecast (q50) with a q10-q90 band, plus the provenance to judge it."""
    try:
        result = await service.forecast(region, horizon_h=horizon_h)
    except CASError as exc:
        # RFC7807, so a client branches on `type` rather than parsing a sentence.
        return JSONResponse(
            status_code=exc.http_status,
            content=exc.as_problem(),
            media_type="application/problem+json",
        )
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "type": "https://cas.io/problems/model-unavailable",
                "title": "No forecast model available",
                "status": 503,
                "detail": str(exc),
            },
            media_type="application/problem+json",
        )

    payload: dict[str, Any] = {
        "region": result.region,
        "issued_at": result.issued_at,
        "horizon_h": result.horizon_h,
        "model_variant": result.model_variant,
        "model_version": result.model_version,
        "calibrated": result.calibrated,
        "degraded": result.degraded,
        "caveats": result.caveats,
        "points": result.points,
    }
    # Surfaced as a header as well as in the body: a proxy or a dashboard can see the
    # cache behaviour without parsing JSON.
    headers = {"X-Cas-Cache": "hit" if result.cached else "miss"}
    return JSONResponse(content=payload, headers=headers)


@router.get("/healthz/forecast", response_model=ForecastHealthResponse)
async def forecast_healthz(
    region: Annotated[str, Query(description="Region to report model status for.")] = "UK",
    service: ForecastService = Depends(get_service),  # noqa: B008 - FastAPI's DI idiom
) -> Response:
    """Readiness of the forecast models specifically.

    Returns 503 when no model can be loaded. A service answering 200 while holding no
    model is exactly the failure a health check exists to catch.

    **Not `/healthz`.** That path is the API's own liveness, and mounting two handlers
    there meant whichever router was included first silently shadowed the other — so a
    missing model could have taken down a probe that was only ever meant to say "the
    process is up". Same split as the webhook's `/healthz/webhook`.
    """
    status = await service.health(region)
    return JSONResponse(status_code=200 if status["ready"] else 503, content=status)
