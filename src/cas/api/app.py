"""The read/write API the dashboard and operators talk to (ARCHITECTURE §10).

Mounts every public router in one process: forecasts, job submission, and results. The
webhook is deliberately **not** here — it lives in `cas.k8s.app` on its own Deployment,
because the Kubernetes API server blocks Job creation on it and a slow request here must
never become a slow cluster.

`create_app` takes its dependencies as arguments rather than reading settings itself, so a
test can build the whole API against a test database without touching the environment. The
module-level `app` is the production wiring, built once at import for `uvicorn cas.api.app:app`.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api import (
    forecast_router,
    intensity_router,
    jobs_router,
    stats_router,
    stream_router,
)
from cas.api.schemas import HealthResponse
from cas.core.db import create_engine, create_session_factory
from cas.core.logging import configure_logging, get_logger
from cas.core.settings import Settings, load_settings
from cas.forecast.service import ForecastService, registry_from_settings
from cas.schedule.submission import SubmissionService

log = get_logger(__name__)

TITLE = "Carbon-Aware Compute Scheduler"

#: Bumped when a response shape changes in a way a client must notice. The dashboard
#: regenerates its typed client from this schema, so a silent change here surfaces as a
#: TypeScript error there rather than as a blank panel on a projector.
VERSION = "0.1.0"


def create_app(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    forecast: ForecastService | None = None,
    cors_origins: list[str] | None = None,
    redis: aioredis.Redis[bytes] | None = None,
) -> FastAPI:
    """Build the API around already-constructed dependencies."""
    app = FastAPI(
        title=TITLE,
        version=VERSION,
        # A stable, readable operation id per route. `openapi-typescript` turns these into
        # the client's function names, so letting FastAPI's default (which includes the
        # HTTP method and path) through would rename half the client on any route tweak.
        generate_unique_id_function=lambda route: route.name,
    )

    if cors_origins:
        # The dashboard is served from a different origin in development (Vite on 5173).
        # Empty by default: a permissive CORS policy is not something to ship by accident.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    region = settings.sources.regions[0]
    if forecast is not None:
        forecast_router.set_service(forecast)
    jobs_router.set_service(
        SubmissionService(
            session_factory=session_factory,
            scheduler=settings.scheduler,
            guard=settings.guard,
            forecast=forecast,
            region=region,
        )
    )
    jobs_router.set_session_factory(session_factory)
    stats_router.set_session_factory(session_factory)
    intensity_router.set_session_factory(session_factory)
    # Optional: without it `/v1/stream` answers `unavailable` and the dashboard polls.
    # The API must start and serve every other endpoint with no event bus present.
    if redis is not None:
        stream_router.set_redis(redis)

    app.include_router(forecast_router.router, tags=["forecast"])
    app.include_router(intensity_router.router, tags=["intensity"])
    app.include_router(jobs_router.router, tags=["jobs"])
    app.include_router(stats_router.router, tags=["stats"])
    app.include_router(stream_router.router, tags=["stream"])

    @app.get("/healthz", tags=["meta"], response_model=HealthResponse)
    async def healthz() -> JSONResponse:
        return JSONResponse(content={"status": "ok", "version": VERSION, "region": region})

    return app


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    engine = getattr(app.state, "engine", None)
    if engine is not None:
        await engine.dispose()


def build() -> FastAPI:
    """Production wiring, from the environment.

    A **factory**, run as `uvicorn cas.api.app:build --factory`, rather than a
    module-level `app`. Building at import time would open a database engine as a side
    effect of importing the module — which the OpenAPI generation script and any test that
    touches this file would then pay for, whether or not they wanted a database.
    """
    configure_logging()
    settings = load_settings()
    engine = create_engine(settings)
    session_factory = create_session_factory(engine)

    forecast = ForecastService(
        registry=registry_from_settings(settings.forecast.model_dir),
        session_factory=session_factory,
        ttl_s=settings.forecast.cache_ttl_s,
        collect_interval_s=settings.sources.collect_interval_s,
    )
    app = create_app(
        session_factory=session_factory,
        settings=settings,
        forecast=forecast,
        cors_origins=settings.api.cors_origins,
        redis=aioredis.from_url(settings.redis.url),
    )
    app.state.engine = engine
    app.router.lifespan_context = _lifespan
    log.info("api.started", region=settings.sources.regions[0], version=VERSION)
    return app


def schema() -> dict[str, object]:
    """The OpenAPI document, built with no database and no forecast model.

    `scripts/generate_openapi.py` calls this so the dashboard's typed client can be
    regenerated offline — in CI, on a fresh checkout, with nothing running. A generator
    that needed a live server would be a generator nobody runs, and the client would drift
    from the API exactly as T5.4 exists to prevent.
    """
    from unittest.mock import MagicMock

    return create_app(
        session_factory=MagicMock(),
        settings=load_settings(),
    ).openapi()
