"""The OpenAPI document must describe the bodies the API actually returns (T5.5).

Every handler in this API returns a `JSONResponse`, so FastAPI documents whatever
`response_model=` says and never checks it at runtime. That is the point — it keeps the
error paths free to emit `problem+json` and leaves existing response bodies byte-identical
— but it means the schema is an assertion nobody verifies. An assertion nobody verifies is
how the document got into the state this test was written to fix: **every 200 response was
`{}`**, `openapi-typescript` rendered them all as `unknown`, and the dashboard's typed
client was typed against nothing at all while still compiling cleanly.

So this suite closes the loop from both ends:

1. the route's declared model is the one this file names (the decorator cannot drift from
   the table below), and
2. a real response body validates against that model, with `extra="forbid"` so a handler
   that starts emitting an undeclared field fails here rather than shipping a field the
   generated types will never know exists.

Either check alone is insufficient. (1) without (2) documents a shape nobody produces;
(2) without (1) passes even if the decorator drops the model and goes back to `{}`.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api import forecast_router
from cas.api.schemas import (
    ForecastResponse as ForecastSchema,
)
from cas.api.schemas import (
    HealthResponse,
    IntensityResponse,
    JobListResponse,
    StatsResponse,
)
from cas.core.settings import load_settings
from cas.core.states import JobState
from cas.core.tables import CarbonIntensityRow, JobRow
from cas.forecast.service import ForecastResponse as ServiceForecast

pytestmark = pytest.mark.integration

REF = "TEST-CONTRACT"
REGION = "TEST-CONTRACT-UK"
T0 = datetime(2026, 7, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    async def purge() -> None:
        async with session_factory() as db, db.begin():
            # The append-only trigger on `job_events` blocks the cascade delete, so it comes
            # off for the duration and goes back on in a `finally` — a test that left it
            # disabled would silently void that guarantee for every suite after it.
            await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
            try:
                await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
            finally:
                await db.execute(
                    text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only")
                )
            await db.execute(delete(CarbonIntensityRow).where(CarbonIntensityRow.region == REGION))

    await purge()
    yield
    await purge()


class _StubForecast:
    """Enough of `ForecastService` to exercise the router's serialisation.

    A real model would make this a test of LightGBM. What is under test here is the shape
    the router puts on the wire, so the service is stubbed and the shape is real.
    """

    async def forecast(self, region: str, *, horizon_h: int) -> ServiceForecast:
        return ServiceForecast(
            region=region,
            issued_at=T0.isoformat(),
            horizon_h=horizon_h,
            model_variant="full",
            model_version="20260701T000000Z",
            calibrated=True,
            degraded=False,
            caveats=["stubbed for the contract test"],
            points=[
                {
                    "ts": (T0 + timedelta(hours=n)).isoformat(),
                    "q50": 200.0,
                    "q10": 180.0,
                    "q90": 220.0,
                }
                for n in range(horizon_h)
            ],
        )

    async def health(self, region: str) -> dict[str, object]:
        return {
            "region": region,
            "ready": True,
            "cache": "disabled",
            "ttl_s": 900,
            "models": {"full": {"available": True, "version": "v1", "calibrated": True}},
        }


def _app(factory: async_sessionmaker[AsyncSession]) -> FastAPI:
    """The real wiring, not a hand-assembled subset.

    Built through `create_app` so the routes under test are the ones production mounts,
    including the `/healthz` defined inline there.
    """
    from cas.api.app import create_app

    app = create_app(session_factory=factory, settings=load_settings())
    forecast_router.set_service(_StubForecast())  # type: ignore[arg-type]
    return app


async def _get(app: FastAPI, path: str, **params: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path, params=params)


#: path -> (declared model, query parameters to reach a 200)
ENDPOINTS = {
    "/healthz": (HealthResponse, {}),
    "/v1/stats": (StatsResponse, {}),
    "/v1/intensity": (IntensityResponse, {"region": REGION}),
    "/v1/jobs": (JobListResponse, {}),
    "/v1/forecast": (ForecastSchema, {"region": REGION, "horizon_h": 3}),
}


class TestTheDocumentIsNotEmpty:
    """The regression that started this: schemas present at all."""

    def test_every_success_response_names_a_schema(self):
        from cas.api.app import schema

        document = schema()
        untyped = []
        for path, operations in document["paths"].items():  # type: ignore[attr-defined]
            for method, operation in operations.items():
                for code, response in operation.get("responses", {}).items():
                    if not str(code).startswith("2"):
                        continue
                    body = response.get("content", {}).get("application/json", {})
                    if body and not body.get("schema"):
                        untyped.append(f"{method.upper()} {path} {code}")

        assert untyped == [], (
            f"these responses document no schema, so the generated client types them as "
            f"`unknown`: {untyped}"
        )

    def test_a_non_json_endpoint_does_not_claim_to_be_json(self):
        """`/v1/stream` is `text/event-stream` and must say so.

        FastAPI advertises `application/json` with an empty schema for any route whose
        `response_class` does not declare a media type — which is how a server-sent-event
        stream ended up documented as an untyped JSON endpoint. The check above caught it;
        this one pins the fix, because the failure is invisible at runtime (the response is
        correct either way) and only shows up in the generated client.
        """
        from cas.api.app import schema

        content = schema()["paths"]["/v1/stream"]["get"]["responses"]["200"]["content"]  # type: ignore[index]

        assert set(content) == {"text/event-stream"}

    def test_every_referenced_component_resolves(self):
        """No dangling `$ref`.

        The `POST /v1/jobs` 422 union is hand-written, which means its two refs are not
        checked by anything FastAPI does. A ref pointing at a component that has moved
        generates a client that will not compile.
        """
        import json
        import re

        from cas.api.app import schema

        document = schema()
        defined = set(document["components"]["schemas"])  # type: ignore[index]
        referenced = set(re.findall(r'"#/components/schemas/([^"]+)"', json.dumps(document)))

        assert referenced - defined == set()


class TestTheDeclaredModelIsTheOneUnderTest:
    """Guards against the decorator quietly losing its `response_model`."""

    @pytest.mark.parametrize("path", sorted(ENDPOINTS))
    def test_the_route_declares_the_expected_model(self, path: str):
        from cas.api.app import schema

        model, _ = ENDPOINTS[path]
        document = schema()
        responses = document["paths"][path]["get"]["responses"]  # type: ignore[index]
        success = responses.get("200") or responses.get("202")
        ref = success["content"]["application/json"]["schema"]["$ref"]

        assert ref == f"#/components/schemas/{model.__name__}"


class TestTheBodyMatchesTheModel:
    """And the model is not a work of fiction."""

    @pytest.mark.parametrize("path", sorted(ENDPOINTS))
    async def test_an_empty_system_validates(
        self, session_factory: async_sessionmaker[AsyncSession], path: str
    ):
        """Empty is the case that finds optional-field mistakes.

        A model that only ever sees a populated response can declare a field required that
        the handler omits when there is nothing to report.
        """
        model, params = ENDPOINTS[path]

        response = await _get(_app(session_factory), path, **params)

        assert response.status_code == 200
        model.model_validate(response.json())

    async def test_a_populated_intensity_series_validates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        async with session_factory() as db, db.begin():
            for n in range(3):
                db.add(
                    CarbonIntensityRow(
                        region=REGION,
                        ts=datetime.now(UTC) - timedelta(minutes=30 * n),
                        intensity_gco2_kwh=180.0 + n,
                        is_estimated=False,
                        source="test",
                    )
                )

        response = await _get(_app(session_factory), "/v1/intensity", region=REGION)
        body = IntensityResponse.model_validate(response.json())

        assert len(body.points) == 3
        # `current` is the whole reason this field exists rather than the client reading
        # `points[-1]`, so it is asserted to be a real point and not merely well-typed.
        assert body.current is not None
        assert body.current.ts == body.points[-1].ts

    async def test_future_readings_are_excluded(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The series is observed history, so it stops at `now`.

        Not a hypothetical bound: the UK source publishes forward estimates next to settled
        readings, so this table genuinely holds future-dated rows. Returning them made the
        live-signal view draw about sixty hours under a heading reading "last 24 hours,
        measured, not forecast", and presented the newest forecast row as the current
        reading. The chart looked completely plausible, which is why only a screenshot
        caught it.
        """
        now = datetime.now(UTC)
        async with session_factory() as db, db.begin():
            for offset in (-timedelta(hours=1), timedelta(hours=6)):
                db.add(
                    CarbonIntensityRow(
                        region=REGION,
                        ts=now + offset,
                        intensity_gco2_kwh=150.0,
                        is_estimated=False,
                        source="test",
                    )
                )

        response = await _get(_app(session_factory), "/v1/intensity", region=REGION)
        body = IntensityResponse.model_validate(response.json())

        assert len(body.points) == 1
        assert datetime.fromisoformat(body.points[0].ts) <= now
        assert body.current is not None
        assert datetime.fromisoformat(body.current.ts) <= now

    async def test_a_populated_job_list_validates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Including the derived `seconds_until_forced`, which is nullable and signed."""
        now = datetime.now(UTC)
        async with session_factory() as db, db.begin():
            db.add(
                JobRow(
                    id=uuid4(),
                    external_ref=f"{REF}-1",
                    state=JobState.QUEUED,
                    submitted_at=now,
                    deadline=now + timedelta(hours=6),
                    duration_est_s=3600,
                    cpu_cores=2.0,
                    mem_gb=4.0,
                    region_pref=REGION,
                    latest_safe_start=now + timedelta(hours=4),
                )
            )

        response = await _get(_app(session_factory), "/v1/jobs", state="QUEUED")
        body = JobListResponse.model_validate(response.json())

        assert body.count == 1
        assert body.jobs[0].seconds_until_forced is not None
        assert body.jobs[0].seconds_until_forced > 0

    async def test_an_unknown_state_filter_still_validates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The `unknown_state` branch returns a different-shaped body from the main path.

        It omits `count` entirely, which is exactly the kind of divergence a model written
        against the happy path alone would declare required and then reject.
        """
        response = await _get(_app(session_factory), "/v1/jobs", state="NOT-A-STATE")
        body = JobListResponse.model_validate(response.json())

        assert body.unknown_state is True
        assert body.jobs == []

    async def test_the_forecast_body_validates(
        self, session_factory: async_sessionmaker[AsyncSession]
    ):
        response = await _get(_app(session_factory), "/v1/forecast", region=REGION, horizon_h=3)
        body = ForecastSchema.model_validate(response.json())

        assert len(body.points) == 3
        assert body.points[0].q10 is not None
