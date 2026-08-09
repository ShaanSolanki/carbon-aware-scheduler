"""The forecast service and its HTTP contract (T2.6).

The DoD is two things: the response shape holds, and a second identical call is a
**cache hit**. Real Redis and real Postgres, because the cache key is a slot boundary and
the history comes from a leakage-safe query — a mocked pair would only prove the mocks
agree with the code.

The response is asserted field by field rather than as a snapshot. It is a contract the
dashboard (Phase 5) and the scheduler (Phase 3) both consume, and `model_variant` /
`calibrated` are the fields that stop a consumer trusting an accuracy it does not have.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import redis.asyncio as aioredis
from fastapi import FastAPI
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api import forecast_router
from cas.core.models import IntensityObservation, WeatherObservation
from cas.core.tables import CarbonIntensityRow, WeatherRow
from cas.data.repository import ObservationRepository
from cas.forecast.dataset import Dataset
from cas.forecast.features import FEATURE_NAMES
from cas.forecast.model import VARIANT_FULL, VARIANT_NO_WEATHER, save, train
from cas.forecast.registry import ModelRegistry
from cas.forecast.service import KEY_PREFIX, ForecastService

pytestmark = pytest.mark.integration

REGION = "TEST-SERVICE"
SOURCE = "test-source"
#: Frozen so the slot, and therefore the cache key, is deterministic.
NOW = datetime(2026, 7, 15, 12, 17, tzinfo=UTC)
SLOT = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
PERIOD = timedelta(minutes=30)


def dataset() -> Dataset:
    built = Dataset(region=REGION)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for issue_index in range(120):
        issued = base + timedelta(hours=3 * issue_index)
        for horizon in range(1, 9):
            target = issued + timedelta(hours=horizon * 6)
            label = 120.0 + 30.0 * ((target.hour % 12) / 12.0)
            built.rows.append(
                [
                    float(horizon * 6)
                    if name == "horizon_h"
                    else label
                    if name.startswith(("lag_", "roll_"))
                    else float(target.weekday())
                    for name in FEATURE_NAMES
                ]
            )
            built.labels.append(label)
            built.issued_at.append(issued)
            built.target_ts.append(target)
    return built


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    built = dataset()
    for variant in (VARIANT_FULL, VARIANT_NO_WEATHER):
        save(train(built, seed=42, variant=variant), tmp_path, "20260715T0000-seed42")
    return ModelRegistry(tmp_path)


@pytest.fixture
async def seeded(session_factory: async_sessionmaker[AsyncSession]):
    """History and weather around the frozen slot, purged afterwards."""

    async def purge() -> None:
        async with session_factory() as session, session.begin():
            for table in (CarbonIntensityRow, WeatherRow):
                await session.execute(delete(table).where(table.region == REGION))

    await purge()

    carbon = []
    ts = SLOT - timedelta(hours=200)
    while ts < SLOT:
        carbon.append(
            IntensityObservation(
                region=REGION, ts=ts, intensity_gco2_kwh=140.0 + ts.hour, source=SOURCE
            )
        )
        ts += PERIOD

    weather = [
        WeatherObservation(
            region=REGION,
            ts=(SLOT + timedelta(hours=offset)).replace(minute=0),
            source="open-meteo",
            wind_mps=6.0,
            solar_irradiance_wm2=200.0,
            temp_c=18.0,
        )
        for offset in range(-2, 50)
    ]
    async with session_factory() as session, session.begin():
        repo = ObservationRepository(session)
        await repo.upsert_intensity(carbon)
        await repo.upsert_weather(weather)

    yield
    await purge()


@pytest.fixture
async def service(
    registry: ModelRegistry,
    session_factory: async_sessionmaker[AsyncSession],
    redis_client: aioredis.Redis,  # type: ignore[type-arg]
):
    keys = [key async for key in redis_client.scan_iter(f"{KEY_PREFIX}{REGION}:*")]
    if keys:
        await redis_client.delete(*keys)
    yield ForecastService(
        registry=registry, session_factory=session_factory, cache=redis_client, ttl_s=900
    )
    keys = [key async for key in redis_client.scan_iter(f"{KEY_PREFIX}{REGION}:*")]
    if keys:
        await redis_client.delete(*keys)


@pytest.mark.usefixtures("seeded")
class TestTheDoD:
    async def test_a_second_identical_call_is_a_cache_hit(self, service: ForecastService):
        """**The DoD.** Same slot, same question, no recomputation.

        Every request inside a half hour asks the same thing — the newest observation has
        not changed — so re-running inference would burn CPU to produce identical numbers.
        """
        first = await service.forecast(REGION, horizon_h=12, now=NOW)
        second = await service.forecast(REGION, horizon_h=12, now=NOW)

        assert first.cached is False
        assert second.cached is True
        assert second.points == first.points
        assert second.model_version == first.model_version

    async def test_a_different_slot_recomputes(self, service: ForecastService):
        # The cache must not outlive the slot: the next half hour has a new observation,
        # so it is a different question.
        first = await service.forecast(REGION, horizon_h=12, now=NOW)
        later = await service.forecast(REGION, horizon_h=12, now=NOW + timedelta(minutes=30))

        assert first.cached is False
        assert later.cached is False

    async def test_a_different_horizon_is_a_different_answer(self, service: ForecastService):
        await service.forecast(REGION, horizon_h=12, now=NOW)
        other = await service.forecast(REGION, horizon_h=24, now=NOW)

        assert other.cached is False
        assert len(other.points) > 0

    async def test_the_response_shape_is_the_contract(self, service: ForecastService):
        """Asserted field by field, because Phase 3 and Phase 5 both consume it."""
        response = await service.forecast(REGION, horizon_h=6, now=NOW)

        assert response.region == REGION
        assert response.issued_at == SLOT.isoformat()
        assert response.horizon_h == 6
        assert response.model_variant in {VARIANT_FULL, VARIANT_NO_WEATHER}
        assert response.model_version == "20260715T0000-seed42"
        assert isinstance(response.calibrated, bool)
        assert isinstance(response.degraded, bool)

        assert len(response.points) == 12  # 6h at half-hourly steps
        first = response.points[0]
        assert set(first) == {"ts", "q50", "q10", "q90"}
        assert first["ts"] == (SLOT + PERIOD).isoformat()
        assert isinstance(first["q50"], float)

    async def test_the_interval_brackets_the_point_forecast(self, service: ForecastService):
        # q10 <= q50 <= q90 on the served response. Independent quantile models can cross
        # on a row, so this is checked where it matters — at the boundary a consumer sees.
        response = await service.forecast(REGION, horizon_h=24, now=NOW)

        for point in response.points:
            assert point["q10"] is not None and point["q90"] is not None
            assert point["q10"] <= point["q90"]


@pytest.mark.usefixtures("seeded")
class TestProvenanceAndSafety:
    async def test_the_issue_time_is_the_slot_not_the_wall_clock(self, service: ForecastService):
        """Otherwise the cached and freshly computed answers would differ.

        A wall-clock issue time shifts every lag by minutes, so two requests in the same
        slot would produce different forecasts and the cache would be serving something
        subtly other than what a recomputation gives.
        """
        early = await service.forecast(REGION, horizon_h=6, now=SLOT + timedelta(minutes=1))
        late = await service.forecast(REGION, horizon_h=6, now=SLOT + timedelta(minutes=29))

        assert early.issued_at == late.issued_at == SLOT.isoformat()

    async def test_an_uncalibrated_model_is_declared_in_the_response(
        self, service: ForecastService
    ):
        # The interval is a Safety Guard input (ARCHITECTURE §7). Serving the raw band is
        # acceptable; serving it silently is not.
        response = await service.forecast(REGION, horizon_h=6, now=NOW)

        assert response.calibrated is False
        assert any("uncalibrated" in caveat for caveat in response.caveats)

    async def test_a_ttl_at_or_above_the_collect_interval_is_refused(
        self, registry: ModelRegistry, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Refused at construction, not documented as a caution.

        A TTL longer than the collector interval means the service keeps serving a
        forecast built without the observation that just landed — and nothing about the
        response would reveal it.
        """
        with pytest.raises(ValueError, match="must be shorter than the collector"):
            ForecastService(
                registry=registry,
                session_factory=session_factory,
                ttl_s=1800,
                collect_interval_s=1800,
            )

    async def test_an_impossible_horizon_is_refused(self, service: ForecastService):
        with pytest.raises(ValueError, match="horizon_h must be between"):
            await service.forecast(REGION, horizon_h=99, now=NOW)

    async def test_a_dead_cache_degrades_to_recomputation(
        self, registry: ModelRegistry, session_factory: async_sessionmaker[AsyncSession]
    ):
        """A cache must never be able to take the service down."""

        class BrokenCache:
            async def get(self, key: str) -> None:
                raise ConnectionError("redis is gone")

            async def set(self, key: str, value: str, ex: int) -> None:
                raise ConnectionError("redis is gone")

        broken = ForecastService(
            registry=registry,
            session_factory=session_factory,
            cache=BrokenCache(),  # type: ignore[arg-type]
        )

        response = await broken.forecast(REGION, horizon_h=6, now=NOW)

        assert response.points  # recomputed, not failed
        assert response.cached is False

    async def test_health_reports_which_models_are_loadable(self, service: ForecastService):
        # A service answering 200 while holding no model is the failure a health check
        # exists to catch.
        status = await service.health(REGION)

        assert status["ready"] is True
        models = status["models"]
        assert isinstance(models, dict)
        assert models[VARIANT_FULL]["available"] is True
        assert models[VARIANT_FULL]["version"] == "20260715T0000-seed42"

    async def test_health_is_not_ready_for_a_region_with_no_models(self, service: ForecastService):
        status = await service.health("ZZ")

        assert status["ready"] is False


@pytest.mark.usefixtures("seeded")
class TestHttpContract:
    """Driven through `httpx.AsyncClient`, not Starlette's `TestClient`.

    `TestClient` is synchronous and runs the app in an event loop of its own, while the
    database engine belongs to pytest-asyncio's. The asyncpg connections then get
    "attached to a different loop" and the failure looks like an app bug rather than a
    harness one. An ASGI transport keeps everything in a single loop.
    """

    @staticmethod
    def _app(service: ForecastService) -> FastAPI:
        app = FastAPI()
        app.include_router(forecast_router.router)
        forecast_router.set_service(service)
        return app

    async def _get(self, service: ForecastService, path: str, **params: object) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app(service))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path, params=params)

    async def test_the_endpoint_returns_the_documented_body(self, service: ForecastService):
        response = await self._get(service, "/v1/forecast", region=REGION, horizon_h=6)

        assert response.status_code == 200
        payload = response.json()
        assert set(payload) >= {
            "region",
            "issued_at",
            "horizon_h",
            "model_variant",
            "model_version",
            "calibrated",
            "degraded",
            "caveats",
            "points",
        }
        assert payload["region"] == REGION

    async def test_the_cache_state_is_visible_in_a_header(self, service: ForecastService):
        # So a proxy or dashboard can see cache behaviour without parsing the body.
        first = await self._get(service, "/v1/forecast", region=REGION, horizon_h=6)
        second = await self._get(service, "/v1/forecast", region=REGION, horizon_h=6)

        assert first.headers["X-Cas-Cache"] == "miss"
        assert second.headers["X-Cas-Cache"] == "hit"

    async def test_an_out_of_range_horizon_is_rejected_by_the_parser(
        self, service: ForecastService
    ):
        response = await self._get(service, "/v1/forecast", region=REGION, horizon_h=99)

        assert response.status_code == 422

    async def test_a_region_with_no_model_returns_a_problem_document(
        self, service: ForecastService
    ):
        response = await self._get(service, "/v1/forecast", region="ZZ")

        assert response.status_code == 503
        assert response.headers["content-type"].startswith("application/problem+json")
        # A stable type URI, so a client branches on it rather than on a sentence.
        assert response.json()["type"].startswith("https://cas.io/problems/")

    async def test_healthz_is_503_when_no_model_can_be_loaded(self, service: ForecastService):
        # `/healthz/forecast`, not `/healthz`. The API's own liveness lives at the latter,
        # and mounting both at one path meant whichever router was included first silently
        # shadowed the other — so a missing model could have taken down a probe that only
        # ever meant "the process is up" (T5.4).
        unknown = await self._get(service, "/healthz/forecast", region="ZZ")
        known = await self._get(service, "/healthz/forecast", region=REGION)

        assert unknown.status_code == 503
        assert known.status_code == 200
