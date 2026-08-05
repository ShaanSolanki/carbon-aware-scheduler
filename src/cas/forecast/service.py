"""The forecast service (T2.6, ARCHITECTURE §10).

Assembles a forecast from the pieces the earlier tasks built — history through the
leakage-safe loader, weather, the registry's variant choice, the calibrated interval —
and caches the result per settlement slot.

**Why the cache is keyed on the slot rather than on a TTL alone.** Every request inside
the same half hour is asking the same question: the newest observation has not changed,
so neither has the answer. Re-running inference per request would burn CPU producing
identical numbers. The key is `(region, horizon, slot)`, and the TTL is a backstop for
eviction rather than the correctness mechanism.

**The TTL is shorter than the collector interval, deliberately.** A cached forecast must
never outlive the arrival of data that would change it. Longer, and the service would
keep serving a forecast built without the observation that just landed.

Every response carries `model_variant`, `model_version` and any caveats. A consumer that
cannot tell a degraded forecast from a healthy one is being handed an accuracy it did not
ask for (T2.5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.logging import get_logger
from cas.core.metrics import FORECAST_REQUESTS
from cas.core.timeutil import ensure_utc, utcnow
from cas.forecast.loader import load_history, load_weather_forecast
from cas.forecast.registry import (
    ForecastResult,
    ModelRegistry,
    current_slot,
    forecast_with_fallback,
    horizon_targets,
)

log = get_logger(__name__)

KEY_PREFIX = "cas:forecast:"

#: Cache lifetime. Must stay below `sources.collect_interval_s` (1800s) so a cached
#: forecast cannot outlive the observation that would change it.
DEFAULT_TTL_S = 900

DEFAULT_HORIZON_H = 48
MAX_HORIZON_H = 48


@dataclass(frozen=True)
class ForecastResponse:
    """What the API returns. Serialisable, and honest about its own provenance."""

    region: str
    issued_at: str
    horizon_h: int
    model_variant: str
    model_version: str
    calibrated: bool
    degraded: bool
    caveats: list[str]
    points: list[dict[str, object]]
    cached: bool = False

    @classmethod
    def of(cls, result: ForecastResult, horizon_h: int) -> ForecastResponse:
        return cls(
            region=result.region,
            issued_at=result.issued_at.isoformat(),
            horizon_h=horizon_h,
            model_variant=result.model_variant,
            model_version=result.model_version,
            calibrated=result.calibrated,
            degraded=result.degraded,
            caveats=result.caveats,
            points=[
                {
                    "ts": prediction.target_ts.isoformat(),
                    "q50": round(prediction.q50, 3),
                    "q10": None if prediction.q10 is None else round(prediction.q10, 3),
                    "q90": None if prediction.q90 is None else round(prediction.q90, 3),
                }
                for prediction in result.predictions
            ],
        )

    def to_json(self) -> str:
        payload = {
            "region": self.region,
            "issued_at": self.issued_at,
            "horizon_h": self.horizon_h,
            "model_variant": self.model_variant,
            "model_version": self.model_version,
            "calibrated": self.calibrated,
            "degraded": self.degraded,
            "caveats": self.caveats,
            "points": self.points,
        }
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> ForecastResponse:
        text = raw.decode() if isinstance(raw, bytes) else raw
        payload = json.loads(text)
        return cls(cached=True, **payload)


class ForecastService:
    """Serves forecasts, cached per settlement slot."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        session_factory: async_sessionmaker[AsyncSession],
        cache: aioredis.Redis[bytes] | None = None,
        ttl_s: int = DEFAULT_TTL_S,
        collect_interval_s: int | None = None,
    ) -> None:
        if collect_interval_s is not None and ttl_s >= collect_interval_s:
            # Refused at construction rather than documented as a caution: a TTL longer
            # than the collect interval means the service keeps serving a forecast built
            # without the observation that just arrived, and nothing about the response
            # would reveal it.
            raise ValueError(
                f"forecast cache ttl_s ({ttl_s}) must be shorter than the collector "
                f"interval ({collect_interval_s}s), or a cached forecast outlives the "
                "data that would change it"
            )
        self._registry = registry
        self._session_factory = session_factory
        self._cache = cache
        self._ttl_s = ttl_s

    def _key(self, region: str, horizon_h: int, slot: datetime) -> str:
        return f"{KEY_PREFIX}{region}:{horizon_h}:{slot.isoformat()}"

    async def forecast(
        self,
        region: str,
        *,
        horizon_h: int = DEFAULT_HORIZON_H,
        now: datetime | None = None,
    ) -> ForecastResponse:
        """A forecast for `region` over the next `horizon_h` hours."""
        if not 1 <= horizon_h <= MAX_HORIZON_H:
            raise ValueError(f"horizon_h must be between 1 and {MAX_HORIZON_H}, got {horizon_h}")

        moment = ensure_utc(now) if now is not None else utcnow()
        slot = current_slot(moment)
        key = self._key(region, horizon_h, slot)

        cached = await self._read_cache(key)
        if cached is not None:
            FORECAST_REQUESTS.labels(region=region, outcome="cache_hit").inc()
            return cached

        response = await self._compute(region, horizon_h, slot)
        await self._write_cache(key, response)
        FORECAST_REQUESTS.labels(
            region=region, outcome="degraded" if response.degraded else "computed"
        ).inc()
        return response

    async def _compute(self, region: str, horizon_h: int, slot: datetime) -> ForecastResponse:
        """Build a forecast as of `slot`.

        `issued_at` is the slot, not the wall clock. Two requests in the same half hour
        must produce the same forecast, and a wall-clock issue time would shift every
        lag by minutes and make the cached and freshly computed answers differ.
        """
        targets = horizon_targets(slot, horizon_h)
        async with session_scope(self._session_factory) as session:
            history = await load_history(session, region, slot)
            weather = await load_weather_forecast(session, region, targets)

        result = forecast_with_fallback(
            registry=self._registry,
            region=region,
            history=history,
            weather=weather,
            targets=targets,
        )
        if result.caveats:
            log.warning(
                "service.forecast_degraded",
                region=region,
                variant=result.model_variant,
                caveats=result.caveats,
            )
        return ForecastResponse.of(result, horizon_h)

    async def _read_cache(self, key: str) -> ForecastResponse | None:
        if self._cache is None:
            return None
        try:
            raw = await self._cache.get(key)
        except Exception as exc:
            # Deliberately broad. A cache must never be able to take the service down, and
            # any Redis failure is a miss: recomputing is slower, not wrong.
            log.warning("service.cache_unavailable", error=str(exc), action="treated as a miss")
            return None
        if raw is None:
            return None
        try:
            return ForecastResponse.from_json(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("service.cache_unreadable", key=key, error=str(exc))
            return None

    async def _write_cache(self, key: str, response: ForecastResponse) -> None:
        if self._cache is None:
            return
        try:
            await self._cache.set(key, response.to_json(), ex=self._ttl_s)
        except Exception as exc:
            # Broad for the same reason as the read path: a failed cache write must cost
            # a future cache hit, never the response in hand.
            log.warning("service.cache_write_failed", error=str(exc))

    async def health(self, region: str) -> dict[str, object]:
        """Model load status for `/healthz`.

        Reports what is loadable rather than merely that the process is alive: a service
        that answers 200 while holding no model is the failure mode a health check exists
        to catch.
        """
        from cas.forecast.model import VARIANT_FULL, VARIANT_NO_WEATHER

        variants: dict[str, object] = {}
        for variant in (VARIANT_FULL, VARIANT_NO_WEATHER):
            version = self._registry.latest_version(region, variant)
            if version is None:
                variants[variant] = {"available": False}
                continue
            try:
                loaded = self._registry.load(region, variant, version)
            except (FileNotFoundError, ValueError) as exc:
                variants[variant] = {"available": False, "error": str(exc)}
                continue
            variants[variant] = {
                "available": True,
                "version": version,
                "calibrated": loaded.calibrated,
                "trained_to": loaded.metadata.train_end,
            }

        any_usable = any(
            isinstance(state, dict) and state.get("available") for state in variants.values()
        )
        return {
            "region": region,
            "ready": any_usable,
            "cache": "redis" if self._cache is not None else "disabled",
            "ttl_s": self._ttl_s,
            "models": variants,
        }


def registry_from_settings(model_dir: Path) -> ModelRegistry:
    return ModelRegistry(model_dir)
