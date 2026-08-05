"""The middle tier of the degradation ladder (T1.6, ARCHITECTURE §11).

live → **cache** → seasonal profile.

The cache holds the last series a region successfully fetched. Its job is narrow: a
source that is down for ten minutes should cost nothing at all, because the data
from ten minutes ago is still true. Only when the cache has expired does the
seasonal profile — modelled rather than observed — come into play.

TTL enforcement is Redis's, not ours. A key that has expired is simply absent, so
there is no code path in which a stale entry can be served by mistake: staleness is
not a check we could forget to perform.

The protocol exists so the provider can be tested without Redis. The Redis
implementation is covered by its own integration test — CONVENTIONS §5 says do not
mock the infrastructure, and it also says a unit test must not need it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import redis.asyncio as aioredis
from pydantic import TypeAdapter, ValidationError

from cas.core.logging import get_logger
from cas.core.models import IntensityObservation
from cas.core.timeutil import utcnow

log = get_logger(__name__)

_SERIES = TypeAdapter(list[IntensityObservation])

#: Redis key namespace. Prefixed so a shared Redis is legible in `KEYS cas:*`.
KEY_PREFIX = "cas:intensity:"


@dataclass(frozen=True)
class CachedSeries:
    """A series and when it was stored."""

    stored_at: datetime
    observations: list[IntensityObservation]


class IntensityCache(Protocol):
    """What the provider needs from a cache, and nothing more."""

    async def get(self, region: str) -> CachedSeries | None: ...

    async def put(self, region: str, observations: Sequence[IntensityObservation]) -> None: ...


class RedisIntensityCache:
    """Redis-backed cache with a server-side TTL."""

    # `Redis[Any]`: the client is generic over its decode setting, and this cache
    # handles both str and bytes in `_decode` precisely so a caller's
    # `decode_responses` choice is not our business.
    def __init__(self, client: aioredis.Redis[Any], *, ttl_s: int) -> None:
        if ttl_s < 1:
            raise ValueError(f"ttl_s must be at least 1 second, got {ttl_s}")
        self._client = client
        self._ttl_s = ttl_s

    def _key(self, region: str) -> str:
        return f"{KEY_PREFIX}{region}"

    async def get(self, region: str) -> CachedSeries | None:
        raw = await self._client.get(self._key(region))
        if raw is None:
            return None
        try:
            payload = _decode(raw)
        except (ValidationError, ValueError) as exc:
            # A cache entry we cannot parse is a cache miss, not a crash. It can
            # only happen across a model change, and the correct response is to go
            # to the source — never to take the scheduler down over a cache.
            log.warning("cache.unreadable", region=region, error=str(exc), action="treated as miss")
            return None
        return payload

    async def put(self, region: str, observations: Sequence[IntensityObservation]) -> None:
        if not observations:
            # Caching nothing would let an empty response evict a good entry, and
            # then a later outage would fall straight through to the profile.
            return
        stored_at = utcnow()
        body = (
            '{"stored_at":"'
            + stored_at.isoformat()
            + '","observations":'
            + _SERIES.dump_json(list(observations)).decode()
            + "}"
        )
        await self._client.set(self._key(region), body, ex=self._ttl_s)


def _decode(raw: str | bytes) -> CachedSeries:
    """Parse an entry, raising `ValueError` on anything unexpected.

    Every failure mode is funnelled into `ValueError` on purpose. A missing key
    would otherwise surface as `KeyError`, which the caller does not catch — and a
    cache read that raises would take down the read path it exists to protect. That
    is not hypothetical: the structurally-wrong-entry test caught exactly this.
    """
    text = raw.decode() if isinstance(raw, bytes) else raw
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("cache entry is not an object")

    stored_at = payload.get("stored_at")
    series = payload.get("observations")
    if not isinstance(stored_at, str) or not isinstance(series, list):
        raise ValueError("cache entry is missing 'stored_at' or 'observations'")

    return CachedSeries(
        stored_at=datetime.fromisoformat(stored_at),
        observations=_SERIES.validate_python(series),
    )


class NullIntensityCache:
    """A cache that stores nothing.

    For runs with no Redis — a one-off CLI invocation, say. Named and explicit
    rather than passing `None` around, so "there is no cache" is a decision visible
    at the construction site instead of a null check in every method.
    """

    async def get(self, region: str) -> CachedSeries | None:
        return None

    async def put(self, region: str, observations: Sequence[IntensityObservation]) -> None:
        return None
