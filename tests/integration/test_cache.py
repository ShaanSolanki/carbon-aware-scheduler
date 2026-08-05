"""The Redis intensity cache (T1.6, the middle tier of ARCHITECTURE §11).

Real Redis, not a mock (CONVENTIONS §5). The one thing worth proving here is that
**expiry is Redis's job**: the TTL is set on the key, so there is no code path in
which a stale entry could be served by mistake. Staleness is not a check we could
forget to perform.

No test waits for a TTL to elapse — the assertion is on the key's TTL, which proves
the delegation without a `sleep()`.
"""

from datetime import UTC, datetime, timedelta

import pytest
import redis.asyncio as aioredis

from cas.core.models import IntensityObservation
from cas.data.cache import KEY_PREFIX, RedisIntensityCache

pytestmark = pytest.mark.integration

REGION = "TEST-CACHE"
BASE = datetime(2026, 7, 1, tzinfo=UTC)
KEY = f"{KEY_PREFIX}{REGION}"


def observations(count: int = 4) -> list[IntensityObservation]:
    return [
        IntensityObservation(
            region=REGION,
            ts=BASE + index * timedelta(minutes=30),
            intensity_gco2_kwh=100.0 + index,
            source="test-source",
            # Mixed, so a round-trip that dropped the flag is visible.
            is_estimated=index % 2 == 1,
        )
        for index in range(count)
    ]


@pytest.fixture
async def cache(redis_client: aioredis.Redis):  # type: ignore[type-arg]  # fixture is untyped
    await redis_client.delete(KEY)
    yield RedisIntensityCache(redis_client, ttl_s=90)
    await redis_client.delete(KEY)


class TestRoundTrip:
    async def test_a_stored_series_comes_back_intact(self, cache: RedisIntensityCache):
        original = observations()

        await cache.put(REGION, original)
        entry = await cache.get(REGION)

        assert entry is not None
        assert len(entry.observations) == len(original)
        for stored, expected in zip(entry.observations, original, strict=True):
            assert stored.ts == expected.ts
            assert stored.intensity_gco2_kwh == expected.intensity_gco2_kwh
            # The flag has to survive: it is what keeps a modelled value out of a
            # results table downstream (CONVENTIONS §10.4).
            assert stored.is_estimated == expected.is_estimated
            assert stored.source == expected.source

    async def test_timestamps_come_back_timezone_aware(self, cache: RedisIntensityCache):
        # A naive datetime out of the cache would be rejected by the model, or worse,
        # silently interpreted as local time (ARCHITECTURE §4).
        await cache.put(REGION, observations(1))

        entry = await cache.get(REGION)

        assert entry is not None
        assert entry.observations[0].ts.tzinfo is not None
        assert entry.stored_at.tzinfo is not None

    async def test_a_missing_key_is_a_miss(self, cache: RedisIntensityCache):
        assert await cache.get(REGION) is None

    async def test_a_second_put_replaces_the_first(self, cache: RedisIntensityCache):
        await cache.put(REGION, observations(4))
        await cache.put(REGION, observations(2))

        entry = await cache.get(REGION)

        assert entry is not None
        assert len(entry.observations) == 2


class TestExpiry:
    async def test_the_ttl_is_delegated_to_redis(
        self, cache: RedisIntensityCache, redis_client: aioredis.Redis
    ):
        """The whole staleness guarantee, in one assertion.

        Because the key expires server-side, an expired entry is simply *absent* —
        there is no branch where our code could compare a timestamp and get it
        wrong, and no way to serve stale data by forgetting a check.
        """
        await cache.put(REGION, observations())

        ttl = await redis_client.ttl(KEY)

        assert 0 < ttl <= 90

    async def test_a_ttl_below_one_second_is_refused(self, redis_client: aioredis.Redis):
        # A zero or negative TTL means "never expires" in some Redis clients and
        # "expire immediately" in others — neither is a cache.
        with pytest.raises(ValueError, match="at least 1 second"):
            RedisIntensityCache(redis_client, ttl_s=0)


class TestRobustness:
    async def test_an_empty_series_is_not_stored(
        self, cache: RedisIntensityCache, redis_client: aioredis.Redis
    ):
        """An empty response must not evict a good entry.

        Otherwise one quiet window would wipe the cache, and the next outage would
        fall straight past the cache tier to the seasonal profile.
        """
        await cache.put(REGION, observations())
        await cache.put(REGION, [])

        entry = await cache.get(REGION)
        assert entry is not None
        assert len(entry.observations) == 4
        assert await redis_client.exists(KEY) == 1

    async def test_an_unreadable_entry_is_treated_as_a_miss(
        self, cache: RedisIntensityCache, redis_client: aioredis.Redis
    ):
        """A cache must never be able to take the scheduler down.

        This can only happen across a model change, and the right response is to go
        to the source — not to raise out of a read path.
        """
        await redis_client.set(KEY, "not json at all", ex=90)

        assert await cache.get(REGION) is None

    async def test_a_structurally_wrong_entry_is_also_a_miss(
        self, cache: RedisIntensityCache, redis_client: aioredis.Redis
    ):
        # Valid JSON, wrong shape — the case a plain `json.loads` guard would miss.
        await redis_client.set(KEY, '{"stored_at":"2026-07-01T00:00:00+00:00"}', ex=90)

        assert await cache.get(REGION) is None

    async def test_regions_do_not_share_a_key(
        self, cache: RedisIntensityCache, redis_client: aioredis.Redis
    ):
        other = "TEST-CACHE-OTHER"
        try:
            await cache.put(REGION, observations(4))
            await cache.put(other, observations(2))

            mine = await cache.get(REGION)
            theirs = await cache.get(other)

            assert mine is not None and len(mine.observations) == 4
            assert theirs is not None and len(theirs.observations) == 2
        finally:
            await redis_client.delete(f"{KEY_PREFIX}{other}")
