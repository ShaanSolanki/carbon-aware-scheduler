"""Infrastructure smoke tests (T0.3).

Proves the containers `make up` starts are actually usable by this application:
the DSN the settings layer builds connects, TimescaleDB is present (T0.4's
hypertables depend on it), and both stores round-trip a value.

Cheap to run and worth having: "the container is healthy" and "the application
can use it" are different claims, and the healthcheck only establishes the first.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = pytest.mark.integration


class TestPostgres:
    async def test_connects_and_answers(self, pg_engine: AsyncEngine):
        async with pg_engine.connect() as conn:
            assert (await conn.execute(text("SELECT 1"))).scalar_one() == 1

    async def test_server_is_postgres_15(self, pg_engine: AsyncEngine):
        # The image tag is pinned; this catches an accidental unpin (D-009).
        async with pg_engine.connect() as conn:
            version = (await conn.execute(text("SHOW server_version"))).scalar_one()
        assert str(version).startswith("15."), f"expected Postgres 15, got {version}"

    async def test_timescaledb_extension_is_installed(self, pg_engine: AsyncEngine):
        # Without this, every hypertable in T0.4 fails and the whole time-series
        # schema silently degrades to plain tables.
        async with pg_engine.connect() as conn:
            installed = (
                await conn.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
                )
            ).scalar_one_or_none()
        assert installed is not None, "timescaledb extension is not installed"

    async def test_round_trips_a_value(self, pg_engine: AsyncEngine):
        # A temp table: no migration needed, and nothing survives the connection.
        async with pg_engine.begin() as conn:
            await conn.execute(
                text("CREATE TEMPORARY TABLE smoke (k text PRIMARY KEY, v double precision)")
            )
            await conn.execute(
                text("INSERT INTO smoke (k, v) VALUES (:k, :v)"),
                {"k": "intensity_gco2_kwh", "v": 213.5},
            )
            got = (
                await conn.execute(
                    text("SELECT v FROM smoke WHERE k = :k"), {"k": "intensity_gco2_kwh"}
                )
            ).scalar_one()
        assert got == pytest.approx(213.5)

    async def test_timestamptz_survives_the_round_trip_as_utc(self, pg_engine: AsyncEngine):
        # ARCHITECTURE §4 is only true end-to-end if the DB preserves offsets.
        async with pg_engine.begin() as conn:
            row = (
                await conn.execute(
                    text("SELECT '2026-03-15T10:00:00+05:30'::timestamptz AT TIME ZONE 'UTC'")
                )
            ).scalar_one()
        assert (row.hour, row.minute) == (4, 30)


class TestRedis:
    async def test_ping(self, redis_client):
        assert await redis_client.ping() is True

    async def test_round_trips_a_value(self, redis_client):
        key = "cas:smoke:round-trip"
        try:
            await redis_client.set(key, "42", ex=30)
            assert await redis_client.get(key) == "42"
        finally:
            await redis_client.delete(key)

    async def test_supports_the_locking_primitive_the_scheduler_needs(self, redis_client):
        # ARCHITECTURE §6: exactly one scheduler tick may solve at a time. The
        # lock is SET NX with a TTL, so verify both halves of that behaviour.
        key = "cas:smoke:lock"
        try:
            assert await redis_client.set(key, "tick-1", nx=True, ex=30) is True
            # A second tick must not be able to take the same lock.
            assert await redis_client.set(key, "tick-2", nx=True, ex=30) is None
            assert 0 < await redis_client.ttl(key) <= 30
        finally:
            await redis_client.delete(key)

    async def test_supports_pubsub_for_dashboard_updates(self, redis_client):
        # ARCHITECTURE §10: the SSE stream is fed by Redis pub/sub.
        channel = "cas:smoke:events"
        pubsub = redis_client.pubsub()
        try:
            await pubsub.subscribe(channel)
            assert (await pubsub.get_message(timeout=5.0))["type"] == "subscribe"
            await redis_client.publish(channel, "dispatched")
            message = await pubsub.get_message(timeout=5.0)
            assert message is not None, "no message received on the channel"
            assert message["data"] == "dispatched"
        finally:
            await pubsub.aclose()
