"""Fixtures for tests that need real Postgres and Redis (CONVENTIONS §5).

The DB is never mocked. These tests talk to the containers `make up` starts.

**Skipping policy.** On a developer machine with the infra down, these skip with
a clear reason — otherwise `make check` would be unrunnable without Docker. In
CI, `CAS_REQUIRE_INFRA=1` turns a skip into a failure, so a silently-skipped
integration suite can never be mistaken for a passing one.
"""

import os
from collections.abc import AsyncIterator

import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cas.core.settings import Settings, load_settings

REQUIRE_INFRA = os.environ.get("CAS_REQUIRE_INFRA") == "1"


def _unavailable(component: str, exc: Exception) -> None:
    """Skip locally, fail in CI."""
    message = (
        f"{component} is not reachable ({type(exc).__name__}: {exc}). Run `make up` to start it."
    )
    if REQUIRE_INFRA:
        pytest.fail(f"CAS_REQUIRE_INFRA=1 but {message}")
    pytest.skip(message)


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Real configuration, including `.env`, so the DSNs match what compose serves."""
    return load_settings()


@pytest.fixture
async def pg_engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    """An async engine built from the application's own DSN.

    Deliberately uses `settings.db.async_dsn` rather than a hand-written URL, so
    that a bug in DSN construction fails here instead of at first real use.
    """
    engine = create_async_engine(settings.db.async_dsn, pool_pre_ping=True)
    try:
        async with engine.connect():
            pass
    except Exception as exc:
        await engine.dispose()
        _unavailable("Postgres", exc)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def session(pg_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """An ORM session that always rolls back.

    Every test gets a clean database without a truncate step, and nothing a test
    writes can leak into the next one. Rollback also sidesteps the append-only
    trigger on `job_events`, which would refuse a DELETE-based cleanup.
    """
    factory = async_sessionmaker(pg_engine, expire_on_commit=False)
    async with factory() as db, db.begin() as transaction:
        yield db
        await transaction.rollback()


@pytest.fixture
async def redis_client(settings: Settings) -> AsyncIterator[aioredis.Redis]:
    client: aioredis.Redis = aioredis.from_url(settings.redis.url, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        _unavailable("Redis", exc)
    try:
        yield client
    finally:
        await client.aclose()
