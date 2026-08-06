"""Fixtures for tests that need real Postgres and Redis (CONVENTIONS §5).

The DB is never mocked. These tests talk to the containers `make up` starts.

**The integration suite runs against its own database.** Not the one the
application uses — a sibling named `<name>_test`, created and migrated on demand
by `tests/conftest.py`. This is structural, not tidiness: a T0.4 fixture truncates
`carbon_intensity` after every test, which was harmless while the development
database was scratch space and destructive the moment T1.5 loaded two years of
real history into it. Two `make check` runs later, the input to every Phase 1
figure was gone. Scoping that one truncate would have fixed the symptom; a
separate database removes the whole class of problem, including for Phase 2's
training data and Phase 6's evaluation runs, which live in the same place.

The database-preparation fixtures moved up to `tests/conftest.py` when T3.9's
property suite came to need them too. Two copies of "which database is the test
one" would be two chances to get that answer wrong.
"""

from collections.abc import AsyncIterator, Callable

import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cas.core.db import create_session_factory
from cas.core.settings import Settings

Unavailable = Callable[[str, Exception], None]


@pytest.fixture
async def pg_engine(settings: Settings, unavailable: Unavailable) -> AsyncIterator[AsyncEngine]:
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
        unavailable("Postgres", exc)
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
async def session_factory(pg_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """A committing session factory, for code that manages its own transactions.

    Distinct from the `session` fixture above, which rolls back. The collector owns
    its transaction boundary — that is the thing under test — so it cannot be handed
    a session that will be discarded. Tests using this fixture clean up their own
    rows, and use a region name no real poll would produce.
    """
    return create_session_factory(pg_engine)


@pytest.fixture
async def redis_client(
    settings: Settings, unavailable: Unavailable
) -> AsyncIterator[aioredis.Redis]:
    client: aioredis.Redis = aioredis.from_url(settings.redis.url, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        unavailable("Redis", exc)
    try:
        yield client
    finally:
        await client.aclose()
