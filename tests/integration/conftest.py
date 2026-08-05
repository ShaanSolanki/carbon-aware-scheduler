"""Fixtures for tests that need real Postgres and Redis (CONVENTIONS §5).

The DB is never mocked. These tests talk to the containers `make up` starts.

**The integration suite runs against its own database.** Not the one the
application uses — a sibling named `<name>_test`, created and migrated on demand.
This is structural, not tidiness: a T0.4 fixture truncates `carbon_intensity`
after every test, which was harmless while the development database was scratch
space and destructive the moment T1.5 loaded two years of real history into it.
Two `make check` runs later, the input to every Phase 1 figure was gone. Scoping
that one truncate would have fixed the symptom; a separate database removes the
whole class of problem, including for Phase 2's training data and Phase 6's
evaluation runs, which will live in the same place.

**Skipping policy.** On a developer machine with the infra down, these skip with
a clear reason — otherwise `make check` would be unrunnable without Docker. In
CI, `CAS_REQUIRE_INFRA=1` turns a skip into a failure, so a silently-skipped
integration suite can never be mistaken for a passing one.
"""

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import psycopg
import pytest
import redis.asyncio as aioredis
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cas.core.db import create_session_factory
from cas.core.settings import Settings, load_settings

REQUIRE_INFRA = os.environ.get("CAS_REQUIRE_INFRA") == "1"

#: Appended to the configured database name. Never the application's own database.
TEST_DB_SUFFIX = "_test"

REPO_ROOT = Path(__file__).resolve().parents[2]


def _unavailable(component: str, exc: Exception) -> None:
    """Skip locally, fail in CI."""
    message = (
        f"{component} is not reachable ({type(exc).__name__}: {exc}). Run `make up` to start it."
    )
    if REQUIRE_INFRA:
        pytest.fail(f"CAS_REQUIRE_INFRA=1 but {message}")
    pytest.skip(message)


@pytest.fixture(scope="session")
def app_settings() -> Settings:
    """The application's real configuration — the database tests must not touch."""
    return load_settings()


@pytest.fixture(scope="session")
def settings(app_settings: Settings, _prepared_test_database: str) -> Settings:
    """Configuration pointed at the dedicated test database.

    Every integration fixture below builds on this, so a test cannot reach the
    application's data by forgetting to opt out.
    """
    return load_settings(
        db={**app_settings.db.model_dump(), "name": _prepared_test_database},
    )


@pytest.fixture(scope="session")
def _prepared_test_database(app_settings: Settings) -> Iterator[str]:
    """Create the test database if absent, then migrate it to head.

    Migrations rather than `metadata.create_all`: the schema contains hypertables,
    a compression policy and the append-only trigger, none of which the ORM
    metadata describes (T0.4). Running the real migrations here also means the
    integration suite exercises them on every fresh checkout.
    """
    name = app_settings.db.name + TEST_DB_SUFFIX
    admin_dsn = app_settings.db.sync_dsn.replace("postgresql+psycopg://", "postgresql://")

    try:
        # autocommit: CREATE DATABASE cannot run inside a transaction.
        with psycopg.connect(admin_dsn, autocommit=True) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
            ).fetchone()
            if exists is None:
                conn.execute(f'CREATE DATABASE "{name}"')
    except psycopg.Error as exc:
        _unavailable("Postgres", exc)

    test_dsn = admin_dsn.rsplit("/", 1)[0] + f"/{name}"
    with psycopg.connect(test_dsn, autocommit=True) as conn:
        # The image installs the extension into the default database only; a
        # freshly created sibling has to ask for it, or `create_hypertable` fails.
        conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")

    # `migrations/env.py` reads the DSN from `Settings`, so the override has to be
    # an environment variable rather than an alembic option.
    previous = os.environ.get("CAS_DB__NAME")
    os.environ["CAS_DB__NAME"] = name
    try:
        config = Config(str(REPO_ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
        command.upgrade(config, "head")
    finally:
        if previous is None:
            os.environ.pop("CAS_DB__NAME", None)
        else:
            os.environ["CAS_DB__NAME"] = previous

    yield name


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
async def session_factory(pg_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """A committing session factory, for code that manages its own transactions.

    Distinct from the `session` fixture above, which rolls back. The collector owns
    its transaction boundary — that is the thing under test — so it cannot be handed
    a session that will be discarded. Tests using this fixture clean up their own
    rows, and use a region name no real poll would produce.
    """
    return create_session_factory(pg_engine)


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
