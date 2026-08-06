"""Fixtures shared by every suite that needs the dedicated test database.

Lifted out of `tests/integration/conftest.py` when T3.9's property suite came to need the
same database. Two copies of "create and migrate the test database" would be two chances
to disagree about which database that is — and the last time this project got that wrong
it destroyed two years of collected history (see the integration conftest's docstring).

**The test database is never the application's.** It is a sibling named `<name>_test`,
created and migrated on demand. Nothing here touches the database the collector writes to.
"""

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from cas.core.settings import Settings, load_settings

#: In CI a missing container is a failure; on a developer machine it is a skip, so that
#: `make check` stays runnable without Docker. A silently-skipped integration suite must
#: never be mistakable for a passing one.
REQUIRE_INFRA = os.environ.get("CAS_REQUIRE_INFRA") == "1"

TEST_DB_SUFFIX = "_test"

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unavailable(component: str, exc: Exception) -> None:
    """Skip locally, fail in CI."""
    message = (
        f"{component} is not reachable ({type(exc).__name__}: {exc}). Run `make up` to start it."
    )
    if REQUIRE_INFRA:
        pytest.fail(f"CAS_REQUIRE_INFRA=1 but {message}")
    pytest.skip(message)


@pytest.fixture(scope="session")
def unavailable() -> Callable[[str, Exception], None]:
    """The skip-or-fail helper, injected rather than imported.

    A fixture because `tests/` is not an importable package — pytest merges conftest
    files, it does not put them on `sys.path`. Injection is how a nested conftest reaches
    a parent's helper without either duplicating it or making the test tree a package.
    """
    return _unavailable


@pytest.fixture(scope="session")
def app_settings() -> Settings:
    """The application's real configuration — the database tests must not touch."""
    return load_settings()


@pytest.fixture(scope="session")
def settings(app_settings: Settings, _prepared_test_database: str) -> Settings:
    """Configuration pointed at the dedicated test database.

    Every database fixture builds on this, so a test cannot reach the application's data
    by forgetting to opt out.
    """
    return load_settings(
        db={**app_settings.db.model_dump(), "name": _prepared_test_database},
    )


@pytest.fixture(scope="session")
def _prepared_test_database(app_settings: Settings) -> Iterator[str]:
    """Create the test database if absent, then migrate it to head.

    Migrations rather than `metadata.create_all`: the schema contains hypertables, a
    compression policy and the append-only trigger, none of which the ORM metadata
    describes (T0.4). Running the real migrations here also means every suite exercises
    them on a fresh checkout.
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
        # The image installs the extension into the default database only; a freshly
        # created sibling has to ask for it, or `create_hypertable` fails.
        conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")

    # `migrations/env.py` reads the DSN from `Settings`, so the override has to be an
    # environment variable rather than an alembic option.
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
