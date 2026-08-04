"""Alembic runtime configuration (T0.4).

The DSN comes from the application's own `Settings` rather than from
`alembic.ini`, so migrations and the code can never disagree about which
database they are pointed at, and no credential is ever committed.

Migrations run **synchronously** via psycopg while the application uses asyncpg —
hence `sync_dsn`. Alembic's machinery is synchronous and there is nothing to gain
from fighting that here.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from cas.core.settings import load_settings

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

config.set_main_option("sqlalchemy.url", load_settings().db.sync_dsn)

# Autogenerate is deliberately NOT wired to the ORM metadata (which lands in
# T0.5). Hypertables, compression policies and the append-only trigger on
# job_events are TimescaleDB-specific DDL that autogenerate cannot see, so it
# would cheerfully propose dropping them. Migrations here are written by hand.
target_metadata = None


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting, for reviewing DDL before applying it."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
