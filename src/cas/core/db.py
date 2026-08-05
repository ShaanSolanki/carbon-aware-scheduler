"""Engine and session plumbing (T1.4).

One place that turns `Settings` into a working async engine, so that pool sizing,
the connect timeout and the DSN are decided once rather than per service. Until
now only the integration tests built an engine; the collector is the first
long-running process that needs one.

`session_scope` commits on success and rolls back on any exception. That is not
convenience — CONVENTIONS §7 requires that writes spanning tables are one
transaction, and a collector that committed a carbon series but not its matching
forecast would leave the database in a state no reader could interpret.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cas.core.settings import Settings

#: `pool_pre_ping` costs one cheap round trip per checkout and buys immunity to
#: the connection Postgres closed while the collector was sleeping between polls
#: — the failure mode of any process that holds a pool idle for 30 minutes.
_PRE_PING = True


def create_engine(settings: Settings, *, echo: bool = False) -> AsyncEngine:
    """An async engine built from the application's own DSN.

    The DSN comes from `settings.db.async_dsn` rather than being assembled here,
    so a bug in DSN construction surfaces in one place.
    """
    return create_async_engine(
        settings.db.async_dsn,
        echo=echo,
        pool_size=settings.db.pool_size,
        max_overflow=settings.db.max_overflow,
        pool_pre_ping=_PRE_PING,
        # A connect without a timeout hangs forever when the database is
        # unreachable, and takes the poll loop with it (ARCHITECTURE §11).
        connect_args={"timeout": settings.db.connect_timeout_s},
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """A session factory.

    `expire_on_commit=False` so objects stay readable after the transaction ends;
    otherwise every attribute access after a commit issues a fresh SELECT, which
    inside a poll loop is a surprising amount of traffic for no benefit.
    """
    return async_sessionmaker(engine, expire_on_commit=False)


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """One transaction. Commits on success, rolls back on any exception.

    Explicit rather than relying on a caller to remember: a half-written poll is
    worse than a skipped one, because the gap is invisible while the partial data
    looks complete.
    """
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except BaseException:
            await session.rollback()
            raise
