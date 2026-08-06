"""Single-holder tick lock on Redis (T3.5, ARCHITECTURE §6).

Only one re-optimisation tick may run at a time. Two concurrent ticks would each solve the
whole live queue against the same forecast and then race to write conflicting placements,
so the last writer wins and the plan that reaches the database is whichever tick finished
second — not the one anybody reasoned about.

Two details make this a lock rather than a flag.

**A TTL, so a crashed holder cannot wedge the scheduler forever.** A process that dies
mid-tick releases nothing; without an expiry the queue would stop being re-optimised until
someone noticed. The TTL must exceed the solver's time limit by a comfortable margin, or
the lock expires *during* a legitimate solve and a second tick starts alongside the first.
`for_solver` computes that and the constructor refuses anything shorter.

**Release is a compare-and-delete, not a delete.** If a tick overruns its TTL the lock has
already gone to someone else, and an unconditional `DEL` would delete *their* lock — turning
one late tick into two concurrent ones, which is the exact failure the lock exists to
prevent. The token check makes releasing someone else's lock impossible rather than
unlikely.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from types import TracebackType
from typing import cast

import redis.asyncio as aioredis

from cas.core.logging import get_logger

log = get_logger(__name__)

KEY = "cas:scheduler:tick"

#: How much longer the lock lives than the solve it protects. A solve that overruns its
#: own limit — a slow machine, a swap storm — must not lose the lock while still running.
TTL_HEADROOM = 3.0

#: Delete the key only if it still holds our token. Redis runs this atomically, which a
#: GET-then-DEL from the client cannot be.
_RELEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
else
    return 0
end
"""


def for_solver(solver_time_limit_s: float) -> int:
    """A TTL, in milliseconds, safely longer than a solve."""
    return int(solver_time_limit_s * TTL_HEADROOM * 1000)


@dataclass
class TickLock:
    """An async context manager whose value says whether the lock was taken.

    Deliberately not raising when the lock is held elsewhere: a skipped tick is the normal,
    expected outcome of two schedulers running, not an error. The caller checks `acquired`
    and returns.
    """

    redis: aioredis.Redis[bytes]
    ttl_ms: int
    key: str = KEY
    acquired: bool = False
    _token: str = ""

    def __post_init__(self) -> None:
        if self.ttl_ms < 1000:
            raise ValueError(
                f"tick lock ttl of {self.ttl_ms}ms is too short to protect a solve; "
                "use `for_solver(solver_time_limit_s)`"
            )

    async def __aenter__(self) -> TickLock:
        # A fresh token per acquisition, so a lock reacquired after an expiry is not
        # mistaken for the same one by a late release from the previous holder.
        self._token = uuid.uuid4().hex
        self.acquired = bool(await self.redis.set(self.key, self._token, nx=True, px=self.ttl_ms))
        if not self.acquired:
            log.info("scheduler.tick_skipped", reason="another tick holds the lock")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Release on every path, including an exception.

        This is `__aexit__` rather than a `finally` at the call site so that the release
        cannot be forgotten by a future caller — a tick that raises and keeps the lock
        stops the scheduler until the TTL expires, and the TTL is deliberately long.
        """
        if not self.acquired:
            return
        try:
            # `eval` is untyped in redis-py's stubs; the cast states the contract the Lua
            # script actually has (1 when it deleted our key, 0 when it did not).
            released = cast(
                "int",
                await self.redis.eval(  # type: ignore[no-untyped-call]
                    _RELEASE_SCRIPT, 1, self.key, self._token
                ),
            )
        except Exception as release_error:
            # Broad on purpose: the lock expires on its own, so a failed release costs one
            # delayed tick. Letting it propagate would replace the caller's real exception
            # with a Redis error and lose the reason the tick failed.
            log.warning("scheduler.lock_release_failed", error=str(release_error))
            return
        if not released:
            # The tick outlived its own lock. Nothing is corrupted — but another tick may
            # have been running alongside this one, and that is worth knowing about.
            log.warning(
                "scheduler.lock_expired_before_release",
                ttl_ms=self.ttl_ms,
                note="the tick outran its lock; a concurrent tick was possible",
            )
