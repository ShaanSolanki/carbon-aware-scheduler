"""Per-source circuit breaker (T1.4, ARCHITECTURE §11).

The adapters already retry transient failures with a bounded budget. The breaker
answers a different question: *should we even try?* A source that has been down for
ten minutes does not need every poll to spend four retries rediscovering that,
which is both wasted latency inside the loop and needless load on a service that is
already struggling.

Three states, and the important one is `HALF_OPEN`. Without it, recovery depends on
either a timer that reopens blindly or a human noticing. With it, the first poll
after the cooldown is allowed through as a probe: if it works the breaker closes,
if it fails the cooldown restarts. A single probe, not a thundering herd.

**A failed probe goes straight back to OPEN.** It does not need to accumulate
`fail_threshold` failures again — the source has already proven itself down, and
letting `fail_threshold - 1` more polls through would defeat the point.

The clock is injected. `utcnow` is the default; tests pass a controllable one, so
cooldown behaviour is tested without a `sleep()` (CONVENTIONS §5).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow

log = get_logger(__name__)


class BreakerState(StrEnum):
    """Named rather than boolean, because `HALF_OPEN` is a real third state.

    Collapsing it into "open but the cooldown expired" is how a probe turns into
    every queued caller retrying at once.
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Consecutive-failure breaker for one named source."""

    def __init__(
        self,
        name: str,
        *,
        fail_threshold: int = 5,
        cooldown_s: int = 300,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        if fail_threshold < 1:
            raise ValueError(f"fail_threshold must be at least 1, got {fail_threshold}")
        if cooldown_s < 1:
            raise ValueError(f"cooldown_s must be at least 1, got {cooldown_s}")
        self.name = name
        self._fail_threshold = fail_threshold
        self._cooldown = timedelta(seconds=cooldown_s)
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: datetime | None = None

    @property
    def state(self) -> BreakerState:
        """The current state, **without** advancing the cooldown.

        Reading state must not have an effect. `allow()` is what performs the
        `OPEN → HALF_OPEN` transition, so that a metrics scrape or a log line
        cannot accidentally release a probe.
        """
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow(self) -> bool:
        """Whether a call may proceed now, moving to `HALF_OPEN` if it is due.

        Returns True for `CLOSED`, True exactly once for a cooldown that has
        elapsed, and False while `OPEN`. A `HALF_OPEN` breaker refuses further
        calls until the outstanding probe reports back — otherwise a concurrent
        poll and a scheduler tick would both probe a source that is still down.
        """
        if self._state is BreakerState.CLOSED:
            return True
        if self._state is BreakerState.HALF_OPEN:
            return False
        if self._opened_at is not None and self._clock() - self._opened_at >= self._cooldown:
            self._state = BreakerState.HALF_OPEN
            log.info(
                "breaker.half_open",
                source=self.name,
                cooldown_s=int(self._cooldown.total_seconds()),
                note="allowing a single probe",
            )
            return True
        return False

    def record_success(self) -> None:
        """Close the breaker and forget the failure history."""
        if self._state is not BreakerState.CLOSED:
            log.info("breaker.closed", source=self.name, after=str(self._state))
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        """Count a failure, opening the breaker at the threshold.

        A failure while `HALF_OPEN` reopens immediately and restarts the cooldown:
        the probe was the test, and it failed.
        """
        if self._state is BreakerState.HALF_OPEN:
            self._open("probe failed")
            return

        self._consecutive_failures += 1
        if self._consecutive_failures >= self._fail_threshold:
            self._open(f"{self._consecutive_failures} consecutive failures")

    def _open(self, reason: str) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        # WARNING, not ERROR: degraded but handled, and the collector keeps
        # running (CONVENTIONS §6). An ERROR here would page someone for a
        # condition the system is designed to absorb.
        log.warning(
            "breaker.open",
            source=self.name,
            reason=reason,
            cooldown_s=int(self._cooldown.total_seconds()),
        )


class BreakerRegistry:
    """One breaker per source name, created on first use.

    Per source, not per region: two regions served by one adapter share an
    upstream, so an outage should stop both. Keying by region would let a
    dead API be retried once per configured region on every poll.
    """

    def __init__(
        self,
        *,
        fail_threshold: int = 5,
        cooldown_s: int = 300,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._fail_threshold = fail_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def for_source(self, name: str) -> CircuitBreaker:
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(
                name,
                fail_threshold=self._fail_threshold,
                cooldown_s=self._cooldown_s,
                clock=self._clock,
            )
            self._breakers[name] = breaker
        return breaker

    def snapshot(self) -> dict[str, BreakerState]:
        """Current state of every known breaker, for logging and the API."""
        return {name: breaker.state for name, breaker in self._breakers.items()}
