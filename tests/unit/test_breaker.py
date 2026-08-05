"""Per-source circuit breaker (T1.4).

The clock is injected, so every cooldown here is tested by moving a variable rather
than by sleeping (CONVENTIONS §5). A test that actually waited out a 300-second
cooldown is a test nobody runs.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.data.breaker import BreakerRegistry, BreakerState, CircuitBreaker


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 8, 5, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def make_breaker(clock: FakeClock, **kwargs: int) -> CircuitBreaker:
    defaults: dict[str, int] = {"fail_threshold": 3, "cooldown_s": 60}
    defaults.update(kwargs)
    return CircuitBreaker("test-source", clock=clock, **defaults)  # type: ignore[arg-type]  # ints


class TestConstruction:
    def test_starts_closed(self, clock: FakeClock):
        assert make_breaker(clock).state is BreakerState.CLOSED

    def test_a_threshold_below_one_is_refused(self, clock: FakeClock):
        # A threshold of 0 would open the breaker before anything had failed.
        with pytest.raises(ValueError, match="at least 1"):
            make_breaker(clock, fail_threshold=0)

    def test_a_cooldown_below_one_second_is_refused(self, clock: FakeClock):
        with pytest.raises(ValueError, match="at least 1"):
            make_breaker(clock, cooldown_s=0)


class TestOpening:
    def test_failures_below_the_threshold_keep_it_closed(self, clock: FakeClock):
        breaker = make_breaker(clock)

        breaker.record_failure()
        breaker.record_failure()

        assert breaker.state is BreakerState.CLOSED
        assert breaker.allow() is True

    def test_the_threshold_opens_it(self, clock: FakeClock):
        breaker = make_breaker(clock)

        for _ in range(3):
            breaker.record_failure()

        assert breaker.state is BreakerState.OPEN
        assert breaker.allow() is False

    def test_a_success_resets_the_count(self, clock: FakeClock):
        """Consecutive failures, not cumulative.

        A source that fails once an hour is working, and counting those failures
        forever would eventually shut off a healthy upstream.
        """
        breaker = make_breaker(clock)

        breaker.record_failure()
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        breaker.record_failure()

        assert breaker.consecutive_failures == 2
        assert breaker.state is BreakerState.CLOSED


class TestCooldownAndRecovery:
    def test_calls_are_refused_before_the_cooldown_elapses(self, clock: FakeClock):
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()

        clock.advance(59)

        assert breaker.allow() is False
        assert breaker.state is BreakerState.OPEN

    def test_one_probe_is_released_after_the_cooldown(self, clock: FakeClock):
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()

        clock.advance(60)

        assert breaker.allow() is True
        assert breaker.state is BreakerState.HALF_OPEN

    def test_only_one_probe_is_released(self, clock: FakeClock):
        """The second caller is still refused.

        Otherwise a poll and a scheduler tick arriving together would both probe a
        source that is still down — the thundering herd the half-open state exists
        to prevent.
        """
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()
        clock.advance(60)

        assert breaker.allow() is True
        assert breaker.allow() is False

    def test_a_successful_probe_closes_the_breaker(self, clock: FakeClock):
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()
        clock.advance(60)
        breaker.allow()

        breaker.record_success()

        assert breaker.state is BreakerState.CLOSED
        assert breaker.allow() is True
        assert breaker.consecutive_failures == 0

    def test_a_failed_probe_reopens_immediately(self, clock: FakeClock):
        """It does not need to reach the threshold again.

        The source has already proven itself down; letting two more polls through
        would defeat the point of the breaker.
        """
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()
        clock.advance(60)
        breaker.allow()

        breaker.record_failure()

        assert breaker.state is BreakerState.OPEN
        assert breaker.allow() is False

    def test_a_failed_probe_restarts_the_cooldown(self, clock: FakeClock):
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()
        clock.advance(60)
        breaker.allow()
        breaker.record_failure()

        clock.advance(59)
        assert breaker.allow() is False
        clock.advance(1)
        assert breaker.allow() is True

    def test_reading_the_state_does_not_release_a_probe(self, clock: FakeClock):
        """Observation must not have an effect.

        A metrics scrape or a log line reading `state` should never be what lets a
        call through — only `allow()` transitions.
        """
        breaker = make_breaker(clock)
        for _ in range(3):
            breaker.record_failure()
        clock.advance(600)

        assert breaker.state is BreakerState.OPEN
        assert breaker.state is BreakerState.OPEN
        assert breaker.allow() is True


class TestRegistry:
    def test_a_breaker_is_created_once_per_source(self, clock: FakeClock):
        registry = BreakerRegistry(clock=clock)

        assert registry.for_source("uk") is registry.for_source("uk")
        assert registry.for_source("uk") is not registry.for_source("eia")

    def test_regions_sharing_a_source_share_its_breaker(self, clock: FakeClock):
        """Keyed by source, not region.

        Two regions served by one adapter share an upstream, so an outage should
        stop both. Keying by region would retry a dead API once per configured
        region on every poll.
        """
        registry = BreakerRegistry(fail_threshold=1, clock=clock)

        registry.for_source("uk").record_failure()

        assert registry.for_source("uk").state is BreakerState.OPEN

    def test_a_snapshot_reports_every_known_breaker(self, clock: FakeClock):
        registry = BreakerRegistry(fail_threshold=1, clock=clock)
        registry.for_source("uk").record_failure()
        registry.for_source("open-meteo")

        assert registry.snapshot() == {
            "uk": BreakerState.OPEN,
            "open-meteo": BreakerState.CLOSED,
        }

    def test_the_snapshot_does_not_release_probes(self, clock: FakeClock):
        registry = BreakerRegistry(fail_threshold=1, cooldown_s=60, clock=clock)
        registry.for_source("uk").record_failure()
        clock.advance(600)

        assert registry.snapshot() == {"uk": BreakerState.OPEN}
        assert registry.for_source("uk").state is BreakerState.OPEN
