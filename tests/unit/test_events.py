"""The event bus, and the one property that matters (`cas.core.events`, T5.6).

**Publishing must never raise.** Every scheduling component now publishes — including the
Deadline Safety Guard — so an exception escaping this module would turn "Redis is down"
into "the guard stopped force-dispatching", which is a missed deadline caused by a
dashboard nobody was watching. That is the whole risk this feature introduces, so it gets
tested against a publisher that fails in every way a Redis client can.
"""

import json

import pytest

from cas.core.events import (
    CHANNEL,
    Event,
    EventType,
    NullPublisher,
    RedisPublisher,
    intensity,
    job_state,
    plan,
)


class Exploding:
    """A Redis stand-in that fails on publish."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def publish(self, channel: str, message: str) -> int:
        raise self.error


class Recording:
    def __init__(self) -> None:
        self.published: list[tuple[str, str]] = []

    async def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        return 1


class TestPublishingCannotFail:
    @pytest.mark.parametrize(
        "error",
        [
            ConnectionError("redis is down"),
            TimeoutError("took too long"),
            OSError("socket closed"),
            RuntimeError("event loop is closed"),
            ValueError("nonsense"),
        ],
    )
    async def test_a_broken_redis_is_swallowed(self, error: BaseException):
        """Whatever the client raises, the caller sees nothing.

        Parametrised across error types rather than testing one, because the point is not
        that a particular exception is caught — it is that *none* escape. A bare
        `except ConnectionError` would pass a single-case test and still take the guard
        down on a closed event loop at shutdown.
        """
        publisher = RedisPublisher(Exploding(error))  # type: ignore[arg-type]

        await publisher.publish(job_state(job_id="j1", state="QUEUED"))

    async def test_it_returns_none_rather_than_a_status(self):
        """No return value, so no caller can branch on delivery.

        Redis pub/sub drops messages when nobody is subscribed, so a success indicator
        would be a lie the first time the dashboard was closed.
        """
        publisher = RedisPublisher(Recording())  # type: ignore[arg-type]

        assert await publisher.publish(plan(scheduled=1, unplaceable=0)) is None

    async def test_the_null_publisher_accepts_everything(self):
        """The default everywhere. Nothing may require an event bus to function."""
        assert await NullPublisher().publish(job_state(job_id="j", state="RUNNING")) is None


class TestTheWireFormat:
    async def test_it_publishes_json_on_the_one_channel(self):
        redis = Recording()
        publisher = RedisPublisher(redis)  # type: ignore[arg-type]

        await publisher.publish(job_state(job_id="abc", state="DISPATCHED", forced=True))

        (channel, message) = redis.published[0]
        assert channel == CHANNEL
        payload = json.loads(message)
        assert payload["type"] == "job_state"
        assert payload["job_id"] == "abc"
        assert payload["forced"] is True
        # The SSE endpoint puts each payload on one `data:` line, so a literal newline
        # would split the frame. `json.dumps` escapes them; this asserts nobody replaces it
        # with an f-string.
        assert "\n" not in message

    def test_every_event_carries_a_timestamp(self):
        payload = json.loads(Event(type=EventType.PLAN, data={}).to_json())

        assert "ts" in payload

    def test_forced_distinguishes_a_rescue_from_a_release(self):
        """The split the dispatch timeline draws, carried on the wire.

        A live viewer has to be able to tell a guard rescue from an optimiser release
        without refetching, because that distinction is the result.
        """
        released = json.loads(job_state(job_id="a", state="DISPATCHED", forced=False).to_json())
        rescued = json.loads(job_state(job_id="b", state="DISPATCHED", forced=True).to_json())

        assert released["forced"] is False
        assert rescued["forced"] is True

    def test_omitted_optional_fields_stay_out_of_the_payload(self):
        """A `forced` that is neither true nor false must not appear as `null`.

        The supervisor publishes state changes that are not dispatches at all; sending
        `forced: null` would make a consumer's `if 'forced' in event` check meaningless.
        """
        payload = json.loads(job_state(job_id="a", state="COMPLETED").to_json())

        assert "forced" not in payload
        assert "external_ref" not in payload

    def test_intensity_events_name_their_region(self):
        payload = json.loads(
            intensity(region="UK", ts="2026-08-10T00:00:00+00:00", value=180.0).to_json()
        )

        assert payload["region"] == "UK"
        assert payload["intensity"] == 180.0
