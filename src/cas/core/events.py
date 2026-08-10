"""Live event fan-out over Redis pub/sub (T5.6).

The dashboard needs to know when something happened without asking every thirty seconds.
The scheduler already knows; this is the wire between them.

**Publishing must never affect scheduling.** A dashboard is a spectator, and a spectator
must not be able to break the match. Every failure mode here — Redis down, connection
dropped, serialisation error, no subscribers at all — is swallowed and logged at debug.
`publish()` has no failure path a caller can observe, and no caller checks a return value.
That is deliberate: the moment a `raise` from this module can reach the Deadline Safety
Guard, a broken dashboard becomes a missed deadline.

**Fire-and-forget, and that is the right semantics.** Redis pub/sub drops messages with no
subscriber, and does not replay. A dashboard that reconnects has missed whatever happened
while it was away — which is fine, because every view also polls, and the poll is the
source of truth. The stream makes the dashboard *prompt*; it is not what makes it
*correct*. Anything that needs delivery guarantees must not be built on this.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import redis.asyncio as aioredis

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow

log = get_logger(__name__)

#: One channel. The payload carries the type, so a subscriber gets everything on one
#: connection and filters client-side — simpler than a channel per event type, and the
#: volume here is a handful of messages a minute, not a firehose.
CHANNEL = "cas:events"


class EventType(StrEnum):
    """What happened. The dashboard branches on this to decide what to refetch."""

    #: A job moved between states. The commonest event by far.
    JOB_STATE = "job_state"
    #: The solver produced a new plan; placements may have moved.
    PLAN = "plan"
    #: A new intensity reading was stored.
    INTENSITY = "intensity"


@dataclass(frozen=True)
class Event:
    type: EventType
    #: Small and flat. This is a nudge to refetch, not a replacement for the API — a
    #: dashboard that rendered straight from these would be reconstructing server state
    #: from a lossy stream, and would drift the first time a message was dropped.
    data: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps({"type": self.type.value, "ts": utcnow().isoformat(), **self.data})


class EventPublisher(Protocol):
    """Somewhere to send events. A Protocol so tests need neither Redis nor a fake."""

    async def publish(self, event: Event) -> None: ...


class NullPublisher:
    """Discards everything.

    The default everywhere, so no component *requires* a publisher to work and every
    existing test keeps running with no Redis and no changes.
    """

    async def publish(self, event: Event) -> None:
        return None


class RedisPublisher:
    """Publishes to `CHANNEL`, and cannot fail in a way a caller can see."""

    def __init__(self, redis: aioredis.Redis[bytes]) -> None:
        self._redis = redis

    async def publish(self, event: Event) -> None:
        try:
            await self._redis.publish(CHANNEL, event.to_json())
        except Exception as exc:
            # Debug, not warning: a dashboard nobody is watching should not fill the
            # scheduler's logs, and this failing changes nothing about what the scheduler
            # does. If the stream is broken the dashboard's own polling still works.
            #
            # `event_type=`, not `event=`. structlog's first positional argument is itself
            # called `event`, so the keyword collided and this line — the one whose entire
            # job is to swallow the failure — raised `TypeError` instead, propagating
            # straight back into the caller. Caught by the parametrised test below on its
            # first run, which is precisely why "this cannot raise" is tested rather than
            # asserted in a docstring.
            log.debug("events.publish_failed", event_type=event.type.value, error=str(exc))


def job_state(
    *, job_id: str, state: str, external_ref: str | None = None, forced: bool | None = None
) -> Event:
    """A job changed state.

    `forced` distinguishes a guard rescue from an optimiser release — the same split the
    dispatch timeline draws — so a live viewer sees which kind of dispatch just happened
    rather than only that one did.
    """
    data: dict[str, Any] = {"job_id": job_id, "state": state}
    if external_ref is not None:
        data["external_ref"] = external_ref
    if forced is not None:
        data["forced"] = forced
    return Event(type=EventType.JOB_STATE, data=data)


def plan(*, scheduled: int, unplaceable: int) -> Event:
    return Event(type=EventType.PLAN, data={"scheduled": scheduled, "unplaceable": unplaceable})


def intensity(*, region: str, ts: str, value: float) -> Event:
    return Event(type=EventType.INTENSITY, data={"region": region, "ts": ts, "intensity": value})
