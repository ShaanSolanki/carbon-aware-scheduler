"""`GET /v1/stream` — server-sent events for the dashboard (T5.6).

A Redis pub/sub subscription turned into an SSE response. SSE rather than a WebSocket
because the traffic is one-directional and the browser reconnects on its own; a WebSocket
would add a protocol upgrade, a heartbeat protocol and a reconnect implementation to solve
a problem SSE solves with a `text/event-stream` header.

Three things this file exists to get right:

- **Heartbeats.** A comment frame every `HEARTBEAT_S`, because an idle SSE connection is
  indistinguishable from a dead one to any proxy between the browser and here, and the
  usual outcome is a silent 60-second timeout that the client only notices when it fails
  to reconnect. The comment is also what surfaces a client that has gone away: the write
  fails and the generator ends, which is what releases the Redis subscription.
- **`retry:`.** Sent once at the top of the stream so the browser's own reconnect delay is
  set by the server. Without it the default is 3s, and every dashboard in the room
  reconnects in lockstep the moment the API restarts.
- **Unsubscribing.** In a `finally`, on every exit path. A leaked pub/sub connection per
  browser tab is a slow resource leak that only shows up under the one condition nobody
  tests: a dashboard left open for a week.

**This endpoint is a convenience, not a source of truth.** Every view also polls, and the
poll is what makes it correct (see `cas.core.events`). If this endpoint is down, or Redis
is, or a message is dropped because nobody was subscribed at that instant, the dashboard is
merely less prompt.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import redis.asyncio as aioredis
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from cas.core.events import CHANNEL
from cas.core.logging import get_logger

log = get_logger(__name__)

router = APIRouter()

#: Comfortably inside the 60s idle timeout most proxies default to.
HEARTBEAT_S = 15.0

#: Sent to the browser as `retry:`. Jittered client-side; see the frontend's `useStream`.
RECONNECT_MS = 3000

_redis: aioredis.Redis[bytes] | None = None


def set_redis(redis: aioredis.Redis[bytes]) -> None:
    global _redis
    _redis = redis


def get_redis() -> aioredis.Redis[bytes] | None:
    return _redis


class EventStreamResponse(StreamingResponse):
    """A `StreamingResponse` that declares its media type to FastAPI.

    `response_class` is how FastAPI decides what content type to document, and it reads it
    off the class. Passing plain `StreamingResponse` leaves `media_type` as None, so
    FastAPI falls back to advertising `application/json` with an empty schema — the exact
    "documents nothing" state T5.4's contract test exists to catch, and which it duly
    caught when this endpoint was added.
    """

    media_type = "text/event-stream"


@router.get(
    "/v1/stream",
    response_class=EventStreamResponse,
    responses={200: {"description": "An SSE stream of scheduler events."}},
)
async def stream(request: Request) -> StreamingResponse:
    """Live events, as `text/event-stream`."""
    return StreamingResponse(
        _events(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Nginx buffers proxied responses by default, which for SSE means events arrive
            # in batches when the buffer fills — a live dashboard that updates once a
            # minute in bursts. This header is the documented opt-out.
            "X-Accel-Buffering": "no",
        },
    )


async def _events(request: Request) -> AsyncIterator[str]:
    redis = get_redis()

    yield f"retry: {RECONNECT_MS}\n\n"

    if redis is None:
        # Configured without Redis. Say so and close, rather than holding a connection open
        # that will never deliver anything: the client falls back to polling immediately
        # instead of waiting out a heartbeat timeout to discover the same thing.
        log.warning("stream.no_redis", note="closing; the dashboard will poll instead")
        yield 'event: unavailable\ndata: {"reason": "no event bus configured"}\n\n'
        return

    pubsub = redis.pubsub()
    try:
        await pubsub.subscribe(CHANNEL)
        yield "event: ready\ndata: {}\n\n"

        while True:
            if await request.is_disconnected():
                break

            # `timeout` is what makes the heartbeat work: this returns None on a quiet
            # channel instead of blocking until the next message, so the loop gets a turn
            # to emit a comment and to notice a client that has gone.
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=HEARTBEAT_S)
            if message is None:
                # A named event, not an SSE comment (`: ping`). Comments keep proxies from
                # timing the connection out, but **the browser never surfaces them to
                # JavaScript** — so a client cannot use them to tell a live connection from
                # a dead one.
                #
                # That is not hypothetical. Behind a dev proxy, killing the API left the
                # client socket open with no data on it: no `error` fired, and the
                # dashboard's status indicator went on claiming "Live" indefinitely while
                # every poll behind it was failing. A named event is observable, so
                # `useStream` can watch for silence and reconnect on its own.
                yield "event: ping\ndata: {}\n\n"
                continue

            payload = message.get("data")
            if isinstance(payload, bytes):
                payload = payload.decode("utf-8", errors="replace")
            if not isinstance(payload, str):  # pragma: no cover - defensive
                continue

            # The payload is already JSON and carries its own `type`. A newline in it would
            # split the frame, so it is guarded rather than trusted — everything published
            # goes through `json.dumps`, which escapes them, but this endpoint should not
            # depend on every future publisher remembering that.
            yield f"data: {payload.replace(chr(10), ' ')}\n\n"

    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("stream.failed", error=str(exc))
    finally:
        # Both suppressed: if the connection is already gone, these raise, and an exception
        # here would mask whatever actually ended the stream.
        with contextlib.suppress(Exception):
            await pubsub.unsubscribe(CHANNEL)
        with contextlib.suppress(Exception):
            # `close` rather than `aclose`: the installed redis-py exposes both on PubSub,
            # but its stubs only know `close`, and this is the name that typechecks.
            await pubsub.close()
