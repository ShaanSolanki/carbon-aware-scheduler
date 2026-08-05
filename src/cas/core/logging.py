"""Structured logging (CONVENTIONS §6).

JSON in production, human-readable in development. Every line emitted inside a
request or a scheduler tick carries a `correlation_id`, and job-related lines
carry a `job_id`, without the call site having to pass either one down.

This is not only operational hygiene. **Every scheduling decision is logged with
its reason** — chosen slot, predicted intensity, alternatives considered, margin
applied — and that log is the evidence trail behind the thesis' zero-violation
claim. It is a deliverable, so it gets the same care as the code.

The context variables here are the single source of truth: a structlog processor
reads them, rather than the ids being bound into structlog separately, so a
value that appears in a log line is always the same value application code sees
from `get_correlation_id()`.
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Literal

import structlog

_correlation_id: ContextVar[str | None] = ContextVar("cas_correlation_id", default=None)
_job_id: ContextVar[str | None] = ContextVar("cas_job_id", default=None)


def new_correlation_id() -> str:
    """A fresh correlation id. Short — these appear on every line."""
    return uuid.uuid4().hex[:16]


def get_correlation_id() -> str | None:
    return _correlation_id.get()


def get_job_id() -> str | None:
    return _job_id.get()


@contextmanager
def correlation_scope(correlation_id: str | None = None) -> Iterator[str]:
    """Bind a correlation id for the duration of the block.

    Used by API middleware per request and by the scheduler and guard once per
    tick, so that everything a single tick did can be pulled out of the log with
    one filter.
    """
    value = correlation_id or new_correlation_id()
    token: Token[str | None] = _correlation_id.set(value)
    try:
        yield value
    finally:
        _correlation_id.reset(token)


@contextmanager
def job_scope(job_id: str) -> Iterator[str]:
    """Bind a job id for the duration of the block."""
    token: Token[str | None] = _job_id.set(job_id)
    try:
        yield job_id
    finally:
        _job_id.reset(token)


def _inject_context(
    _logger: object, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: copy the ambient ids onto every event."""
    correlation_id = _correlation_id.get()
    if correlation_id is not None:
        event_dict.setdefault("correlation_id", correlation_id)
    job_id = _job_id.get()
    if job_id is not None:
        event_dict.setdefault("job_id", job_id)
    return event_dict


def _stderr_logger(*_args: str) -> structlog.WriteLogger:
    """A writer that resolves `sys.stderr` at write time, not at configure time.

    `WriteLoggerFactory(file=sys.stderr)` looks harmless — stderr outlives the
    process — but it makes every logger hold a reference to whichever object was
    installed when `configure_logging` ran. Anything that later swaps the stream
    (pytest's capture, a redirect, a reloaded worker) leaves the logger writing to
    a closed file, and then **logging itself raises** — which turns an
    observability layer into a source of failures. Found exactly that way: an
    `INFO` line from the source registry crashed a unit test that had nothing to
    do with logging.

    Paired with `cache_logger_on_first_use=False`, this is called per log line, so
    the current stream always wins.
    """
    return structlog.WriteLogger(file=sys.stderr)


def configure_logging(
    *,
    env: Literal["dev", "test", "prod"] = "dev",
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
) -> None:
    """Configure structlog process-wide. Idempotent; safe to call again in tests."""
    shared: list[structlog.typing.Processor] = [
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        _inject_context,
    ]

    renderer: structlog.typing.Processor
    if env == "prod":
        shared.append(structlog.processors.TimeStamper(fmt="iso", utc=True))
        # Exceptions must be serialisable, not a pretty traceback, in JSON output.
        shared.append(structlog.processors.format_exc_info)
        renderer = structlog.processors.JSONRenderer()
    else:
        shared.append(structlog.processors.TimeStamper(fmt="%H:%M:%S", utc=True))
        renderer = structlog.dev.ConsoleRenderer(colors=env == "dev")

    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=_stderr_logger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> Any:  # noqa: ANN401 — structlog's bound logger is dynamic
    """Return a bound logger.

    The return type is intentionally dynamic: structlog's bound logger gains
    methods from the configured wrapper class, so a precise static type would
    have to be re-stated every time the configuration changes.
    """
    return structlog.get_logger(name) if name else structlog.get_logger()
