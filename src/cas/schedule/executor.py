"""Local executor and dispatch supervision (T3.7, ARCHITECTURE §9).

`LocalDispatcher` runs each job as a real subprocess and measures when it actually started
and finished. The Phase 4 `K8sDispatcher` implements the same Protocol, so nothing above
this file changes when the executor does — which is the point of having the seam.

**Real subprocesses, not simulated sleeps in the event loop.** The measured start and end
times feed the emissions integral, so they have to come from something that genuinely
occupied wall-clock time. A coroutine that awaits `asyncio.sleep` produces timings that
are correct only because the test asked for them.

**A dispatch failure is retried with backoff, and never becomes a deadline violation.**
The two are counted separately and reported separately in the thesis (RESULTS-CONTRACT
§5). Conflating them would hide a real failure mode: a scheduler that released every job
on time into an executor that was refusing everything would score a perfect deadline
record while running nothing at all.
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid4

from cas.core.logging import get_logger
from cas.core.metrics import DISPATCH_ATTEMPTS
from cas.core.timeutil import utcnow
from cas.schedule.dispatch import (
    DispatchRequest,
    DispatchResult,
    ExecutionState,
    ExecutionStatus,
)

log = get_logger(__name__)

#: Delays between dispatch attempts, in seconds. Short and few: the guard's whole reason
#: for dispatching is that the job has run out of slack, so spending minutes on retries
#: would consume the very margin the retry is meant to protect. Three attempts inside two
#: seconds, then report and let the next guard tick try again.
RETRY_BACKOFF_S: tuple[float, ...] = (0.1, 0.5, 1.0)


def sleep_command(request: DispatchRequest) -> Sequence[str]:
    """Default workload: a process that occupies the estimated duration and exits 0.

    A stand-in for real work, and honest about being one. It exists so the local executor
    can be exercised end to end — dispatch, run, measure, complete — without the project
    pretending to know what any particular job does. Real deployments supply a
    `command_for` that builds the actual command.
    """
    return ("python", "-c", f"import time; time.sleep({request.duration_est_s})")


@dataclass
class _Running:
    """One process the dispatcher is looking after."""

    job_id: UUID
    process: asyncio.subprocess.Process
    started_at: datetime
    finished_at: datetime | None = None
    exit_code: int | None = None
    stderr: str = ""


@dataclass
class LocalDispatcher:
    """Runs jobs as local subprocesses.

    `command_for` is injected rather than hardcoded so that a test can dispatch something
    that finishes in milliseconds while production dispatches the real thing, without the
    dispatcher itself knowing the difference.
    """

    command_for: Callable[[DispatchRequest], Sequence[str]] = sleep_command
    backoff_s: tuple[float, ...] = RETRY_BACKOFF_S
    _running: dict[str, _Running] = field(default_factory=dict)
    #: Handles already issued per job, so a repeated dispatch cannot start the work twice.
    _handles: dict[UUID, str] = field(default_factory=dict)

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        """Start the job, retrying transient failures with backoff.

        Returns a refusal rather than raising when every attempt fails. The guard has
        other jobs to release in the same tick, and an exception here would abandon them
        — turning one executor problem into a queue-wide one.
        """
        existing = self._handles.get(request.job_id)
        if existing is not None:
            # Idempotent per job. A retried dispatch after an ambiguous failure must not
            # start the work twice — the second copy would consume capacity nothing knows
            # about and produce emissions nothing attributes.
            log.info("dispatch.already_running", job_id=str(request.job_id), handle=existing)
            return DispatchResult(
                job_id=request.job_id,
                accepted=True,
                handle=existing,
                dispatched_at=self._running[existing].started_at,
            )

        last_error: str | None = None
        for attempt, delay in enumerate((0.0, *self.backoff_s), start=1):
            if delay:
                await asyncio.sleep(delay)
            try:
                return self._accept(request, await self._spawn(request), attempt=attempt)
            except (OSError, ValueError) as exc:
                # OSError covers a missing binary, a full process table, a permissions
                # problem. All are worth retrying once — they are frequently transient —
                # and none should propagate to the guard.
                last_error = f"{type(exc).__name__}: {exc}"
                DISPATCH_ATTEMPTS.labels(outcome="failed").inc()
                log.warning(
                    "dispatch.attempt_failed",
                    job_id=str(request.job_id),
                    attempt=attempt,
                    error=last_error,
                )

        log.error(
            "dispatch.gave_up",
            job_id=str(request.job_id),
            attempts=len(self.backoff_s) + 1,
            error=last_error,
            note=(
                "recorded as a dispatch failure, NOT a deadline violation; the next guard "
                "tick will try again (RESULTS-CONTRACT §5)"
            ),
        )
        return DispatchResult(job_id=request.job_id, accepted=False, reason=last_error)

    async def _spawn(self, request: DispatchRequest) -> asyncio.subprocess.Process:
        command = list(self.command_for(request))
        if not command:
            raise ValueError("command_for returned an empty command")
        log.info(
            "dispatch.spawning",
            job_id=str(request.job_id),
            command=shlex.join(command),
        )
        return await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )

    def _accept(
        self, request: DispatchRequest, process: asyncio.subprocess.Process, *, attempt: int
    ) -> DispatchResult:
        handle = f"local:{uuid4().hex[:12]}"
        started = utcnow()
        self._running[handle] = _Running(job_id=request.job_id, process=process, started_at=started)
        self._handles[request.job_id] = handle
        DISPATCH_ATTEMPTS.labels(outcome="accepted").inc()
        log.info(
            "dispatch.accepted",
            job_id=str(request.job_id),
            handle=handle,
            pid=process.pid,
            attempt=attempt,
        )
        return DispatchResult(
            job_id=request.job_id, accepted=True, handle=handle, dispatched_at=started
        )

    async def poll(self, handle: str) -> ExecutionStatus:
        """Where the process has got to, with measured timings.

        `finished_at` is stamped once, the first time the process is seen to have exited.
        Re-deriving it on every poll would make a job's recorded runtime depend on how
        often anyone happened to look — and that runtime is an input to the emissions
        figure.
        """
        entry = self._running.get(handle)
        if entry is None:
            return ExecutionStatus(state=ExecutionState.UNKNOWN)

        if entry.finished_at is None and entry.process.returncode is not None:
            await self._finalise(entry)

        if entry.finished_at is None:
            return ExecutionStatus(state=ExecutionState.RUNNING, started_at=entry.started_at)

        succeeded = entry.exit_code == 0
        return ExecutionStatus(
            state=ExecutionState.SUCCEEDED if succeeded else ExecutionState.FAILED,
            started_at=entry.started_at,
            finished_at=entry.finished_at,
            exit_code=entry.exit_code,
            error=None if succeeded else _failure_reason(entry),
        )

    async def _finalise(self, entry: _Running) -> None:
        """Stamp the end time once and drain the pipes.

        `communicate` on an already-exited process returns immediately and — the reason it
        is here rather than a bare `returncode` read — **closes the transport**. Without
        it the pipes are left to the garbage collector, which on a long-running scheduler
        is a file-descriptor leak with a schedule attached, and which surfaces as
        "unclosed transport" noise the moment the event loop goes away.

        The end time is stamped once, not re-derived per poll, so a job's recorded runtime
        cannot depend on how often anyone happened to look. That runtime is an input to
        the emissions figure.
        """
        try:
            _, stderr = await entry.process.communicate()
        except (ValueError, ProcessLookupError):
            # Pipes already closed, or the process reaped elsewhere. The exit code is
            # still readable and is what actually matters.
            stderr = b""
        entry.finished_at = utcnow()
        entry.exit_code = entry.process.returncode
        entry.stderr = stderr.decode(errors="replace").strip() if stderr else ""

    async def wait(self, handle: str, *, timeout_s: float | None = None) -> ExecutionStatus:
        """Block until the process exits. For tests and for a synchronous CLI run.

        The scheduler itself polls rather than waits — a supervisor blocked on one job
        cannot notice any other finishing.
        """
        entry = self._running.get(handle)
        if entry is None:
            return ExecutionStatus(state=ExecutionState.UNKNOWN)
        if entry.finished_at is None:
            try:
                await asyncio.wait_for(entry.process.wait(), timeout=timeout_s)
            except TimeoutError:
                return ExecutionStatus(state=ExecutionState.RUNNING, started_at=entry.started_at)
        return await self.poll(handle)

    async def release(self, handle: str) -> None:
        """Drop a finished handle and close the subprocess transport behind it.

        Called by the supervisor once a terminal state has been persisted. Two things go
        wrong without it. The dispatcher accumulates an entry for every job the process
        has ever run — a leak with a schedule attached — and, less obviously, asyncio's
        subprocess transport stays open until the garbage collector reaches it, which on
        Windows surfaces as "unclosed transport" the moment the event loop goes away and
        on any platform is a file descriptor nobody is watching.

        Safe on an unknown or already-released handle: the supervisor may retry, and a
        restarted process may hold handles this dispatcher never issued.
        """
        entry = self._running.pop(handle, None)
        if entry is None:
            return
        self._handles.pop(entry.job_id, None)

        if entry.process.returncode is None:
            # Still running. Releasing does not kill it — the work may be legitimately
            # continuing past a scheduler restart — but the handle is no longer tracked.
            log.warning(
                "dispatch.released_while_running",
                job_id=str(entry.job_id),
                handle=handle,
                pid=entry.process.pid,
            )
            return

        # `Process` exposes no public way to close its transport, and leaving it to the
        # collector is exactly the problem this method exists to solve.
        transport = getattr(entry.process, "_transport", None)
        if transport is not None:
            transport.close()


def _failure_reason(entry: _Running) -> str:
    """The exit code, plus whatever the process said on the way out.

    stderr is included because "exited with code 1" tells an operator nothing, and this
    string is what reaches the job's audit row.
    """
    base = f"exited with code {entry.exit_code}"
    if not entry.stderr:
        return base
    tail = entry.stderr.splitlines()[-1][:200]
    return f"{base}: {tail}"
