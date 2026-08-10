"""Shared wiring for any process that runs the scheduler (T5.7 follow-on).

Two processes now run the same five components: `cas.k8s.run` against a cluster, and
`cas run local` against subprocesses. The supervision semantics and the dispatcher
bookkeeping are identical in both and must stay that way, so they live here rather than
being copied — a second copy is a second chance for one of them to lose the property that
makes the guard independent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from cas.core.logging import get_logger
from cas.schedule.dispatch import (
    Dispatcher,
    DispatchRequest,
    DispatchResult,
    ExecutionStatus,
)
from cas.schedule.supervisor import ExecutionSupervisor

log = get_logger(__name__)

#: How long to wait before restarting a task that died. Short: every second a component is
#: down is a second it is not doing its job, and the guard's job is the deadline guarantee.
RESTART_BACKOFF_S = 5.0


async def supervise(name: str, factory: Callable[[], Awaitable[None]]) -> None:
    """Run `factory()` forever, restarting it if it dies.

    Per-task rather than a single `gather`, because `gather` propagates the first
    exception and cancels its siblings. Under that arrangement a crash in the solver loop
    would take the Deadline Safety Guard down with it — which is precisely the coupling
    the guard exists to not have.
    """
    while True:
        try:
            await factory()
        except asyncio.CancelledError:
            log.info("run.task_cancelled", task=name)
            raise
        except Exception as exc:
            log.exception("run.task_crashed", task=name, error=str(exc))
        else:
            log.warning("run.task_returned", task=name, note="restarting")
        await asyncio.sleep(RESTART_BACKOFF_S)


class TrackingDispatcher:
    """Registers every accepted dispatch with the supervisor.

    A wrapper rather than a change to the guard or the releaser, because the executor's
    handle format belongs to the dispatcher: `{namespace}/{name}` for Kubernetes, a pid for
    the local executor. Neither the component deciding *when* to dispatch nor the one
    polling for completion should have to know it, and this is the one place that already
    sees both sides.

    **Known limitation:** the handle map lives in memory, so a restart loses track of work
    already dispatched, and those jobs would sit in DISPATCHED with nobody polling them.
    `JobController.reconcile()` re-adopts from cluster state on startup and covers the
    Kubernetes path; a general re-adoption for other dispatchers wants the handle persisted
    on the job row, which is a schema change and is not attempted here.
    """

    def __init__(self, inner: Dispatcher, supervisor: ExecutionSupervisor) -> None:
        self._inner = inner
        self._supervisor = supervisor

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        result = await self._inner.dispatch(request)
        if result.accepted and result.handle is not None:
            self._supervisor.track(result.job_id, result.handle)
        return result

    async def poll(self, handle: str) -> ExecutionStatus:
        return await self._inner.poll(handle)

    async def release(self, handle: str) -> None:
        await self._inner.release(handle)
