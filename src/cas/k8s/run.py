"""The scheduler process (T4.4): controller, solver loop, guard, supervisor.

Four concurrent tasks in one pod, at exactly one replica.

**The guard runs as its own task, and that is the whole architecture in one line.** It
does not share a tick with the solver loop, it does not wait on it, and if the solver task
dies the guard keeps running — `asyncio.gather` here would let one failure cancel the
others, so each task is supervised individually and restarted on its own. A guard that
stopped because the optimiser crashed would undo exactly the independence
ARCHITECTURE §7 is built on.

One replica because two would race: two guards force-dispatching the same overdue Job, two
controllers reconciling the same cluster. The Redis lock (T3.5) makes concurrent solver
ticks safe, but nothing needs a second copy, so the chart pins it to one with a `Recreate`
strategy rather than relying on locks to paper over a configuration nobody wanted.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from cas.core.db import create_engine, create_session_factory
from cas.core.events import RedisPublisher
from cas.core.logging import configure_logging, get_logger
from cas.core.settings import load_settings
from cas.forecast.service import ForecastService, registry_from_settings
from cas.k8s.client import KubernetesClusterClient
from cas.k8s.controller import JobController, K8sDispatcher
from cas.schedule.dispatch import (
    Dispatcher,
    DispatchRequest,
    DispatchResult,
    ExecutionStatus,
)
from cas.schedule.guard import DeadlineGuard
from cas.schedule.loop import SchedulerLoop
from cas.schedule.release import SlotReleaser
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


class _TrackingDispatcher:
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


async def main() -> None:
    configure_logging()
    settings = load_settings()
    region = settings.sources.regions[0]

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)

    import redis.asyncio as aioredis

    redis = aioredis.from_url(settings.redis.url)

    # One publisher shared by every component, so the dashboard sees the whole system on
    # one stream. Constructed first because everything below takes it. Failures inside it
    # are swallowed by design — see `cas.core.events`.
    publisher = RedisPublisher(redis)

    cluster = KubernetesClusterClient()
    controller = JobController(cluster)
    # One dispatcher instance: the supervisor polls exactly the thing that dispatched, and
    # the wrapper only tells the supervisor which handles to ask about.
    k8s_dispatcher = K8sDispatcher(controller, cluster)
    supervisor = ExecutionSupervisor(
        session_factory=session_factory, dispatcher=k8s_dispatcher, events=publisher
    )
    # Every dispatch — the guard's and the releaser's alike — goes through the wrapper, so
    # the supervisor learns about the work and can drive it to COMPLETED. Without it
    # nothing advances DISPATCHED -> RUNNING -> COMPLETED, no attribution is ever computed,
    # and `/v1/stats` reports zero forever.
    dispatcher: Dispatcher = _TrackingDispatcher(k8s_dispatcher, supervisor)

    forecast = ForecastService(
        registry=registry_from_settings(settings.forecast.model_dir),
        session_factory=session_factory,
        cache=redis,
        ttl_s=settings.forecast.cache_ttl_s,
        collect_interval_s=settings.sources.collect_interval_s,
    )

    loop = SchedulerLoop(
        session_factory=session_factory,
        forecast=forecast,
        redis=redis,
        scheduler=settings.scheduler,
        energy=settings.energy,
        region=region,
        events=publisher,
    )
    guard = DeadlineGuard(
        session_factory=session_factory,
        dispatcher=dispatcher,
        guard=settings.guard,
        forecast=forecast,
        region=region,
        events=publisher,
    )
    # Without this, `assigned_slot` is never acted on and every job is released by the
    # guard at its deadline bound — carbon-blind, while still meeting every deadline and
    # therefore looking entirely healthy. See `release.py`.
    releaser = SlotReleaser(
        session_factory=session_factory,
        dispatcher=dispatcher,
        region=region,
        events=publisher,
    )
    log.info(
        "run.starting",
        region=region,
        scheduler_interval_s=settings.scheduler.interval_s,
        guard_interval_s=settings.guard.interval_s,
    )

    tasks = [
        asyncio.create_task(supervise("controller", controller.run_forever)),
        asyncio.create_task(supervise("scheduler", loop.run_forever)),
        asyncio.create_task(supervise("guard", guard.run_forever)),
        asyncio.create_task(supervise("releaser", releaser.run_forever)),
        asyncio.create_task(supervise("supervisor", supervisor.run_forever)),
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await engine.dispose()
        # `aclose` is the current name; the stubs still only know `close`. Both exist on
        # the installed version, and the ignore is narrower than pinning an older call.
        await redis.aclose()  # type: ignore[attr-defined]


if __name__ == "__main__":
    asyncio.run(main())
