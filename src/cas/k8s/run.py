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
from cas.core.logging import configure_logging, get_logger
from cas.core.settings import load_settings
from cas.forecast.service import ForecastService, registry_from_settings
from cas.k8s.client import KubernetesClusterClient
from cas.k8s.controller import JobController, K8sDispatcher
from cas.schedule.guard import DeadlineGuard
from cas.schedule.loop import SchedulerLoop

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


async def main() -> None:
    configure_logging()
    settings = load_settings()
    region = settings.sources.regions[0]

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)

    import redis.asyncio as aioredis

    redis = aioredis.from_url(settings.redis.url)

    cluster = KubernetesClusterClient()
    controller = JobController(cluster)
    dispatcher = K8sDispatcher(controller, cluster)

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
    )
    guard = DeadlineGuard(
        session_factory=session_factory,
        dispatcher=dispatcher,
        guard=settings.guard,
        forecast=forecast,
        region=region,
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
