"""`cas run local` — the whole scheduler, without Kubernetes.

Until this existed, submitting a job outside a cluster did nothing visible. `POST /v1/jobs`
accepted it and wrote a QUEUED row, and then nothing picked it up: the five components that
actually schedule and run work were wired only in `cas.k8s.run`, which needs a cluster. A
job sat QUEUED forever and the dashboard, correctly, showed a queue that never moved.

This runs the same five components against `LocalDispatcher`, which starts real
subprocesses. It is the demo path and the "does this actually work on my laptop" path.

**The components are identical to the production ones** — same `SchedulerLoop`, same
`DeadlineGuard`, same `SlotReleaser`, same `ExecutionSupervisor`, same supervision
semantics from `cas.schedule.process`. Only the dispatcher differs. That matters: a demo
that ran a simplified scheduler would be demonstrating something other than the system.

**By default the subprocess does no work.** `executor.sleep_command` runs
`python -c "time.sleep(N)"` for the job's estimated duration, so the dispatch, the timing,
the measured runtime and the completion are all real, and the computation is not. That is
the honest default for a demo — the project does not know what anybody's jobs do — but it
must be said out loud rather than left for someone to discover, because "we ran the job"
and "we waited exactly as long as the job would have taken" are different claims.

`--command` runs something real instead. The energy figures are still modelled rather than
metered either way (RESULTS-CONTRACT §4): there is no wattmeter in this system, so what
changes is whether the CPU was actually busy, not whether the power draw was measured.
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Callable, Sequence

import redis.asyncio as aioredis
import typer

from cas.core.db import create_engine, create_session_factory
from cas.core.events import RedisPublisher
from cas.core.logging import configure_logging, get_logger
from cas.core.settings import load_settings
from cas.forecast.service import ForecastService, registry_from_settings
from cas.schedule.dispatch import Dispatcher, DispatchRequest
from cas.schedule.executor import LocalDispatcher
from cas.schedule.guard import DeadlineGuard
from cas.schedule.loop import SchedulerLoop
from cas.schedule.process import TrackingDispatcher, supervise
from cas.schedule.release import SlotReleaser
from cas.schedule.supervisor import ExecutionSupervisor

log = get_logger(__name__)


def _command_builder(template: str) -> Callable[[DispatchRequest], Sequence[str]]:
    """Turn a shell-style template into a `command_for`.

    Placeholders: `{job_id}`, `{external_ref}`, `{cores}`, `{mem_gb}`, `{duration_s}`.

    Split with `shlex` and executed without a shell, so a job reference containing a
    semicolon cannot turn into a second command. `external_ref` is caller-supplied and
    reaches this from an unauthenticated endpoint.
    """

    def build(request: DispatchRequest) -> Sequence[str]:
        return [
            part.format(
                job_id=request.job_id,
                external_ref=request.external_ref or "",
                cores=request.cpu_cores,
                mem_gb=request.mem_gb,
                duration_s=request.duration_est_s,
            )
            for part in shlex.split(template)
        ]

    return build


async def _main(
    *,
    scheduler_interval_s: float | None,
    guard_interval_s: float | None,
    command: str | None,
) -> None:
    configure_logging()
    settings = load_settings()
    region = settings.sources.regions[0]

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    redis: aioredis.Redis[bytes] = aioredis.from_url(settings.redis.url)
    publisher = RedisPublisher(redis)

    scheduler_settings = settings.scheduler
    if scheduler_interval_s is not None:
        scheduler_settings = scheduler_settings.model_copy(
            update={"interval_s": scheduler_interval_s}
        )
    guard_settings = settings.guard
    if guard_interval_s is not None:
        guard_settings = guard_settings.model_copy(update={"interval_s": guard_interval_s})

    executor = (
        LocalDispatcher(command_for=_command_builder(command)) if command else LocalDispatcher()
    )
    supervisor = ExecutionSupervisor(
        session_factory=session_factory, dispatcher=executor, events=publisher
    )
    dispatcher: Dispatcher = TrackingDispatcher(executor, supervisor)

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
        scheduler=scheduler_settings,
        energy=settings.energy,
        region=region,
        events=publisher,
    )
    guard = DeadlineGuard(
        session_factory=session_factory,
        dispatcher=dispatcher,
        guard=guard_settings,
        forecast=forecast,
        region=region,
        events=publisher,
    )
    releaser = SlotReleaser(
        session_factory=session_factory,
        dispatcher=dispatcher,
        region=region,
        events=publisher,
    )

    log.info(
        "run.starting",
        mode="local",
        region=region,
        scheduler_interval_s=scheduler_settings.interval_s,
        guard_interval_s=guard_settings.interval_s,
    )

    tasks = [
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
        await redis.aclose()  # type: ignore[attr-defined]


def register(app: typer.Typer) -> None:
    run_app = typer.Typer(name="run", help="Run the scheduler process.", no_args_is_help=True)

    @run_app.command("local")
    def local(
        scheduler_interval_s: float = typer.Option(
            None,
            "--scheduler-interval",
            help=(
                "Seconds between re-optimisation ticks. Defaults to the configured 300. "
                "Lower it for a demo so a placement appears while somebody is watching."
            ),
        ),
        guard_interval_s: float = typer.Option(
            None,
            "--guard-interval",
            help="Seconds between deadline-guard ticks. Defaults to the configured 60.",
        ),
        command: str = typer.Option(
            None,
            "--command",
            help=(
                "Run this instead of the default do-nothing sleep. Placeholders: "
                "{job_id} {external_ref} {cores} {mem_gb} {duration_s}. "
                'Example: --command "python train.py --ref {external_ref}"'
            ),
        ),
    ) -> None:
        """Run the scheduler locally: solver, guard, releaser and supervisor.

        Needs Postgres and Redis (`make up`). Jobs submitted to `POST /v1/jobs` are picked
        up from here — without this running, they stay QUEUED forever.

        Ctrl-C to stop.
        """
        try:
            asyncio.run(
                _main(
                    scheduler_interval_s=scheduler_interval_s,
                    guard_interval_s=guard_interval_s,
                    command=command,
                )
            )
        except KeyboardInterrupt:
            # Expected: this command runs until interrupted. A traceback here would look
            # like a crash at the end of every demo.
            typer.echo("stopped")

    app.add_typer(run_app, name="run")
