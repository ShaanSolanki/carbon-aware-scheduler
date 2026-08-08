"""The webhook process (T4.4).

A FastAPI app serving nothing but the admission endpoint and its health probe. Kept as its
own process — and its own Deployment, at two replicas — because the API server blocks Job
creation on it. Sharing a process with the scheduler would mean a long solve could add
latency to every Job creation in the cluster, which is exactly the coupling
`failurePolicy: Ignore` exists to avoid having to think about.

Registration goes straight to `SubmissionService` rather than over HTTP to the API pod.
One less hop on the cluster's write path, and one less thing that can be down while the
API server is waiting.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from fastapi import FastAPI

from cas.core.db import create_engine, create_session_factory
from cas.core.logging import configure_logging, get_logger
from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import load_settings
from cas.k8s import webhook
from cas.k8s.annotations import JobRequest
from cas.schedule.submission import SubmissionService

log = get_logger(__name__)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = load_settings()
    engine = create_engine(settings)
    submitter = SubmissionService(
        session_factory=create_session_factory(engine),
        scheduler=settings.scheduler,
        guard=settings.guard,
        region=settings.sources.regions[0],
    )

    async def register(request: JobRequest) -> str | None:
        """Hand the Job to admission. `None` means "do not suspend it".

        A rejection here is not an error: T3.2 refuses jobs that can never meet their
        deadline, and the honest response in the cluster is to let such a Job run
        immediately rather than suspend something the scheduler will not manage.
        """
        result = await submitter.submit(
            JobSpec(
                deadline=request.deadline,
                duration_est_s=request.duration_est_s,
                resources=ResourceEstimate(cpu_cores=request.cpu_cores, mem_gb=request.mem_gb),
                region_pref=request.region,
                region_flexible=request.region_flexible,
                energy_estimate_kwh=request.energy_estimate_kwh,
                external_ref=request.external_ref,
            )
        )
        if not result.accepted:
            log.warning(
                "webhook.job_rejected_by_admission",
                external_ref=request.external_ref,
                reason=result.decision.reason.value if result.decision.reason else None,
                detail=result.decision.detail,
            )
            return None
        return str(result.job_id)

    webhook.set_register(register)
    log.info("webhook.started", region=settings.sources.regions[0])
    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(title="carbon-aware-scheduler webhook", lifespan=lifespan)
app.include_router(webhook.router)
