"""`POST /v1/jobs` (T3.2, ARCHITECTURE §10).

Thin, like `forecast_router`: parse, delegate, serialise. Everything worth testing is in
`cas.schedule.submission` and `cas.schedule.admission`, where it runs without an HTTP
client.

**A rejection is a 422 with an RFC7807 body naming the reason**, not a 200 carrying a
sad-looking payload. A caller has to be able to tell "your job is queued" from "your job
will never run" by looking at the status code, because the two demand completely
different responses from whatever submitted it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cas.core.errors import InfeasibleJobError
from cas.core.logging import get_logger
from cas.core.models import JobSpec, ResourceEstimate, UtcDatetime
from cas.core.timeutil import assert_aware
from cas.schedule.submission import SubmissionService

log = get_logger(__name__)

router = APIRouter()

#: Set once at startup, like the forecast router's. Kept as a module hook so the router
#: can be mounted in a wiring test with no database behind it.
_service: SubmissionService | None = None


def set_service(service: SubmissionService) -> None:
    global _service
    _service = service


def get_service() -> SubmissionService:
    if _service is None:
        raise RuntimeError("submission service not configured; call set_service() at startup")
    return _service


class SubmitJobRequest(BaseModel):
    """The submission body, flat as ARCHITECTURE §10 specifies.

    Flat on the wire, nested in the domain: `resources` groups cores and memory because
    the energy model takes them together, but a client should not have to know that.
    """

    model_config = ConfigDict(extra="forbid")

    deadline: UtcDatetime
    duration_est_s: Annotated[int, Field(gt=0)]
    cpu_cores: Annotated[float, Field(gt=0)]
    mem_gb: Annotated[float, Field(gt=0)]
    region_pref: str | None = None
    region_flexible: bool = False
    energy_estimate_kwh: Annotated[float, Field(gt=0)] | None = None
    external_ref: str | None = None

    @field_validator("deadline")
    @classmethod
    def _deadline_must_be_aware(cls, value: datetime) -> datetime:
        """Rejected at the boundary so it becomes a 422, not a 500.

        `JobSpec` refuses a naive datetime too, but by then it is an exception from deep
        in the domain rather than a validation error the client can act on. A deadline
        without an offset is ambiguous by hours, which for this system is the difference
        between a met deadline and a missed one — so guessing UTC is not an option
        (ARCHITECTURE §4).
        """
        return assert_aware(value, name="deadline")

    def to_spec(self) -> JobSpec:
        return JobSpec(
            deadline=self.deadline,
            duration_est_s=self.duration_est_s,
            resources=ResourceEstimate(cpu_cores=self.cpu_cores, mem_gb=self.mem_gb),
            region_pref=self.region_pref,
            region_flexible=self.region_flexible,
            energy_estimate_kwh=self.energy_estimate_kwh,
            external_ref=self.external_ref,
        )


@router.post("/v1/jobs", status_code=202)
async def submit_job(
    body: SubmitJobRequest,
    service: SubmissionService = Depends(get_service),  # noqa: B008 - FastAPI's DI idiom
) -> Response:
    """Submit a job. 202 when queued, 422 with a reason when it can never run."""
    result = await service.submit(body.to_spec())

    if not result.accepted:
        reason = result.decision.reason
        # Reuses the existing taxonomy rather than inventing a status here, so the
        # `type` URI a client branches on is the same one the rest of the system emits
        # for an impossible job (CONVENTIONS §3).
        error = InfeasibleJobError(
            result.decision.detail,
            job_id=str(result.job_id),
            reason=None if reason is None else reason.value,
        )
        return JSONResponse(
            status_code=error.http_status,
            content=error.as_problem(),
            media_type="application/problem+json",
        )

    payload: dict[str, Any] = {
        "job_id": str(result.job_id),
        "state": result.state.value,
        "latest_safe_start": (
            None
            if result.decision.latest_safe_start is None
            else result.decision.latest_safe_start.isoformat()
        ),
        # Surfaced because it is a reported thesis parameter and because a client with a
        # tight deadline deserves to see how much of its slack the guard has reserved.
        "margin_s": (
            None if result.decision.margin is None else int(result.decision.margin.total_seconds())
        ),
    }
    return JSONResponse(status_code=202, content=payload)
