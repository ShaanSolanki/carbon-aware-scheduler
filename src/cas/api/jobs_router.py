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

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api.schemas import JobListResponse, SubmitJobResponse
from cas.core.db import session_scope
from cas.core.errors import InfeasibleJobError
from cas.core.logging import get_logger
from cas.core.models import JobSpec, ResourceEstimate, UtcDatetime
from cas.core.states import LIVE_STATES, JobState
from cas.core.tables import JobRow
from cas.core.timeutil import assert_aware, utcnow
from cas.schedule.submission import SubmissionService

log = get_logger(__name__)

router = APIRouter()

#: Set once at startup, like the forecast router's. Kept as a module hook so the router
#: can be mounted in a wiring test with no database behind it.
#: Cap on `GET /v1/jobs`. A dashboard table is unreadable past a few hundred rows anyway,
#: and an uncapped list is an easy way to ask the API to serialise the whole history.
MAX_LIST = 1000

_service: SubmissionService | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def set_session_factory(factory: async_sessionmaker[AsyncSession]) -> None:
    global _session_factory
    _session_factory = factory


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        raise RuntimeError("jobs router not configured; call set_session_factory() at startup")
    return _session_factory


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


@router.get("/v1/jobs", response_model=JobListResponse)
async def list_jobs(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
    state: Annotated[
        str | None, Query(description="Filter by job state, e.g. QUEUED or DISPATCHED.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = 200,
) -> Response:
    """Jobs, newest first, for the deferred queue and the dispatch timeline (T5.5).

    **Ordered by `latest_safe_start` when listing live jobs**, because that is the order
    the Deadline Safety Guard will act in — a queue view sorted by submission time would
    show a different order from the one the system is actually working to, which is
    precisely the thing an operator is looking at this screen to understand.
    """
    async with session_scope(factory) as session:
        query = select(JobRow)
        if state:
            try:
                query = query.where(JobRow.state == JobState(state.upper()))
            except ValueError:
                # An unknown state is a client typo, not a server fault. An empty list with
                # the echo below is more useful than a 422 the dashboard has to handle.
                #
                # `count` is emitted here too, even though it is trivially zero. A branch
                # that drops a key forces the declared schema to mark that key optional,
                # and then every consumer of the *normal* path has to handle an absence
                # that never happens there.
                return JSONResponse(
                    content={"state": state, "count": 0, "jobs": [], "unknown_state": True}
                )

        live = state is None or JobState(state.upper()) in LIVE_STATES
        query = (
            query.order_by(JobRow.latest_safe_start.asc().nullslast())
            if live
            else query.order_by(JobRow.dispatched_at.desc().nullslast())
        ).limit(limit)

        rows = (await session.execute(query)).scalars().all()

    now = utcnow()
    return JSONResponse(
        content={
            "state": state,
            "count": len(rows),
            "jobs": [_serialise_job(row, now=now) for row in rows],
        }
    )


def _serialise_job(row: JobRow, *, now: datetime) -> dict[str, Any]:
    """One job, with the derived figures the queue view exists to show.

    `seconds_until_forced` is computed here rather than in the browser so that every
    consumer agrees with the guard about when a job runs out of slack. A dashboard doing
    its own arithmetic on `deadline` would drift from the guard the moment the margin
    formula changed (D-027), and would drift silently.
    """
    remaining: float | None = None
    if row.latest_safe_start is not None:
        remaining = (row.latest_safe_start - now).total_seconds()

    return {
        "job_id": str(row.id),
        "state": row.state.value,
        "external_ref": row.external_ref,
        "submitted_at": row.submitted_at.isoformat(),
        "deadline": row.deadline.isoformat(),
        "duration_est_s": row.duration_est_s,
        "cpu_cores": row.cpu_cores,
        "mem_gb": row.mem_gb,
        "region": row.assigned_region or row.region_pref,
        "assigned_slot": (None if row.assigned_slot is None else row.assigned_slot.isoformat()),
        "latest_safe_start": (
            None if row.latest_safe_start is None else row.latest_safe_start.isoformat()
        ),
        # Negative means the guard should already have dispatched it. Surfaced rather than
        # clamped: on the queue view that is the row an operator most needs to see.
        "seconds_until_forced": None if remaining is None else round(remaining),
        "dispatched_at": (None if row.dispatched_at is None else row.dispatched_at.isoformat()),
        "completed_at": (None if row.completed_at is None else row.completed_at.isoformat()),
        "rejection_reason": row.rejection_reason,
    }


@router.post(
    "/v1/jobs",
    status_code=202,
    response_model=SubmitJobResponse,
    # The rejection path is the interesting half of this endpoint, and a generated client
    # that only knows about the 202 would leave a caller parsing the reason by hand.
    #
    # Declared as a union, and hand-written rather than passed as `model`, because this one
    # status code genuinely carries two different bodies: an infeasible job returns our
    # RFC7807 problem, while a malformed request body returns FastAPI's own
    # `HTTPValidationError` before the handler is ever reached. Naming only one would
    # generate a client type that is wrong half the time — and silently, since both shapes
    # happen to carry a `detail` field.
    responses={
        422: {
            "description": "The job can never run, or the request body is malformed.",
            "content": {
                "application/json": {
                    "schema": {
                        # Both by `$ref`: `ProblemResponse` reaches the components section
                        # via the forecast router's 503, and `HTTPValidationError` via
                        # FastAPI's own validation handling. A test asserts both refs
                        # resolve, so this cannot rot into a dangling pointer if either of
                        # those declarations moves.
                        "anyOf": [
                            {"$ref": "#/components/schemas/ProblemResponse"},
                            {"$ref": "#/components/schemas/HTTPValidationError"},
                        ]
                    }
                }
            },
        }
    },
)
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
