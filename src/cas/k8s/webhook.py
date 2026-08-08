"""Mutating admission webhook for `batch/v1` Jobs (T4.2, ARCHITECTURE §9).

Intercepts Job creation. A Job carrying `cas.io/deadline` is suspended at birth and handed
to the scheduler, which un-suspends it when the grid is clean (T4.3). Everything else is
admitted untouched.

**This endpoint never rejects a Job. Not for a malformed annotation, not for a scheduler
outage, not for an unhandled exception.** It runs inside the API server's write path, so a
rejection here does not degrade carbon-aware scheduling — it stops someone's workload from
being created at all. The `MutatingWebhookConfiguration` also sets `failurePolicy: Ignore`
so that a webhook which is *down* is likewise harmless.

Those two together are a deliberate availability trade-off, and the thesis should present
it as one: **the system chooses to silently miss a scheduling opportunity rather than risk
blocking a cluster.** The alternative — `failurePolicy: Fail` — would make carbon-aware
scheduling a single point of failure for every Job in the cluster, which is not a bargain
any operator would take and not a design any examiner should accept.

The consequence is worth stating plainly: an unavailable webhook means Jobs run
immediately, at whatever carbon intensity happens to prevail. That is the correct failure
direction. Deadlines are never at risk from it, because a Job that was never suspended was
never deferred.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow
from cas.k8s.annotations import JOB_ID, JobRequest, parse_job

log = get_logger(__name__)

router = APIRouter()

ADMISSION_API_VERSION = "admission.k8s.io/v1"

#: JSON Pointer escapes `/` as `~1` (RFC 6901). `cas.io/job-id` contains one, so writing
#: the path literally would address a nested object that does not exist and the API server
#: would reject the patch — after having already admitted the Job, leaving it unsuspended
#: and unregistered.
_JOB_ID_POINTER = "/metadata/annotations/" + JOB_ID.replace("~", "~0").replace("/", "~1")

#: Called to hand an accepted Job to the scheduler. Returns the job id, or None if the
#: registration failed — in which case the Job is admitted **unsuspended**, because a Job
#: suspended with nobody tracking it would never run at all.
Register = Callable[[JobRequest], Awaitable[str | None]]


@dataclass
class WebhookState:
    register: Register | None = None


_state = WebhookState()


def set_register(register: Register) -> None:
    _state.register = register


@router.post("/admission/jobs")
async def admit_job(request: Request) -> JSONResponse:
    """Handle one `AdmissionReview`.

    Every path through this function returns `allowed: true`. The only question it ever
    answers is whether to attach a patch.
    """
    try:
        review = await request.json()
    except Exception as exc:
        # Not even valid JSON. There is no uid to echo, so the API server will treat the
        # response as a failure — and `failurePolicy: Ignore` turns that into an admit.
        log.error("webhook.unreadable_request", error=str(exc))
        return _response(uid="", warnings=["admission review could not be parsed"])

    uid = str(((review or {}).get("request") or {}).get("uid") or "")
    try:
        return await _handle(review, uid=uid, now=utcnow())
    except Exception as exc:
        # Deliberately broad, and the broadest in the codebase. Any bug in the parsing,
        # the patch construction or the scheduler client must cost a scheduling
        # opportunity, never a Job creation.
        log.exception("webhook.unhandled_error", uid=uid, error=str(exc))
        return _response(
            uid=uid, warnings=[f"carbon-aware scheduling skipped: {type(exc).__name__}"]
        )


async def _handle(review: dict[str, Any], *, uid: str, now: datetime) -> JSONResponse:
    payload = (review.get("request") or {}).get("object") or {}
    namespace = str((review.get("request") or {}).get("namespace") or "")

    parsed, warnings = parse_job(payload, now=now, namespace=namespace)
    if parsed is None:
        # Either not ours, or ours-but-unusable. Both are admitted untouched; the warnings
        # list is what tells the user which.
        if warnings:
            log.warning("webhook.annotation_unusable", uid=uid, warnings=warnings)
        return _response(uid=uid, warnings=warnings)

    register = _state.register
    if register is None:
        log.error("webhook.not_configured", uid=uid)
        return _response(uid=uid, warnings=["scheduler client not configured"])

    job_id = await register(parsed)
    if job_id is None:
        # Registration failed, or the scheduler refused the Job as infeasible (T3.2).
        # Admitting it **unsuspended** is the only safe answer: a suspended Job that
        # nothing is tracking would sit there until someone noticed by hand.
        log.warning(
            "webhook.registration_failed",
            uid=uid,
            external_ref=parsed.external_ref,
            action="admitted unsuspended so the Job still runs",
        )
        return _response(
            uid=uid,
            warnings=[
                *warnings,
                "the carbon-aware scheduler did not accept this Job; it will run "
                "immediately rather than being deferred",
            ],
        )

    log.info(
        "webhook.job_suspended",
        uid=uid,
        job_id=job_id,
        external_ref=parsed.external_ref,
        deadline=parsed.deadline.isoformat(),
        cpu_cores=parsed.cpu_cores,
        mem_gb=parsed.mem_gb,
    )
    return _response(uid=uid, patch=_suspend_patch(job_id), warnings=warnings)


def _suspend_patch(job_id: str) -> list[dict[str, Any]]:
    """Suspend the Job and stamp it with the scheduler's id.

    `add` rather than `replace` for both: RFC 6902 says `add` on an existing member
    replaces it, while `replace` on a missing one fails. Since `spec.suspend` may or may
    not already be present, only `add` is correct in both cases.

    The id is written back so the controller can correlate a cluster Job with a scheduler
    row without maintaining a separate index — and so `kubectl get job -o yaml` shows an
    operator exactly which scheduled job this is.
    """
    return [
        {"op": "add", "path": "/spec/suspend", "value": True},
        {"op": "add", "path": _JOB_ID_POINTER, "value": job_id},
    ]


def _response(
    *,
    uid: str,
    patch: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
) -> JSONResponse:
    """An `AdmissionReview` response. Always `allowed: true` — see the module docstring."""
    response: dict[str, Any] = {"uid": uid, "allowed": True}
    if patch:
        response["patchType"] = "JSONPatch"
        response["patch"] = base64.b64encode(json.dumps(patch).encode()).decode()
    if warnings:
        # Surfaced by kubectl on create, so a typo is visible immediately rather than
        # discovered when the Job fails to defer.
        response["warnings"] = warnings

    return JSONResponse(
        content={
            "apiVersion": ADMISSION_API_VERSION,
            "kind": "AdmissionReview",
            "response": response,
        }
    )


@router.get("/healthz/webhook")
async def healthz() -> JSONResponse:
    """Readiness. Reports whether a scheduler client is wired up.

    Returns 200 even when it is not: the webhook is still *serving*, and answering 503
    would take it out of the Service, which under `failurePolicy: Ignore` means every Job
    silently stops being deferred. The `ready` flag is what a dashboard should alert on.
    """
    return JSONResponse(content={"serving": True, "ready": _state.register is not None})
