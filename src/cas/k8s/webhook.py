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
from cas.k8s.annotations import JOB_ID, JobRequest, cronjob_propagation, parse_job
from cas.k8s.client import MANAGED_LABEL

log = get_logger(__name__)

router = APIRouter()

ADMISSION_API_VERSION = "admission.k8s.io/v1"


def _escape(key: str) -> str:
    """RFC 6901 escaping for a JSON Pointer path segment.

    `~` first, then `/` — the other order would re-escape the tilde this step introduces.
    Every key here contains a `/` (`cas.io/deadline`), so getting it wrong means a patch
    that addresses a nested object which does not exist. The API server rejects the whole
    patch and admits the object unchanged, so the failure is silent.
    """
    return key.replace("~", "~0").replace("/", "~1")


#: `cas.io/job-id` contains a `/`, so the pointer to it must be escaped. Written literally
#: it would address a nested object that does not exist, and the API server would reject
#: the patch — after having already admitted the Job, leaving it unsuspended and
#: unregistered. A silent half-failure.
_JOB_ID_POINTER = "/metadata/annotations/" + _escape(JOB_ID)
_ANNOTATIONS_POINTER = "/spec/jobTemplate/metadata/annotations"
_LABELS_POINTER = "/spec/jobTemplate/metadata/labels"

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


@router.post("/admission/cronjobs")
async def admit_cronjob(request: Request) -> JSONResponse:
    """Copy a CronJob's carbon annotations down onto the Jobs it will create (T4.6).

    Kubernetes inherits only `spec.jobTemplate.metadata`, so a user who annotates the
    CronJob itself — the obvious thing to do — gets a CronJob that looks scheduled and
    Jobs that are not. This patch closes that gap, after which each created Job is handled
    by the ordinary Job webhook with no special cases.

    Same contract as `/admission/jobs`: **this never rejects.**
    """
    try:
        review = await request.json()
    except Exception as exc:
        log.error("webhook.unreadable_cronjob_request", error=str(exc))
        return _response(uid="", warnings=["admission review could not be parsed"])

    uid = str(((review or {}).get("request") or {}).get("uid") or "")
    try:
        payload = (review.get("request") or {}).get("object") or {}
        propagate, warnings = cronjob_propagation(payload)
        if not propagate:
            return _response(uid=uid, warnings=warnings)

        log.info(
            "webhook.cronjob_propagated",
            uid=uid,
            name=(payload.get("metadata") or {}).get("name"),
            annotations=sorted(propagate),
        )
        return _response(uid=uid, patch=_propagate_patch(payload, propagate), warnings=warnings)
    except Exception as exc:
        log.exception("webhook.unhandled_cronjob_error", uid=uid, error=str(exc))
        return _response(
            uid=uid, warnings=[f"carbon-aware scheduling skipped: {type(exc).__name__}"]
        )


def _propagate_patch(payload: dict[str, Any], annotations: dict[str, str]) -> list[dict[str, Any]]:
    """Write the annotations and the managed label onto `spec.jobTemplate.metadata`.

    The parent maps are created first when absent. JSON Patch will not auto-create them,
    and adding `/spec/jobTemplate/metadata/annotations/x` under a missing `annotations`
    object fails the whole patch — which the API server then ignores, leaving a CronJob
    that looks patched and is not.
    """
    template = (payload.get("spec") or {}).get("jobTemplate") or {}
    metadata = template.get("metadata") or {}
    ops: list[dict[str, Any]] = []

    if "metadata" not in template:
        ops.append({"op": "add", "path": "/spec/jobTemplate/metadata", "value": {}})
    if "annotations" not in metadata:
        ops.append({"op": "add", "path": "/spec/jobTemplate/metadata/annotations", "value": {}})
    if "labels" not in metadata:
        ops.append({"op": "add", "path": "/spec/jobTemplate/metadata/labels", "value": {}})

    for key, value in annotations.items():
        ops.append({"op": "add", "path": f"{_ANNOTATIONS_POINTER}/{_escape(key)}", "value": value})

    # Without the label, the Job webhook's objectSelector never sees the created Jobs and
    # the annotations sit there doing nothing.
    ops.append(
        {"op": "add", "path": f"{_LABELS_POINTER}/{_escape(MANAGED_LABEL)}", "value": "true"}
    )
    return ops


@router.get("/healthz/webhook")
async def healthz() -> JSONResponse:
    """Readiness. Reports whether a scheduler client is wired up.

    Returns 200 even when it is not: the webhook is still *serving*, and answering 503
    would take it out of the Service, which under `failurePolicy: Ignore` means every Job
    silently stops being deferred. The `ready` flag is what a dashboard should alert on.
    """
    return JSONResponse(content={"serving": True, "ready": _state.register is not None})
