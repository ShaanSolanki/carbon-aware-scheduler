"""Kubernetes controller and dispatcher (T4.3, ARCHITECTURE §9).

Watches the Jobs the webhook suspended, un-suspends each one when the scheduler says so,
and narrates every decision back into the cluster as annotations and Events.

**Everything the system decided is visible through plain `kubectl`.** `kubectl describe job`
shows why a Job is waiting, which slot it was given, what that slot was expected to emit,
and — if it comes to it — that the Deadline Safety Guard released it early. That is
deliberate: a scheduler whose reasoning can only be read out of its own database is a
scheduler nobody will trust in someone else's cluster, and it makes for a demonstration
that needs no bespoke UI.

**Losing a Job is the failure mode this file exists to prevent.** A suspended Job that the
controller has forgotten about will sit there until a human notices, and nothing else in
the system will report it — the scheduler thinks it dispatched, the cluster thinks it is
waiting. So:

* `reconcile` **re-adopts from cluster state**, not from memory. On restart the controller
  lists every managed Job and rebuilds its index from what is actually there.
* A `410 Gone` on the watch triggers a full re-list. Resuming from a resource version the
  API server has discarded silently skips every change in between, which is precisely how
  a Job goes missing.
* The index is keyed on the scheduler's job id, taken from the annotation the webhook
  wrote, so the mapping survives a restart of either side.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from cas.core.logging import get_logger
from cas.core.timeutil import utcnow
from cas.k8s.annotations import CO2_AVOIDED_G, JOB_ID, SCHEDULED_SLOT
from cas.k8s.client import ClusterClient, JobSnapshot, ResourceVersionGoneError
from cas.schedule.dispatch import (
    DispatchRequest,
    DispatchResult,
    ExecutionState,
    ExecutionStatus,
)

log = get_logger(__name__)

#: Event reasons, as they appear in `kubectl describe job`.
DEFERRED = "CarbonDeferred"
DISPATCHED = "CarbonDispatched"
FORCED = "ForcedDispatch"
ADOPTED = "CarbonReadopted"

#: How long to wait before restarting a watch that ended or failed. Short, because for as
#: long as the watch is down the controller is blind to new Jobs.
WATCH_BACKOFF_S = 2.0


@dataclass
class JobIndex:
    """Scheduler job id to cluster Job, rebuilt from cluster state on every reconcile.

    Deliberately not authoritative. It is a cache of what the last list or watch saw, and
    every write path tolerates the Job having vanished since — the cluster is the source of
    truth, this is only how the controller finds things quickly.
    """

    by_job_id: dict[str, JobSnapshot] = field(default_factory=dict)

    def put(self, job: JobSnapshot) -> str | None:
        job_id = job.annotations.get(JOB_ID)
        if job_id:
            self.by_job_id[job_id] = job
        return job_id

    def drop(self, job: JobSnapshot) -> None:
        job_id = job.annotations.get(JOB_ID)
        if job_id:
            self.by_job_id.pop(job_id, None)

    def get(self, job_id: UUID | str) -> JobSnapshot | None:
        return self.by_job_id.get(str(job_id))

    def __len__(self) -> int:
        return len(self.by_job_id)


class JobController:
    """Keeps the cluster and the scheduler agreeing about which Jobs are waiting."""

    def __init__(self, client: ClusterClient) -> None:
        self._client = client
        self.index = JobIndex()

    async def reconcile(self) -> int:
        """Rebuild the index from cluster state. Returns how many Jobs were adopted.

        Called at startup and after any watch failure. **Re-listing rather than trusting
        memory is the whole point**: a controller that restarts mid-flight must pick up
        every Job the previous instance was managing, and the only record that survived
        the restart is the one in the cluster.
        """
        jobs, resource_version = await self._client.list_jobs()
        self.index = JobIndex()
        adopted = 0

        for job in jobs:
            if job.finished:
                # Already run. Indexing it would let a late dispatch try to un-suspend a
                # completed Job, which the API server rejects and which would look like a
                # controller bug.
                continue
            if self.index.put(job) is None:
                # Managed label but no scheduler id — the webhook patched the label and
                # then failed before registering, or someone applied the label by hand.
                log.warning(
                    "controller.unmanaged_job",
                    job=job.ref,
                    note=f"carries the managed label but no {JOB_ID} annotation",
                )
                continue
            adopted += 1

        log.info(
            "controller.reconciled",
            adopted=adopted,
            total=len(jobs),
            resource_version=resource_version,
        )
        self._resource_version = resource_version
        return adopted

    async def run_forever(self) -> None:
        """Reconcile, then watch, re-listing whenever the watch cannot be resumed."""
        while True:
            try:
                await self.reconcile()
                await self._watch()
            except asyncio.CancelledError:
                raise
            except ResourceVersionGoneError:
                # Expected, not exceptional: the API server discarded the history we asked
                # for. Re-listing is the only correct response — resuming from a stale
                # version would skip every change in between.
                log.info("controller.resource_version_gone", action="re-listing")
                continue
            except Exception as exc:
                log.exception("controller.watch_failed", error=str(exc))
                await asyncio.sleep(WATCH_BACKOFF_S)

    async def _watch(self) -> None:
        async for event in self._client.watch_jobs(self._resource_version):
            if event.type == "DELETED" or event.job.finished:
                self.index.drop(event.job)
                continue
            self.index.put(event.job)

    async def announce_plan(
        self, job_id: UUID, *, slot: datetime, expected_gco2: float | None = None
    ) -> bool:
        """Record the chosen slot on the Job, so `kubectl` can explain the wait.

        Returns False when the Job is no longer in the cluster.
        """
        job = self.index.get(job_id)
        if job is None:
            return False

        annotations = {SCHEDULED_SLOT: slot.isoformat()}
        if expected_gco2 is not None:
            annotations[CO2_AVOIDED_G] = f"{expected_gco2:.1f}"
        if not await self._client.annotate(job, annotations):
            self.index.drop(job)
            return False

        await self._client.emit_event(
            job,
            reason=DEFERRED,
            message=(
                f"Deferred to {slot.isoformat()} to run on cleaner electricity"
                + (f"; expected {expected_gco2:.1f} gCO2eq" if expected_gco2 else "")
            ),
        )
        return True


class K8sDispatcher:
    """`Dispatcher` (T3.7) that releases a Job by clearing `spec.suspend`.

    Implements the same Protocol as the local executor, so the guard and the scheduler
    loop are unchanged by running under Kubernetes — which is what the Protocol was for.
    """

    def __init__(self, controller: JobController, client: ClusterClient) -> None:
        self._controller = controller
        self._client = client

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        """Un-suspend the Job. **`request.forced` changes the narration and nothing else.**

        There is a test asserting that a forced and an unforced request take the identical
        code path, because a dispatcher able to act on that flag could deprioritise the one
        release that must never be deprioritised (ARCHITECTURE §7).
        """
        job = self._controller.index.get(request.job_id)
        if job is None:
            return DispatchResult(
                job_id=request.job_id,
                accepted=False,
                reason=(
                    f"no Kubernetes Job indexed for {request.job_id}; it may have been "
                    "deleted, or the controller has not reconciled yet"
                ),
            )

        if not await self._client.set_suspended(job, suspended=False):
            self._controller.index.drop(job)
            return DispatchResult(
                job_id=request.job_id,
                accepted=False,
                reason=f"Job {job.ref} no longer exists",
            )

        await self._client.emit_event(
            job,
            reason=FORCED if request.forced else DISPATCHED,
            message=(
                "Released by the Deadline Safety Guard because the job was about to miss "
                "its deadline; carbon was not considered"
                if request.forced
                else "Released at the scheduled slot"
            ),
            type_="Warning" if request.forced else "Normal",
        )
        log.info(
            "controller.dispatched",
            job=job.ref,
            job_id=str(request.job_id),
            forced=request.forced,
        )
        return DispatchResult(
            job_id=request.job_id,
            accepted=True,
            handle=f"k8s:{job.namespace}/{job.name}",
            dispatched_at=utcnow(),
        )

    async def poll(self, handle: str) -> ExecutionStatus:
        """Where the Job has got to, from cluster state.

        Deliberately re-reads rather than trusting the index: the index is a watch cache,
        and a Job that finished between events would otherwise be reported as still
        running.
        """
        namespace, _, name = handle.removeprefix("k8s:").partition("/")
        if not namespace or not name:
            return ExecutionStatus(state=ExecutionState.UNKNOWN)

        jobs, _ = await self._client.list_jobs()
        match = next((j for j in jobs if j.namespace == namespace and j.name == name), None)
        if match is None:
            return ExecutionStatus(state=ExecutionState.UNKNOWN)
        if not match.finished:
            return ExecutionStatus(
                state=ExecutionState.PENDING if match.suspended else ExecutionState.RUNNING
            )
        return ExecutionStatus(state=ExecutionState.SUCCEEDED)

    async def release(self, handle: str) -> None:
        """Nothing to free: the cluster owns the Job's lifecycle, not this process.

        Present because the Protocol requires it (T3.7). The local executor holds a
        subprocess transport that genuinely leaks without this; here the equivalent
        bookkeeping is the watch index, which the watch itself prunes on DELETED.
        """
        with contextlib.suppress(ValueError):
            namespace, _, name = handle.removeprefix("k8s:").partition("/")
            log.debug("controller.released", namespace=namespace, name=name)
