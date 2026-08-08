"""The cluster operations the controller needs, and nothing else (T4.3, ARCHITECTURE §9).

A narrow Protocol over the four things this project does to a Kubernetes cluster: list
Jobs, watch Jobs, patch a Job, and record an Event. The real implementation wraps the
`kubernetes` client; tests substitute a fake.

**The narrowness is the point, twice over.** It keeps the controller's logic — which is
where the interesting failure modes live — testable without a cluster, so the reconcile
and re-adopt paths get real assertions instead of an e2e that only ever exercises the
happy case. And it is an executable statement of least privilege: the RBAC role in T4.4
grants exactly these verbs, and if that list and this Protocol ever disagree, one of them
is wrong.

`kubernetes` is an **optional** dependency (`pip install '.[k8s]'`), so it is imported
inside the constructor rather than at module scope. Phases 0-3 install and run without a
Kubernetes client on the machine, and importing this module must not break that.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from cas.core.logging import get_logger

log = get_logger(__name__)

#: Only Jobs carrying this label are watched. The `objectSelector` on the webhook uses the
#: same one, so the two agree on what "ours" means.
MANAGED_LABEL = "cas.io/managed"

#: `410 Gone` — the API server has discarded the resource version we asked to resume from,
#: usually because the watch was disconnected for longer than the etcd history window. The
#: only correct response is to re-list; resuming from a stale version silently skips every
#: change that happened in between.
GONE = 410


@dataclass(frozen=True)
class JobSnapshot:
    """A Kubernetes Job, reduced to what the controller reasons about."""

    namespace: str
    name: str
    uid: str
    suspended: bool
    annotations: dict[str, str]
    #: True once the Job has a completion time or a failure condition.
    finished: bool = False

    @property
    def ref(self) -> str:
        return f"{self.namespace}/{self.name}"


@dataclass(frozen=True)
class WatchEvent:
    """One item from a watch stream. `type` is ADDED / MODIFIED / DELETED."""

    type: str
    job: JobSnapshot


class ClusterClient(Protocol):
    """What the controller is allowed to do to a cluster."""

    async def list_jobs(self) -> tuple[list[JobSnapshot], str]:
        """Every managed Job, plus the resource version to resume a watch from.

        The version must come from the **list response**, not from the newest item — that
        is the only value the API server guarantees is a consistent starting point.
        """
        ...

    def watch_jobs(self, resource_version: str) -> AsyncIterator[WatchEvent]:
        """Changes since `resource_version`. Raises `ResourceVersionGoneError` on a 410."""
        ...

    async def set_suspended(self, job: JobSnapshot, *, suspended: bool) -> bool:
        """Patch `spec.suspend`. Returns False if the Job no longer exists."""
        ...

    async def annotate(self, job: JobSnapshot, annotations: dict[str, str]) -> bool:
        """Merge annotations onto the Job. Returns False if it no longer exists."""
        ...

    async def emit_event(
        self, job: JobSnapshot, *, reason: str, message: str, type_: str = "Normal"
    ) -> None:
        """Record a Kubernetes Event against the Job.

        Best-effort by contract: an Event that cannot be written must never stop a
        dispatch. Losing a line of narration is a much smaller problem than losing a job.
        """
        ...


class ResourceVersionGoneError(Exception):
    """The API server no longer has the history we asked to resume from (410).

    Named for the HTTP status it wraps. It is a control-flow signal rather than a failure:
    the controller catches it and re-lists, which is the documented correct response.
    """


class KubernetesClusterClient:
    """`ClusterClient` backed by the real API server."""

    def __init__(self, *, namespace: str | None = None) -> None:
        try:
            from kubernetes import client, config
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "the Kubernetes client is not installed; this project's Phase 4 features "
                "need `pip install '.[k8s]'`"
            ) from exc

        try:
            config.load_incluster_config()
            self._in_cluster = True
        except config.ConfigException:
            # Falls back to kubeconfig so the controller can be run against kind from a
            # developer machine, which is how T4.4's bootstrap script drives it.
            config.load_kube_config()
            self._in_cluster = False

        self._batch = client.BatchV1Api()
        self._core = client.CoreV1Api()
        self._models = client
        self._namespace = namespace

    async def list_jobs(self) -> tuple[list[JobSnapshot], str]:
        kwargs: dict[str, Any] = {"label_selector": MANAGED_LABEL}
        listing = (
            self._batch.list_namespaced_job(self._namespace, **kwargs)
            if self._namespace
            else self._batch.list_job_for_all_namespaces(**kwargs)
        )
        return (
            [_snapshot(item) for item in listing.items],
            str(listing.metadata.resource_version),
        )

    async def watch_jobs(self, resource_version: str) -> AsyncIterator[WatchEvent]:
        from kubernetes import watch

        stream = watch.Watch()
        func = (
            self._batch.list_namespaced_job
            if self._namespace
            else self._batch.list_job_for_all_namespaces
        )
        args = (self._namespace,) if self._namespace else ()
        try:
            for raw in stream.stream(
                func,
                *args,
                label_selector=MANAGED_LABEL,
                resource_version=resource_version,
                timeout_seconds=0,
            ):
                yield WatchEvent(type=str(raw["type"]), job=_snapshot(raw["object"]))
        except Exception as exc:
            if getattr(exc, "status", None) == GONE:
                raise ResourceVersionGoneError(str(exc)) from exc
            raise

    async def set_suspended(self, job: JobSnapshot, *, suspended: bool) -> bool:
        return self._patch(job, {"spec": {"suspend": suspended}})

    async def annotate(self, job: JobSnapshot, annotations: dict[str, str]) -> bool:
        return self._patch(job, {"metadata": {"annotations": annotations}})

    def _patch(self, job: JobSnapshot, body: dict[str, Any]) -> bool:
        from kubernetes.client.rest import ApiException

        try:
            self._batch.patch_namespaced_job(job.name, job.namespace, body)
        except ApiException as exc:
            if exc.status == 404:
                # Deleted between our reading it and our writing. Not an error: the job we
                # were about to act on no longer exists, so there is nothing to do.
                log.info("controller.job_gone", job=job.ref)
                return False
            raise
        return True

    async def emit_event(
        self, job: JobSnapshot, *, reason: str, message: str, type_: str = "Normal"
    ) -> None:
        from kubernetes.client.rest import ApiException

        event = self._models.CoreV1Event(
            metadata=self._models.V1ObjectMeta(
                generate_name=f"{job.name}-", namespace=job.namespace
            ),
            involved_object=self._models.V1ObjectReference(
                api_version="batch/v1",
                kind="Job",
                name=job.name,
                namespace=job.namespace,
                uid=job.uid,
            ),
            reason=reason,
            message=message,
            type=type_,
            reporting_component="carbon-aware-scheduler",
            reporting_instance="controller",
        )
        try:
            self._core.create_namespaced_event(job.namespace, event)
        except ApiException as exc:
            # Best-effort by contract. Events are narration for `kubectl describe`; losing
            # one is far cheaper than letting it stop a dispatch.
            log.warning("controller.event_failed", job=job.ref, reason=reason, error=str(exc))


def _snapshot(item: Any) -> JobSnapshot:  # noqa: ANN401 — an untyped kubernetes model
    meta = item.metadata
    spec = item.spec
    status = getattr(item, "status", None)
    conditions: Iterable[Any] = getattr(status, "conditions", None) or []
    finished = bool(getattr(status, "completion_time", None)) or any(
        c.type in {"Complete", "Failed"} and c.status == "True" for c in conditions
    )
    return JobSnapshot(
        namespace=str(meta.namespace),
        name=str(meta.name),
        uid=str(meta.uid),
        suspended=bool(getattr(spec, "suspend", False)),
        annotations=dict(meta.annotations or {}),
        finished=finished,
    )
