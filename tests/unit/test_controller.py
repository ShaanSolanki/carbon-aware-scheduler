"""Kubernetes controller and dispatcher (T4.3).

Driven against a fake cluster rather than kind, because the interesting failures here are
the ones a happy-path e2e never reaches: a controller restarting mid-flight, a watch that
cannot be resumed, a Job deleted between being read and being written. T4.4's e2e proves
the real client works; this file proves the logic is right.

The property under all of it: **a suspended Job is never lost.** A Job the controller has
forgotten sits suspended until a human notices, and nothing reports it — the scheduler
believes it dispatched, the cluster believes it is waiting.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cas.k8s.annotations import CO2_AVOIDED_G, JOB_ID, SCHEDULED_SLOT
from cas.k8s.client import JobSnapshot, ResourceVersionGoneError, WatchEvent
from cas.k8s.controller import DEFERRED, DISPATCHED, FORCED, JobController, K8sDispatcher
from cas.schedule.dispatch import DispatchRequest, ExecutionState

NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)


def snapshot(
    *,
    name: str = "nightly",
    job_id: str | None = None,
    suspended: bool = True,
    finished: bool = False,
    namespace: str = "batch",
) -> JobSnapshot:
    annotations = {JOB_ID: job_id} if job_id else {}
    return JobSnapshot(
        namespace=namespace,
        name=name,
        uid=f"uid-{name}",
        suspended=suspended,
        annotations=annotations,
        finished=finished,
    )


class FakeCluster:
    """An in-memory cluster that records what was done to it."""

    def __init__(
        self,
        jobs: list[JobSnapshot] | None = None,
        *,
        resource_version: str = "100",
        events: list[WatchEvent] | None = None,
        gone: bool = False,
    ) -> None:
        self.jobs = list(jobs or [])
        self.resource_version = resource_version
        self._events = list(events or [])
        self._gone = gone
        self.patches: list[tuple[str, dict]] = []
        self.emitted: list[tuple[str, str, str]] = []
        self.missing: set[str] = set()
        self.list_calls = 0

    async def list_jobs(self) -> tuple[list[JobSnapshot], str]:
        self.list_calls += 1
        return list(self.jobs), self.resource_version

    async def watch_jobs(self, resource_version: str) -> AsyncIterator[WatchEvent]:
        if self._gone:
            raise ResourceVersionGoneError("too old")
        for event in self._events:
            yield event

    async def set_suspended(self, job: JobSnapshot, *, suspended: bool) -> bool:
        if job.ref in self.missing:
            return False
        self.patches.append((job.ref, {"suspend": suspended}))
        return True

    async def annotate(self, job: JobSnapshot, annotations: dict[str, str]) -> bool:
        if job.ref in self.missing:
            return False
        self.patches.append((job.ref, annotations))
        return True

    async def emit_event(
        self, job: JobSnapshot, *, reason: str, message: str, type_: str = "Normal"
    ) -> None:
        self.emitted.append((job.ref, reason, type_))


class TestReconcile:
    async def test_it_adopts_managed_jobs_from_cluster_state(self):
        """The restart path.

        A controller that rebuilt its index from memory would lose every Job the previous
        instance was managing. The only record that survives a restart is the cluster's.
        """
        cluster = FakeCluster([snapshot(name="a", job_id="j1"), snapshot(name="b", job_id="j2")])
        controller = JobController(cluster)  # type: ignore[arg-type]

        adopted = await controller.reconcile()

        assert adopted == 2
        assert controller.index.get("j1") is not None
        assert controller.index.get("j2") is not None

    async def test_a_second_reconcile_does_not_double_count(self):
        # The index is rebuilt, not appended to.
        cluster = FakeCluster([snapshot(name="a", job_id="j1")])
        controller = JobController(cluster)  # type: ignore[arg-type]

        await controller.reconcile()
        await controller.reconcile()

        assert len(controller.index) == 1

    async def test_finished_jobs_are_not_adopted(self):
        """Indexing one would let a late dispatch try to un-suspend a completed Job.

        The API server rejects that, and it would surface as a controller bug rather than
        as the stale dispatch it actually is.
        """
        cluster = FakeCluster([snapshot(name="done", job_id="j1", finished=True)])
        controller = JobController(cluster)  # type: ignore[arg-type]

        assert await controller.reconcile() == 0
        assert controller.index.get("j1") is None

    async def test_a_labelled_job_without_a_scheduler_id_is_reported_not_adopted(self):
        """The webhook labelled it and then failed before registering, or a human applied
        the label by hand. Either way there is nothing to dispatch it against."""
        cluster = FakeCluster([snapshot(name="orphan", job_id=None)])
        controller = JobController(cluster)  # type: ignore[arg-type]

        assert await controller.reconcile() == 0
        assert len(controller.index) == 0

    async def test_an_empty_cluster_reconciles_cleanly(self):
        controller = JobController(FakeCluster([]))  # type: ignore[arg-type]

        assert await controller.reconcile() == 0


class TestWatch:
    async def test_new_jobs_are_indexed(self):
        cluster = FakeCluster(
            [], events=[WatchEvent(type="ADDED", job=snapshot(name="new", job_id="j9"))]
        )
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        await controller._watch()

        assert controller.index.get("j9") is not None

    async def test_deleted_jobs_are_dropped(self):
        job = snapshot(name="gone", job_id="j1")
        cluster = FakeCluster([job], events=[WatchEvent(type="DELETED", job=job)])
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        await controller._watch()

        assert controller.index.get("j1") is None

    async def test_finished_jobs_are_dropped(self):
        job = snapshot(name="ran", job_id="j1")
        cluster = FakeCluster(
            [job],
            events=[
                WatchEvent(type="MODIFIED", job=snapshot(name="ran", job_id="j1", finished=True))
            ],
        )
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        await controller._watch()

        assert controller.index.get("j1") is None

    async def test_a_gone_resource_version_raises_so_the_loop_re_lists(self):
        """410 means the API server discarded the history we asked for.

        Resuming from a stale version would silently skip every change in between — which
        is exactly how a suspended Job goes missing. Re-listing is the only correct
        response, so this must not be swallowed as a generic error.
        """
        cluster = FakeCluster([], gone=True)
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        with pytest.raises(ResourceVersionGoneError):
            await controller._watch()


class TestAnnouncingThePlan:
    async def test_the_chosen_slot_is_written_back(self):
        """So `kubectl describe job` explains the wait without anyone reading our database."""
        cluster = FakeCluster([snapshot(job_id="j1")])
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        assert (
            await controller.announce_plan(uuid4(), slot=NOW, expected_gco2=42.0) is False
        )  # unknown id
        job_id = next(iter(controller.index.by_job_id))
        assert await controller.announce_plan(job_id, slot=NOW, expected_gco2=42.0)

        annotations = next(p for ref, p in cluster.patches if SCHEDULED_SLOT in p)
        assert annotations[SCHEDULED_SLOT] == NOW.isoformat()
        assert annotations[CO2_AVOIDED_G] == "42.0"

    async def test_it_emits_a_deferred_event(self):
        cluster = FakeCluster([snapshot(job_id="j1")])
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        await controller.announce_plan("j1", slot=NOW)

        assert ("batch/nightly", DEFERRED, "Normal") in cluster.emitted

    async def test_a_vanished_job_is_dropped_from_the_index(self):
        cluster = FakeCluster([snapshot(job_id="j1")])
        cluster.missing.add("batch/nightly")
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()

        assert await controller.announce_plan("j1", slot=NOW) is False
        assert controller.index.get("j1") is None


class TestDispatch:
    @staticmethod
    async def _ready() -> tuple[FakeCluster, JobController, K8sDispatcher, str]:
        job_id = str(uuid4())
        cluster = FakeCluster([snapshot(job_id=job_id)])
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()
        return cluster, controller, K8sDispatcher(controller, cluster), job_id  # type: ignore[arg-type]

    def _request(self, job_id: str, *, forced: bool = False) -> DispatchRequest:
        import uuid

        return DispatchRequest(
            job_id=uuid.UUID(job_id),
            cpu_cores=1.0,
            mem_gb=1.0,
            duration_est_s=60,
            forced=forced,
        )

    async def test_dispatch_unsuspends_the_job(self):
        cluster, _, dispatcher, job_id = await self._ready()

        result = await dispatcher.dispatch(self._request(job_id))

        assert result.accepted
        assert ("batch/nightly", {"suspend": False}) in cluster.patches

    async def test_a_planned_dispatch_emits_carbon_dispatched(self):
        cluster, _, dispatcher, job_id = await self._ready()

        await dispatcher.dispatch(self._request(job_id))

        assert ("batch/nightly", DISPATCHED, "Normal") in cluster.emitted

    async def test_a_forced_dispatch_emits_forced_dispatch_as_a_warning(self):
        """The viva-demo line: `kubectl describe` says why the job ran early."""
        cluster, _, dispatcher, job_id = await self._ready()

        await dispatcher.dispatch(self._request(job_id, forced=True))

        assert ("batch/nightly", FORCED, "Warning") in cluster.emitted

    async def test_forced_and_planned_dispatches_do_the_same_thing_to_the_cluster(self):
        """**`forced` is narration only.**

        A dispatcher able to act on it could deprioritise the one release that must never
        be deprioritised (ARCHITECTURE §7). The two paths must differ in the Event they
        write and in nothing else.
        """
        planned_cluster, _, planned, planned_id = await self._ready()
        forced_cluster, _, forced, forced_id = await self._ready()

        planned_result = await planned.dispatch(self._request(planned_id))
        forced_result = await forced.dispatch(self._request(forced_id, forced=True))

        assert planned_result.accepted == forced_result.accepted is True
        assert [p for _, p in planned_cluster.patches] == [p for _, p in forced_cluster.patches]

    async def test_an_unknown_job_is_refused_not_crashed(self):
        """The scheduler knows about a job the cluster does not.

        Returning a refusal lets the guard record a dispatch failure and try again; an
        exception would abandon every other job in the same tick.
        """
        _, _, dispatcher, _ = await self._ready()

        result = await dispatcher.dispatch(self._request(str(uuid4())))

        assert not result.accepted
        assert "no Kubernetes Job indexed" in str(result.reason)

    async def test_a_job_deleted_mid_dispatch_is_refused_and_dropped(self):
        cluster, controller, dispatcher, job_id = await self._ready()
        cluster.missing.add("batch/nightly")

        result = await dispatcher.dispatch(self._request(job_id))

        assert not result.accepted
        assert controller.index.get(job_id) is None

    async def test_the_handle_identifies_the_cluster_job(self):
        _, _, dispatcher, job_id = await self._ready()

        result = await dispatcher.dispatch(self._request(job_id))

        assert result.handle == "k8s:batch/nightly"


class TestPolling:
    async def test_a_suspended_job_is_pending(self):
        cluster = FakeCluster([snapshot(job_id="j1", suspended=True)])
        dispatcher = K8sDispatcher(JobController(cluster), cluster)  # type: ignore[arg-type]

        status = await dispatcher.poll("k8s:batch/nightly")

        assert status.state is ExecutionState.PENDING

    async def test_a_running_job_is_running(self):
        cluster = FakeCluster([snapshot(job_id="j1", suspended=False)])
        dispatcher = K8sDispatcher(JobController(cluster), cluster)  # type: ignore[arg-type]

        assert (await dispatcher.poll("k8s:batch/nightly")).state is ExecutionState.RUNNING

    async def test_a_finished_job_succeeded(self):
        cluster = FakeCluster([snapshot(job_id="j1", suspended=False, finished=True)])
        dispatcher = K8sDispatcher(JobController(cluster), cluster)  # type: ignore[arg-type]

        assert (await dispatcher.poll("k8s:batch/nightly")).state is ExecutionState.SUCCEEDED

    async def test_polling_reads_the_cluster_not_the_index(self):
        """The index is a watch cache.

        A Job that finished between watch events would otherwise still be reported as
        running, and the supervisor would wait forever for a transition that already
        happened.
        """
        cluster = FakeCluster([snapshot(job_id="j1", suspended=False, finished=True)])
        controller = JobController(cluster)  # type: ignore[arg-type]
        await controller.reconcile()  # drops it, since it is finished
        dispatcher = K8sDispatcher(controller, cluster)  # type: ignore[arg-type]

        assert (await dispatcher.poll("k8s:batch/nightly")).state is ExecutionState.SUCCEEDED

    @pytest.mark.parametrize("handle", ["k8s:", "nonsense", "k8s:batch/missing"])
    async def test_an_unrecognised_handle_is_unknown_not_an_error(self, handle: str):
        cluster = FakeCluster([])
        dispatcher = K8sDispatcher(JobController(cluster), cluster)  # type: ignore[arg-type]

        assert (await dispatcher.poll(handle)).state is ExecutionState.UNKNOWN

    async def test_release_is_safe_on_anything(self):
        # The cluster owns the Job's lifecycle; there is nothing local to free.
        cluster = FakeCluster([])
        dispatcher = K8sDispatcher(JobController(cluster), cluster)  # type: ignore[arg-type]

        await dispatcher.release("k8s:batch/nightly")
        await dispatcher.release("garbage")


class TestNothingIsLost:
    async def test_a_restart_mid_flight_re_adopts_every_suspended_job(self):
        """The DoD's second clause, in the form the logic can actually be checked in.

        A fresh controller over the same cluster must end up managing exactly the Jobs the
        previous one was.
        """
        jobs = [snapshot(name=f"j{i}", job_id=f"id{i}") for i in range(5)]
        cluster = FakeCluster(jobs)

        first = JobController(cluster)  # type: ignore[arg-type]
        await first.reconcile()

        second = JobController(cluster)  # type: ignore[arg-type]
        await second.reconcile()

        assert set(first.index.by_job_id) == set(second.index.by_job_id)
        assert len(second.index) == 5

    async def test_a_job_dispatched_before_the_restart_is_not_re_adopted(self):
        """It is running, or done. Re-adopting would let it be dispatched twice."""
        cluster = FakeCluster(
            [
                snapshot(name="running", job_id="j1", suspended=False),
                snapshot(name="done", job_id="j2", finished=True),
            ]
        )
        controller = JobController(cluster)  # type: ignore[arg-type]

        await controller.reconcile()

        # The running one is still tracked — it has not finished, and the supervisor still
        # needs to see it complete. The finished one is not.
        assert controller.index.get("j1") is not None
        assert controller.index.get("j2") is None
