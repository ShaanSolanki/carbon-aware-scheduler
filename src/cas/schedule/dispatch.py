"""Dispatcher protocol (T3.6/T3.7, ARCHITECTURE §9).

The seam between deciding *when* a job runs and actually running it. It exists as a
Protocol before any implementation does, because the Deadline Safety Guard must be able to
force a dispatch without knowing or caring what executes the work — and because the guard
is being built first, deliberately (ARCHITECTURE §7).

**A dispatch failure is not a deadline violation.** The two are recorded separately and
must stay separate: the guard's claim is that it *released* every job before its bound,
which is the part the scheduler controls. Whether the executor then accepted it is the
executor's business, and folding an executor outage into the violation count would make
the zero-violation figure a statement about someone else's infrastructure.

The implementation lands in T3.7. Only the contract lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID


class ExecutionState(StrEnum):
    """What the executor says about work it accepted.

    Deliberately *not* `JobState`. The scheduler's lifecycle includes states no executor
    knows about (QUEUED, SCHEDULED, REJECTED), and an executor that could return them
    would be able to drive the scheduler's state machine from outside. Mapping happens in
    one place, where it can be read.
    """

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    #: The executor has no record of this handle. Distinct from FAILED: a job it never
    #: heard of and a job it ran and lost are different problems.
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class DispatchRequest:
    """Everything an executor needs to run a job.

    `forced` is **narration only**. It exists because `kubectl describe job` should be able
    to say "this ran because it was about to miss its deadline" rather than leaving an
    operator to infer it — and that explanation is most of the demonstrable value of the
    Kubernetes integration (T4.3).

    **It must never change what a dispatcher does.** A dispatcher that queued, throttled or
    ordered differently on this flag would be able to deprioritise exactly the release that
    must never be deprioritised. That is not left to good intentions: every dispatcher has
    a test asserting it treats both values identically, and `forced` is deliberately last
    and defaulted so no existing caller has to think about it.
    """

    job_id: UUID
    cpu_cores: float
    mem_gb: float
    duration_est_s: int
    #: Upstream identifier, e.g. a Kubernetes namespace/name. None for API-only jobs.
    external_ref: str | None = None
    region: str | None = None
    #: True when the Deadline Safety Guard released this job rather than the optimiser.
    forced: bool = False


@dataclass(frozen=True)
class DispatchResult:
    """Whether the executor accepted the job, and what it called it.

    `accepted=False` carries a reason rather than raising, because a refused dispatch is
    an ordinary operational event the caller has to record and continue past — the guard
    still has other jobs to release in the same tick.
    """

    job_id: UUID
    accepted: bool
    reason: str | None = None
    #: The executor's own handle for the work, when it gives one.
    handle: str | None = None
    dispatched_at: datetime | None = None


@dataclass(frozen=True)
class ExecutionStatus:
    """A poll answer: where the work is, and when it actually ran.

    `started_at` and `finished_at` are the executor's **measured** times, not the
    scheduler's plan. The whole emissions calculation integrates over the interval a job
    really occupied, so a figure derived from when it was *supposed* to run would be a
    claim about the schedule rather than about the grid (ARCHITECTURE §8).
    """

    state: ExecutionState
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    error: str | None = None

    @property
    def terminal(self) -> bool:
        return self.state in {ExecutionState.SUCCEEDED, ExecutionState.FAILED}


class Dispatcher(Protocol):
    """Releases a job to whatever actually runs it, and reports back on it.

    A Protocol rather than a base class so that a test double, the local executor (T3.7),
    and the Kubernetes dispatcher (M6) are interchangeable without a shared ancestor. The
    guard depends on this name and nothing beneath it.
    """

    async def dispatch(self, request: DispatchRequest) -> DispatchResult:
        """Release `request`. Must not raise for an ordinary refusal — return the reason.

        Implementations are expected to be idempotent per `job_id` where the executor
        allows it: a retried dispatch after an ambiguous failure must not start the work
        twice.
        """
        ...

    async def poll(self, handle: str) -> ExecutionStatus:
        """Where the work behind `handle` has got to.

        Returns `UNKNOWN` rather than raising for a handle the executor does not
        recognise, so a restarted scheduler polling handles it no longer owns degrades to
        a reportable state instead of an exception loop.
        """
        ...

    async def release(self, handle: str) -> None:
        """The scheduler is finished with `handle`; free whatever it holds.

        Part of the Protocol rather than an implementation detail because every executor
        holds *something* per job — a subprocess transport locally, a watch or an
        informer entry in Kubernetes — and without a defined end to the handle's life a
        long-running scheduler accumulates one of them for every job it has ever run.

        Must be safe to call on an unknown or already-released handle.
        """
        ...
