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
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class DispatchRequest:
    """Everything an executor needs, and nothing about *why* the job is being released.

    The guard's forced dispatches and the scheduler's planned ones produce identical
    requests on purpose. A dispatcher that could tell them apart would eventually treat
    them differently, and the guard's release is the one that must never be deprioritised.
    """

    job_id: UUID
    cpu_cores: float
    mem_gb: float
    duration_est_s: int
    #: Upstream identifier, e.g. a Kubernetes namespace/name. None for API-only jobs.
    external_ref: str | None = None
    region: str | None = None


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


class Dispatcher(Protocol):
    """Releases a job to whatever actually runs it.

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
