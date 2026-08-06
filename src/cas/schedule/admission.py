"""Admission control (T3.2, ARCHITECTURE §5).

**A job the system cannot possibly finish on time must never enter the queue.** That
sentence is the whole point of this module, and it is not defensive programming — it is
what keeps the zero-violation claim meaningful. A job admitted with a deadline it can
never meet becomes a violation the moment the clock passes it, and no amount of correct
scheduling downstream can undo an impossible promise made at the door. The alternative
failure mode is worse than a crash: the system keeps running, the queue keeps draining,
and the headline number quietly turns into a lie.

The checks are **ordered**, and the order is part of the contract. Each one is cheaper
and more fundamental than the next, and the reason surfaced to the caller is the *first*
thing wrong rather than an arbitrary one — a client told "too large for the cluster" when
the real problem is a deadline in the past will go and shrink a job for no reason.

This module is deliberately pure: no database, no clock, no HTTP. The decision is a
value, so every rejection path is testable without a container running.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from cas.core.models import JobSpec
from cas.core.settings import SchedulerSettings
from cas.core.timeutil import ensure_utc


class RejectionReason(StrEnum):
    """Why a job was refused. Stable strings — they reach clients and the audit trail.

    An enum rather than free text so a client can branch on the reason, and so the
    thesis can count rejections by cause without parsing sentences.
    """

    DEADLINE_IN_PAST = "deadline_in_past"
    CANNOT_FINISH_IN_TIME = "cannot_finish_in_time"
    EXCEEDS_CLUSTER_CAPACITY = "exceeds_cluster_capacity"


@dataclass(frozen=True)
class AdmissionDecision:
    """The outcome of admission, with the arithmetic that produced it.

    `detail` is written verbatim into the `job_events` audit row. CONVENTIONS §6 asks
    for the reasoning behind a decision to be inspectable, and "rejected" on its own is
    not something anyone can check months later against a thesis table.
    """

    admitted: bool
    reason: RejectionReason | None = None
    detail: str = ""
    #: Only set when admitted. `deadline - duration - margin` (ARCHITECTURE §7).
    latest_safe_start: datetime | None = None
    #: The margin actually applied, kept so the audit row can record it.
    margin: timedelta | None = None

    @property
    def rejected(self) -> bool:
        return not self.admitted


def evaluate_admission(
    spec: JobSpec,
    *,
    now: datetime,
    margin: timedelta,
    scheduler: SchedulerSettings,
) -> AdmissionDecision:
    """Apply the four ordered checks of ARCHITECTURE §5.

    1. The deadline is in the future.
    2. The job could finish if started this instant.
    3. The job fits in the cluster at all.
    4. Otherwise admit, with `latest_safe_start` computed.

    `margin` is supplied rather than computed here so that admission stays pure and the
    forecast lookup — which can fail, and whose failure has its own conservative answer —
    lives at the caller. See `cas.schedule.margin`.
    """
    now = ensure_utc(now, name="now")
    deadline = ensure_utc(spec.deadline, name="deadline")

    if deadline <= now:
        # Checked first and separately from (2) even though (2) also fails here, because
        # the causes are different and so are the fixes: a past deadline is a caller bug,
        # a too-short window is a scheduling constraint.
        return AdmissionDecision(
            admitted=False,
            reason=RejectionReason.DEADLINE_IN_PAST,
            detail=(
                f"deadline {deadline.isoformat()} is not in the future (now {now.isoformat()})"
            ),
        )

    if not spec.is_feasible_at(now):
        shortfall = (now + spec.duration) - deadline
        return AdmissionDecision(
            admitted=False,
            reason=RejectionReason.CANNOT_FINISH_IN_TIME,
            detail=(
                f"a {spec.duration_est_s}s job started now would finish "
                f"{_humanise(shortfall)} after its {deadline.isoformat()} deadline"
            ),
        )

    capacity_failure = _capacity_shortfall(spec, scheduler)
    if capacity_failure is not None:
        # Against *total* cluster capacity, not free capacity. A job larger than the
        # whole cluster can never run however long it waits, so it is rejected rather
        # than queued forever; a job larger than what is free right now is exactly what
        # the scheduler exists to place later.
        return AdmissionDecision(
            admitted=False,
            reason=RejectionReason.EXCEEDS_CLUSTER_CAPACITY,
            detail=capacity_failure,
        )

    return AdmissionDecision(
        admitted=True,
        detail=(
            f"admitted with a {_humanise(margin)} margin; "
            f"latest safe start {(deadline - spec.duration - margin).isoformat()}"
        ),
        latest_safe_start=deadline - spec.duration - margin,
        margin=margin,
    )


def _capacity_shortfall(spec: JobSpec, scheduler: SchedulerSettings) -> str | None:
    """A message naming every dimension the job overflows, or None if it fits.

    Both dimensions are reported together rather than short-circuiting on the first:
    a caller that halves its cores only to be rejected again for memory has been sent
    round the loop for nothing.
    """
    overflows: list[str] = []
    if spec.resources.cpu_cores > scheduler.capacity_cores:
        overflows.append(
            f"{spec.resources.cpu_cores} cores exceeds the cluster's {scheduler.capacity_cores}"
        )
    if spec.resources.mem_gb > scheduler.capacity_mem_gb:
        overflows.append(
            f"{spec.resources.mem_gb} GB exceeds the cluster's {scheduler.capacity_mem_gb} GB"
        )
    if not overflows:
        return None
    return "; ".join(overflows)


def _humanise(delta: timedelta) -> str:
    """A duration a human can read in a rejection message or a log line."""
    seconds = int(abs(delta).total_seconds())
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f"{hours}h" if minutes == 0 else f"{hours}h{minutes}m"
