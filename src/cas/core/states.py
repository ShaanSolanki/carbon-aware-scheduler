"""Job state machine (ARCHITECTURE §5).

The transition graph is data, declared once here, and it is enforced in code
rather than left as a convention. That matters because `job_events` is the audit
trail behind the zero-violation claim: a history containing an impossible
transition would discredit the whole evidence trail, so impossible transitions
must be unrepresentable rather than merely unexpected.

```
SUBMITTED ──> QUEUED ──> SCHEDULED ──> DISPATCHED ──> RUNNING ──> COMPLETED
    │            │  ^          │
    │            │  └──────────┘        (re-optimisation returns a job to the queue)
    │            └────────────────────> DISPATCHED   (Safety Guard forced dispatch)
    └──> REJECTED                                    (infeasible at admission)

any non-terminal state ──> FAILED
```
"""

from __future__ import annotations

from enum import StrEnum


class JobState(StrEnum):
    """Lifecycle of a job. Values match the Postgres `job_state` enum labels."""

    SUBMITTED = "SUBMITTED"
    QUEUED = "QUEUED"
    SCHEDULED = "SCHEDULED"
    DISPATCHED = "DISPATCHED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


#: States from which nothing further can happen.
TERMINAL_STATES: frozenset[JobState] = frozenset(
    {JobState.COMPLETED, JobState.REJECTED, JobState.FAILED}
)

#: States in which a job is still the scheduler's responsibility, and therefore
#: still the Safety Guard's responsibility. The guard's DB invariant check
#: (ARCHITECTURE §7) scans exactly these.
LIVE_STATES: frozenset[JobState] = frozenset({JobState.QUEUED, JobState.SCHEDULED})

ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.SUBMITTED: frozenset(
        {
            JobState.QUEUED,
            # Admission found the job infeasible — rejected, never queued, so it
            # cannot pollute the violation metric (ARCHITECTURE §5).
            JobState.REJECTED,
            JobState.FAILED,
        }
    ),
    JobState.QUEUED: frozenset(
        {
            JobState.SCHEDULED,
            # The Safety Guard force-dispatches straight from QUEUED, bypassing
            # the optimiser entirely. This edge is what makes the deadline
            # guarantee independent of the solver (ARCHITECTURE §7) — removing it
            # would break the guarantee, not just the tests.
            JobState.DISPATCHED,
            JobState.FAILED,
        }
    ),
    JobState.SCHEDULED: frozenset(
        {
            JobState.DISPATCHED,
            # Rolling re-optimisation can invalidate a plan (a better window
            # appeared, capacity changed, the forecast moved). The job returns to
            # the queue rather than being stuck with a stale slot.
            JobState.QUEUED,
            JobState.FAILED,
        }
    ),
    JobState.DISPATCHED: frozenset({JobState.RUNNING, JobState.FAILED}),
    JobState.RUNNING: frozenset({JobState.COMPLETED, JobState.FAILED}),
    JobState.COMPLETED: frozenset(),
    JobState.REJECTED: frozenset(),
    JobState.FAILED: frozenset(),
}


def is_allowed(current: JobState, new: JobState) -> bool:
    """Whether `current -> new` is a legal edge."""
    return new in ALLOWED_TRANSITIONS[current]


def is_terminal(state: JobState) -> bool:
    return state in TERMINAL_STATES
