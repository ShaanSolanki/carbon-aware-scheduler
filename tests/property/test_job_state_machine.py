"""Job state machine invariants, as properties (T0.5 DoD).

Random transition sequences, not hand-picked examples. What is being established:

1. **No illegal transition is reachable.** Every transition the machine accepted
   was in `ALLOWED_TRANSITIONS`, and every one it refused was not.
2. **Every accepted transition produced exactly one event.** The audit trail
   cannot drift from the state — that trail is the evidence behind the
   zero-violation claim (D-011).
3. **A refused transition does not half-apply.** No partial mutation.
4. **Terminal states absorb.** Nothing escapes COMPLETED, REJECTED or FAILED.
"""

from datetime import UTC, datetime, timedelta

from hypothesis import given
from hypothesis import strategies as st

from cas.core.errors import IllegalTransitionError
from cas.core.models import Job, JobSpec, ResourceEstimate
from cas.core.states import ALLOWED_TRANSITIONS, TERMINAL_STATES, JobState

T0 = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)

states = st.sampled_from(list(JobState))


def _fresh_job() -> Job:
    return Job(
        spec=JobSpec(
            deadline=T0 + timedelta(hours=9),
            duration_est_s=3600,
            resources=ResourceEstimate(cpu_cores=2, mem_gb=4),
        ),
        submitted_at=T0,
    )


@given(attempts=st.lists(states, min_size=1, max_size=40))
def test_no_illegal_transition_is_reachable(attempts: list[JobState]) -> None:
    job = _fresh_job()
    accepted = 0

    for target in attempts:
        before = job.state
        try:
            event = job.transition_to(target)
        except IllegalTransitionError:
            # Refused: the edge really was illegal, and nothing changed.
            assert target not in ALLOWED_TRANSITIONS[before]
            assert job.state is before
            continue

        # Accepted: the edge really was legal, and the event describes it exactly.
        accepted += 1
        assert target in ALLOWED_TRANSITIONS[before]
        assert job.state is target
        assert event.from_state is before
        assert event.to_state is target
        assert event.event == target.value

    assert len(job.events) == accepted, "event count diverged from accepted transitions"


@given(attempts=st.lists(states, min_size=1, max_size=40))
def test_event_chain_is_contiguous(attempts: list[JobState]) -> None:
    """The recorded history must read as one unbroken path from SUBMITTED."""
    job = _fresh_job()
    for target in attempts:
        try:
            job.transition_to(target)
        except IllegalTransitionError:
            continue

    if not job.events:
        return

    assert job.events[0].from_state is JobState.SUBMITTED
    for earlier, later in zip(job.events, job.events[1:], strict=False):
        assert earlier.to_state is later.from_state
    assert job.events[-1].to_state is job.state


@given(attempts=st.lists(states, min_size=1, max_size=20))
def test_terminal_states_absorb(attempts: list[JobState]) -> None:
    job = _fresh_job()
    for target in attempts:
        was_terminal = job.state in TERMINAL_STATES
        try:
            job.transition_to(target)
        except IllegalTransitionError:
            continue
        assert not was_terminal, f"escaped terminal state via {target.value}"


@given(attempts=st.lists(states, min_size=1, max_size=40))
def test_timestamps_stay_consistent_with_state(attempts: list[JobState]) -> None:
    """Denormalised timestamps must never contradict the state they describe."""
    job = _fresh_job()
    for target in attempts:
        try:
            job.transition_to(target)
        except IllegalTransitionError:
            continue

    # DISPATCHED is on the path to every RUNNING/COMPLETED job, so any job that
    # got that far carries a dispatch time.
    if job.state in {JobState.DISPATCHED, JobState.RUNNING, JobState.COMPLETED}:
        assert job.dispatched_at is not None
    if job.state is JobState.COMPLETED:
        assert job.completed_at is not None
        assert job.dispatched_at is not None
        assert job.completed_at >= job.dispatched_at
    # Never dispatched means never completed.
    if job.dispatched_at is None:
        assert job.completed_at is None


@given(
    attempts=st.lists(states, min_size=1, max_size=40),
    slot=st.datetimes(
        # Hypothesis localises naive bounds itself when `timezones` is given.
        min_value=datetime(2026, 1, 1),  # noqa: DTZ001
        max_value=datetime(2027, 1, 1),  # noqa: DTZ001
        timezones=st.just(UTC),
    ),
)
def test_returning_to_the_queue_always_clears_the_plan(
    attempts: list[JobState], slot: datetime
) -> None:
    """A job in QUEUED must never carry a stale slot.

    Rolling re-optimisation returns jobs to the queue. If a previous assignment
    survived, the next solve would reason about a window the job no longer holds.
    """
    job = _fresh_job()
    for target in attempts:
        try:
            job.transition_to(target)
        except IllegalTransitionError:
            continue
        # Simulate the solver assigning a slot whenever the job is schedulable.
        if job.state is JobState.SCHEDULED:
            job.assigned_slot = slot
            job.assigned_region = "UK"

        if job.state is JobState.QUEUED:
            assert job.assigned_slot is None
            assert job.assigned_region is None
