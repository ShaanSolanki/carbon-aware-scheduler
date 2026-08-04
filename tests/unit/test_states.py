"""The transition table itself (T0.5).

Guard-rail tests. Several of these exist to make a *silent weakening* of the
deadline guarantee fail loudly — the forced-dispatch edge in particular is easy to
delete while refactoring and its absence would not obviously break anything else.
"""

import pytest

from cas.core.states import (
    ALLOWED_TRANSITIONS,
    LIVE_STATES,
    TERMINAL_STATES,
    JobState,
    is_allowed,
    is_terminal,
)


class TestTableShape:
    def test_every_state_has_an_entry(self):
        assert set(ALLOWED_TRANSITIONS) == set(JobState)

    def test_terminal_states_have_no_outgoing_edges(self):
        for state in TERMINAL_STATES:
            assert ALLOWED_TRANSITIONS[state] == frozenset()

    def test_no_state_transitions_to_itself(self):
        # Re-planning changes assigned_slot, not state. A self-loop would put a
        # meaningless row in the audit trail on every re-solve.
        for state, targets in ALLOWED_TRANSITIONS.items():
            assert state not in targets

    def test_nothing_re_enters_submission(self):
        # SUBMITTED is the entry point only; a job cannot be un-admitted.
        for targets in ALLOWED_TRANSITIONS.values():
            assert JobState.SUBMITTED not in targets

    @pytest.mark.parametrize("state", [s for s in JobState if s not in TERMINAL_STATES])
    def test_failure_is_reachable_from_every_live_state(self, state: JobState):
        # Anything that has not finished must be able to fail; otherwise a fault
        # would leave a job stuck in a non-terminal state forever.
        assert JobState.FAILED in ALLOWED_TRANSITIONS[state]

    def test_every_non_terminal_state_can_make_progress(self):
        for state in JobState:
            if state in TERMINAL_STATES:
                continue
            # More than just FAILED — there is a forward path.
            assert ALLOWED_TRANSITIONS[state] - {JobState.FAILED}


class TestGuaranteeCriticalEdges:
    def test_guard_can_force_dispatch_straight_from_the_queue(self):
        """ARCHITECTURE §7. Deleting this edge breaks the deadline guarantee.

        The Safety Guard dispatches without consulting the optimiser. If a job
        had to pass through SCHEDULED first, forced dispatch would depend on the
        solver having run — which is exactly the coupling the guard exists to
        remove.
        """
        assert is_allowed(JobState.QUEUED, JobState.DISPATCHED)

    def test_a_stale_plan_can_be_returned_to_the_queue(self):
        # Rolling re-optimisation needs this (ARCHITECTURE §6).
        assert is_allowed(JobState.SCHEDULED, JobState.QUEUED)

    def test_admission_can_reject_before_queueing(self):
        # An infeasible job must never enter the queue, or it would pollute the
        # violation metric (ARCHITECTURE §5).
        assert is_allowed(JobState.SUBMITTED, JobState.REJECTED)
        assert not is_allowed(JobState.QUEUED, JobState.REJECTED)

    def test_completion_requires_having_run(self):
        assert not is_allowed(JobState.DISPATCHED, JobState.COMPLETED)
        assert is_allowed(JobState.RUNNING, JobState.COMPLETED)


class TestHelpers:
    def test_live_states_are_exactly_the_guards_responsibility(self):
        # The guard's DB invariant check scans these (ARCHITECTURE §7).
        assert frozenset({JobState.QUEUED, JobState.SCHEDULED}) == LIVE_STATES

    def test_live_and_terminal_are_disjoint(self):
        assert not LIVE_STATES & TERMINAL_STATES

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            (JobState.COMPLETED, True),
            (JobState.REJECTED, True),
            (JobState.FAILED, True),
            (JobState.QUEUED, False),
            (JobState.RUNNING, False),
        ],
    )
    def test_is_terminal(self, state: JobState, expected: bool):
        assert is_terminal(state) is expected

    def test_enum_values_match_the_database_labels(self):
        # core.tables maps this enum onto the Postgres job_state type by value.
        assert all(state.value == state.name for state in JobState)
