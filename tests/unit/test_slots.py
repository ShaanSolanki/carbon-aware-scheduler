"""Slot algebra boundary cases (T3.1).

The DoD names four cases, and every expected value here is computed by hand rather than
by running the code and recording what it said. These are the arithmetic the capacity
constraint and the deadline guarantee are both built on: an off-by-one in `occupied_slots`
produces a plan that looks feasible and oversubscribes the cluster, and an off-by-one in
`feasible_slots` produces a missed deadline the optimiser chose deliberately.

Grid used throughout: origin 2026-07-01 12:00 UTC, 1-hour slots, 48 of them. So slot 0 is
[12:00, 13:00), slot 1 is [13:00, 14:00), and the grid ends at 2026-07-03 12:00.
"""

from datetime import UTC, datetime, timedelta

import pytest

from cas.schedule.slots import (
    SLOT_MINUTES,
    SlotGrid,
    align_origin,
    latest_safe_start,
)

ORIGIN = datetime(2026, 7, 1, 12, tzinfo=UTC)


def grid(count: int = 48, slot_minutes: int = SLOT_MINUTES) -> SlotGrid:
    return SlotGrid(origin=ORIGIN, slot_minutes=slot_minutes, count=count)


def at(hour: int, minute: int = 0) -> datetime:
    """A timestamp `hour` hours after the origin."""
    return ORIGIN + timedelta(hours=hour, minutes=minute)


class TestGridGeometry:
    def test_slot_boundaries_are_half_open(self):
        g = grid()

        assert g.slot_start(0) == ORIGIN
        assert g.slot_end(0) == at(1)
        # The end of one slot is the start of the next, shared by neither.
        assert g.slot_start(1) == g.slot_end(0)

    def test_a_timestamp_on_a_boundary_belongs_to_the_later_slot(self):
        """The half-open rule, at the only place it is ambiguous.

        A closed interval would put 13:00 in both slot 0 and slot 1, and a capacity
        constraint would then charge it twice.
        """
        g = grid()

        assert g.slot_index(at(0, 59)) == 0
        assert g.slot_index(at(1)) == 1

    def test_the_grid_end_is_exclusive(self):
        g = grid(count=48)

        assert g.end == datetime(2026, 7, 3, 12, tzinfo=UTC)
        assert g.slot_index(g.end - timedelta(microseconds=1)) == 47
        # Not clamped to 47: outside the horizon is a real condition, and clamping would
        # silently schedule a late job into the last slot.
        assert g.slot_index(g.end) is None

    def test_a_moment_before_the_origin_is_outside(self):
        assert grid().slot_index(ORIGIN - timedelta(seconds=1)) is None

    def test_an_unaligned_origin_is_refused(self):
        """`slot_index` and `slot_start` would disagree about where a slot begins.

        And the disagreement stays invisible until a capacity constraint charges the wrong
        slot, which is far too late to notice it.
        """
        with pytest.raises(ValueError, match="not aligned"):
            SlotGrid(origin=datetime(2026, 7, 1, 12, 30, tzinfo=UTC))

    def test_align_origin_floors_rather_than_rounds(self):
        # Rounding up would put the origin after the tick that created it, leaving a job
        # released at that tick with no feasible slot at all.
        assert align_origin(datetime(2026, 7, 1, 12, 59, tzinfo=UTC)) == ORIGIN
        assert align_origin(datetime(2026, 7, 1, 12, 1, tzinfo=UTC)) == ORIGIN

    def test_an_out_of_range_slot_index_raises(self):
        with pytest.raises(IndexError, match="outside a grid"):
            grid(count=4).slot_start(4)


class TestOccupancy:
    """`occupied_slots` — the arithmetic the capacity constraint depends on."""

    def test_a_job_exactly_filling_a_slot_occupies_one(self):
        # DoD case 1. Exactly 1.0h in a 1h slot: 14:00 to 15:00, so slot 2 only.
        assert grid().occupied_slots(2, duration_h=1.0) == [2]

    def test_a_job_spanning_a_boundary_occupies_two(self):
        """DoD case 2, and the one that matters most.

        A 90-minute job started at 14:00 runs to 15:30 — it is genuinely using the 15:00
        hour. Charging only slot 2 would let two such jobs share one slot's capacity while
        both actually run in the second hour.
        """
        assert grid().occupied_slots(2, duration_h=1.5) == [2, 3]

    def test_a_job_shorter_than_a_slot_still_occupies_one(self):
        # DoD case 3. Twenty minutes is still twenty minutes of that hour's capacity.
        assert grid().occupied_slots(5, duration_h=1.0 / 3.0) == [5]

    def test_a_zero_duration_job_occupies_its_starting_slot(self):
        # An empty list would exempt it from capacity entirely.
        assert grid().occupied_slots(7, duration_h=0.0) == [7]

    def test_a_duration_landing_exactly_on_a_boundary_does_not_spill(self):
        """The floating-point trap this guards.

        `2.0 * 60 / 60` is exactly 2, but `ceil` on a value a hair above 2 — which binary
        floating point readily produces — would claim a third slot the job never touches
        and reject feasible plans.
        """
        assert grid().occupied_slots(0, duration_h=2.0) == [0, 1]
        assert grid().occupied_slots(0, duration_h=3.0) == [0, 1, 2]

    def test_occupancy_is_clipped_at_the_horizon(self):
        # A job starting in the last slot cannot occupy slots that do not exist.
        assert grid(count=4).occupied_slots(3, duration_h=5.0) == [3]

    def test_a_negative_duration_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            grid().occupied_slots(0, duration_h=-1.0)


class TestFeasibleSlots:
    def test_a_deadline_exactly_at_a_slot_edge_keeps_that_slot(self):
        """DoD case 4, and the boundary the deadline guarantee turns on.

        Release 12:00, deadline 15:00, duration 1h. Slot 2 starts at 14:00 and finishes at
        15:00 — exactly on the deadline, which is the moment by which the job must be
        *done*, so it is allowed. Excluding it would discard a legitimately feasible slot
        and needlessly tighten every schedule.
        """
        feasible = grid().feasible_slots(release=ORIGIN, deadline=at(3), duration_h=1.0)

        assert feasible == [0, 1, 2]

    def test_a_deadline_one_second_earlier_drops_that_slot(self):
        # The other side of the same boundary: finishing at 15:00:01 misses a 15:00:00
        # deadline, so slot 2 is genuinely infeasible.
        feasible = grid().feasible_slots(
            release=ORIGIN, deadline=at(3) - timedelta(seconds=1), duration_h=1.0
        )

        assert feasible == [0, 1]

    def test_slots_before_release_are_excluded(self):
        # A job cannot run before it exists.
        feasible = grid().feasible_slots(release=at(2), deadline=at(6), duration_h=1.0)

        assert feasible == [2, 3, 4, 5]

    def test_a_release_mid_slot_excludes_that_slot(self):
        """Released at 14:30, so slot 2 (14:00) has already started.

        Allowing it would schedule the job before it was submitted — and the plan would
        look entirely ordinary.
        """
        feasible = grid().feasible_slots(release=at(2, 30), deadline=at(6), duration_h=1.0)

        assert feasible[0] == 3

    def test_a_long_job_against_a_tight_deadline_has_no_feasible_slot(self):
        # 5 hours of work with 4 hours of window. Empty is the correct answer, and T3.2
        # rejects such a job at admission rather than queueing it.
        assert grid().feasible_slots(release=ORIGIN, deadline=at(4), duration_h=5.0) == []

    def test_a_job_that_exactly_fits_its_window_has_exactly_one_slot(self):
        feasible = grid().feasible_slots(release=ORIGIN, deadline=at(4), duration_h=4.0)

        assert feasible == [0]

    def test_the_horizon_bounds_the_feasible_set(self):
        # A deadline beyond the horizon does not invent slots.
        feasible = grid(count=4).feasible_slots(release=ORIGIN, deadline=at(100), duration_h=1.0)

        assert feasible == [0, 1, 2, 3]

    def test_a_zero_duration_job_is_feasible_wherever_it_is_released(self):
        feasible = grid(count=4).feasible_slots(release=at(1), deadline=at(3), duration_h=0.0)

        assert feasible == [1, 2, 3]


class TestLatestSafeStart:
    """ARCHITECTURE §7's subtraction, shared by the solver and the guard.

    One implementation on purpose: two would eventually disagree, and the disagreement
    would surface as a missed deadline.
    """

    def test_it_subtracts_duration_and_margin(self):
        # Deadline 18:00, 2h of work, 30m margin → must start by 15:30.
        result = latest_safe_start(deadline=at(6), duration_h=2.0, margin=timedelta(minutes=30))

        assert result == at(3, 30)

    def test_a_zero_margin_is_allowed(self):
        # Legitimate: MIN_MARGIN is configurable, and a caller may want the raw bound.
        assert latest_safe_start(deadline=at(6), duration_h=2.0, margin=timedelta(0)) == at(4)

    def test_the_result_can_precede_now_and_that_is_the_point(self):
        """A job admitted with barely enough slack has a bound already in the past.

        That is not an error — it is precisely the condition the guard scans for, and
        clamping it to "now" would erase the signal that the job is already overdue.
        """
        result = latest_safe_start(deadline=at(1), duration_h=2.0, margin=timedelta(hours=1))

        assert result < ORIGIN

    def test_a_negative_margin_is_refused(self):
        # It would move the bound *later* than the deadline allows, which is the one
        # direction that silently breaks the guarantee.
        with pytest.raises(ValueError, match="margin cannot be negative"):
            latest_safe_start(deadline=at(6), duration_h=1.0, margin=timedelta(minutes=-30))

    def test_naive_datetimes_are_refused(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            latest_safe_start(
                deadline=datetime(2026, 7, 1, 18),  # noqa: DTZ001 — the point
                duration_h=1.0,
                margin=timedelta(0),
            )


class TestThirtyMinuteGrid:
    """The grid is configurable, and the emissions integral works at 30 minutes.

    Worth one test that the algebra is not silently hard-coded to hourly, since
    `scheduler.slot_minutes` is a documented knob.
    """

    def test_half_hour_slots_double_the_occupancy_of_an_hour_long_job(self):
        g = grid(count=96, slot_minutes=30)

        assert g.occupied_slots(0, duration_h=1.0) == [0, 1]
        assert g.slot_end(0) == ORIGIN + timedelta(minutes=30)
