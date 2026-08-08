"""Interval algebra (T0.2).

The half-open `[start, end)` convention and the UTC-only rule are the two things
that stop emissions from being double-counted at period boundaries, so they are
tested as invariants rather than by example alone.
"""

from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cas.core.timeutil import (
    Slot,
    assert_aware,
    ceil_to_minutes,
    ensure_utc,
    floor_to_minutes,
    to_slots,
    utcnow,
)

T0 = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)


class TestAwareness:
    def test_utcnow_is_aware_and_utc(self):
        now = utcnow()
        assert now.tzinfo is not None
        assert now.utcoffset() == timedelta(0)

    def test_assert_aware_returns_aware_input_unchanged(self):
        assert assert_aware(T0) is T0

    def test_assert_aware_rejects_naive(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            assert_aware(datetime(2026, 3, 15, 10, 0))  # noqa: DTZ001 — that is the point

    def test_assert_aware_names_the_offending_field(self):
        with pytest.raises(ValueError, match="deadline is timezone-naive"):
            assert_aware(datetime(2026, 3, 15, 10, 0), name="deadline")  # noqa: DTZ001

    def test_ensure_utc_converts_other_offsets(self):
        ist = timezone(timedelta(hours=5, minutes=30))
        converted = ensure_utc(datetime(2026, 3, 15, 15, 30, tzinfo=ist))
        assert converted == T0
        assert converted.utcoffset() == timedelta(0)

    def test_ensure_utc_rejects_naive(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            ensure_utc(datetime(2026, 3, 15, 10, 0))  # noqa: DTZ001


class TestRounding:
    @pytest.mark.parametrize(
        ("minute", "width", "expected_minute"),
        [(0, 30, 0), (29, 30, 0), (30, 30, 30), (59, 30, 30), (45, 60, 0), (17, 15, 15)],
    )
    def test_floor(self, minute, width, expected_minute):
        got = floor_to_minutes(T0.replace(minute=minute), width)
        assert got.minute == expected_minute
        assert got.second == 0 and got.microsecond == 0

    def test_ceil_leaves_aligned_input_alone(self):
        assert ceil_to_minutes(T0, 30) == T0

    def test_ceil_advances_unaligned_input(self):
        assert ceil_to_minutes(T0.replace(minute=1), 30) == T0.replace(minute=30)

    def test_rounding_rejects_non_positive_width(self):
        with pytest.raises(ValueError, match="must be positive"):
            floor_to_minutes(T0, 0)


class TestSlot:
    def test_containment_is_half_open(self):
        slot = Slot(T0, T0 + timedelta(hours=1))
        assert slot.contains(T0)
        assert slot.contains(T0 + timedelta(minutes=59))
        # The end instant belongs to the NEXT slot, never this one.
        assert not slot.contains(slot.end)

    def test_adjacent_slots_do_not_overlap(self):
        first = Slot(T0, T0 + timedelta(hours=1))
        second = Slot(first.end, first.end + timedelta(hours=1))
        assert first.overlap(second) == timedelta(0)

    def test_partial_overlap_is_the_intersection(self):
        first = Slot(T0, T0 + timedelta(hours=2))
        second = Slot(T0 + timedelta(hours=1), T0 + timedelta(hours=3))
        assert first.overlap(second) == timedelta(hours=1)
        assert first.overlap_hours(second) == pytest.approx(1.0)

    def test_disjoint_slots_overlap_by_zero_not_a_negative(self):
        first = Slot(T0, T0 + timedelta(hours=1))
        far = Slot(T0 + timedelta(hours=5), T0 + timedelta(hours=6))
        assert first.overlap(far) == timedelta(0)

    def test_hours_reports_fractional_width(self):
        assert Slot(T0, T0 + timedelta(minutes=30)).hours == pytest.approx(0.5)


class TestToSlots:
    def test_exact_multiple_tiles_evenly(self):
        slots = to_slots(T0, T0 + timedelta(hours=3), 60)
        assert len(slots) == 3
        assert all(s.duration == timedelta(hours=1) for s in slots)

    def test_final_slot_is_truncated_not_overshot(self):
        # 90 minutes into 60-minute slots: the tail must be 30 minutes, and must
        # not extend past `end`, or emissions get integrated over time the job
        # never occupied.
        slots = to_slots(T0, T0 + timedelta(minutes=90), 60)
        assert [s.duration for s in slots] == [timedelta(hours=1), timedelta(minutes=30)]
        assert slots[-1].end == T0 + timedelta(minutes=90)

    def test_empty_range_yields_no_slots(self):
        assert to_slots(T0, T0, 60) == []

    def test_reversed_range_is_an_error(self):
        with pytest.raises(ValueError, match="precedes start"):
            to_slots(T0, T0 - timedelta(hours=1), 60)

    def test_naive_bounds_are_rejected(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            to_slots(datetime(2026, 3, 15, 10, 0), T0 + timedelta(hours=1), 60)  # noqa: DTZ001

    def test_storage_granularity_maps_to_solver_granularity(self):
        # ARCHITECTURE §4: storage is 30-minute, solver slots are hourly.
        hour = Slot(T0, T0 + timedelta(hours=1))
        halves = to_slots(hour.start, hour.end, 30)
        assert len(halves) == 2
        assert sum((h.overlap(hour) for h in halves), timedelta(0)) == timedelta(hours=1)


@given(
    start=st.datetimes(
        # Hypothesis requires NAIVE bounds when `timezones` is supplied — it
        # localises them itself. The generated values are all UTC-aware.
        min_value=datetime(2020, 1, 1),  # noqa: DTZ001
        max_value=datetime(2030, 1, 1),  # noqa: DTZ001
        timezones=st.just(UTC),
    ),
    # One day, not seven. At `width=1` a seven-day range builds 10,080 slots per example,
    # and on a loaded machine Hypothesis' `too_slow` health check trips — it did, during
    # Phase 4, while a kind cluster was running alongside the suite.
    #
    # Shortened rather than suppressed, because the extra six days bought no coverage. The
    # interesting cases here are ranges that are *not* a whole multiple of the width, and
    # a single day exercises every one of those exactly as well. Suppressing the health
    # check would have kept a test that is seven times slower than it needs to be and
    # silenced the warning that said so.
    minutes=st.integers(min_value=0, max_value=60 * 24),
    width=st.integers(min_value=1, max_value=180),
)
def test_slots_tile_the_range_exactly(start, minutes, width):
    """Property: slots partition `[start, end)` with no gap, no overlap, no spill.

    This is the invariant every emissions integral depends on. Stated as a
    property because the interesting cases are the awkward ones — ranges that
    are not multiples of the slot width, zero-length ranges, odd widths.
    """
    end = start + timedelta(minutes=minutes)
    slots = to_slots(start, end, width)

    if start == end:
        assert slots == []
        return

    assert slots[0].start == start
    assert slots[-1].end == end
    # Contiguous: each slot ends exactly where the next begins.
    for earlier, later in pairwise(slots):
        assert earlier.end == later.start
    # Total covered time equals the range, so nothing is counted twice or lost.
    assert sum((s.duration for s in slots), timedelta(0)) == end - start
    assert all(s.duration > timedelta(0) for s in slots)
