"""Time and interval algebra. **Every datetime in this codebase goes through here.**

Two conventions, held without exception (ARCHITECTURE §4):

1. **All timestamps are UTC and timezone-aware.** A naive datetime is a bug, not
   a value to be interpreted, so `assert_aware` raises rather than assuming.
   Working only in UTC also means no DST arithmetic anywhere — a scheduler that
   reasons about "the next 48 hours" across a DST boundary in local time has a
   whole class of bugs this convention deletes.
2. **All intervals are half-open `[start, end)`.** Emissions are computed by
   integrating intensity over execution intervals; with closed intervals a job
   ending exactly when a settlement period ends would be counted in both
   periods, silently inflating every reported figure.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import NamedTuple

_SECONDS_PER_HOUR = 3600.0


def utcnow() -> datetime:
    """Current time, UTC and timezone-aware.

    The single source of "now" in the system, so that tests can freeze it in one
    place and no code is tempted to reach for `datetime.now()`.
    """
    return datetime.now(UTC)


def assert_aware(dt: datetime, *, name: str = "datetime") -> datetime:
    """Return `dt` unchanged, raising if it is naive.

    Deliberately *not* a coercion. Guessing that a naive datetime meant UTC is
    how a silent off-by-hours bug gets into an emissions figure; the caller must
    say what it meant.
    """
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError(
            f"{name} is timezone-naive ({dt.isoformat()}); "
            "all timestamps must be timezone-aware UTC (ARCHITECTURE §4)"
        )
    return dt


def ensure_utc(dt: datetime, *, name: str = "datetime") -> datetime:
    """Convert an aware datetime to UTC. Raises on a naive input."""
    return assert_aware(dt, name=name).astimezone(UTC)


def floor_to_minutes(dt: datetime, minutes: int) -> datetime:
    """Round `dt` down to the nearest `minutes` boundary of its UTC day."""
    _require_positive(minutes, "minutes")
    dt = ensure_utc(dt)
    day_start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed_min = (dt - day_start) // timedelta(minutes=1)
    return day_start + timedelta(minutes=(elapsed_min // minutes) * minutes)


def ceil_to_minutes(dt: datetime, minutes: int) -> datetime:
    """Round `dt` up to the nearest `minutes` boundary. Already-aligned input is unchanged."""
    floored = floor_to_minutes(dt, minutes)
    if floored == ensure_utc(dt):
        return floored
    return floored + timedelta(minutes=minutes)


class Slot(NamedTuple):
    """A half-open time interval `[start, end)`, always UTC.

    Used both as a solver slot (hourly) and as an emissions integration
    sub-interval (30-minute, matching the native data granularity).
    """

    start: datetime
    end: datetime

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    @property
    def hours(self) -> float:
        return self.duration.total_seconds() / _SECONDS_PER_HOUR

    def contains(self, instant: datetime) -> bool:
        """Half-open containment: `start <= instant < end`."""
        instant = ensure_utc(instant, name="instant")
        return self.start <= instant < self.end

    def overlap(self, other: Slot) -> timedelta:
        """Length of the intersection with `other`; zero when they do not overlap.

        Adjacent intervals — one ending exactly where the next begins — overlap
        by zero. That is the whole point of the half-open convention.
        """
        latest_start = max(self.start, other.start)
        earliest_end = min(self.end, other.end)
        return max(earliest_end - latest_start, timedelta(0))

    def overlap_hours(self, other: Slot) -> float:
        return self.overlap(other).total_seconds() / _SECONDS_PER_HOUR


def to_slots(start: datetime, end: datetime, slot_minutes: int) -> list[Slot]:
    """Partition `[start, end)` into contiguous half-open slots.

    Slots tile the range exactly: each slot's `end` is the next slot's `start`,
    the first begins at `start` and the last ends at `end`. When the range is
    not a whole multiple of `slot_minutes`, **the final slot is short** rather
    than overshooting `end`.

    Truncating instead of overshooting is deliberate: an overshooting final slot
    would integrate emissions over time the job did not occupy. A short final
    slot is handled correctly everywhere because every consumer weights by
    `Slot.hours` rather than assuming a fixed width.

    Returns an empty list when `start == end`.
    """
    _require_positive(slot_minutes, "slot_minutes")
    start = ensure_utc(start, name="start")
    end = ensure_utc(end, name="end")
    if end < start:
        raise ValueError(f"end ({end.isoformat()}) precedes start ({start.isoformat()})")

    width = timedelta(minutes=slot_minutes)
    slots: list[Slot] = []
    cursor = start
    while cursor < end:
        slots.append(Slot(cursor, min(cursor + width, end)))
        cursor += width
    return slots


def _require_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
