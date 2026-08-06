"""Solver slot algebra (T3.1, ARCHITECTURE §4 and §6).

The solver reasons in **1-hour slots** while storage and the emissions integral work in
30-minute periods. Two granularities on purpose: the grid publishes half-hourly, so
emissions must be integrated at that resolution to be accurate, but a 48-hour horizon at
half-hourly resolution doubles the solver's variable count for a placement precision no
scheduler needs. A job does not care whether it starts at 14:00 or 14:30 nearly as much as
whether it starts at 14:00 or 03:00.

**Every interval here is half-open, `[start, end)`, and every timestamp is UTC.** Both
rules exist because their violations are silent: a closed interval double-counts its
boundary period, and a naive local timestamp shifts a whole schedule by an hour twice a
year without anything looking broken.

The one thing worth reading carefully is `occupied_slots`. A job that starts in a slot and
runs for longer than one slot occupies *several*, and the capacity constraint has to charge
every one of them. Getting that wrong produces a plan that looks feasible and oversubscribes
the cluster — which is exactly the bug a capacity constraint exists to prevent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from cas.core.timeutil import ensure_utc

#: Solver slot width. `scheduler.slot_minutes` in config; this is the default and the
#: value every hand-computed test below assumes.
SLOT_MINUTES = 60


@dataclass(frozen=True)
class SlotGrid:
    """A slot grid anchored at `origin`.

    Anchored explicitly rather than at the Unix epoch so a tick's slot numbering is
    reproducible and readable in a log: slot 0 is the tick's own hour, not an eight-digit
    number nobody can interpret.
    """

    origin: datetime
    slot_minutes: int = SLOT_MINUTES
    count: int = 48

    def __post_init__(self) -> None:
        if self.slot_minutes < 1:
            raise ValueError(f"slot_minutes must be positive, got {self.slot_minutes}")
        if self.count < 1:
            raise ValueError(f"a grid needs at least one slot, got {self.count}")
        aligned = ensure_utc(self.origin, name="origin")
        if (aligned.minute % self.slot_minutes) or aligned.second or aligned.microsecond:
            # An unaligned origin makes `slot_index` and `slot_start` disagree about where
            # a slot begins, and the disagreement is invisible until a capacity constraint
            # charges the wrong slot.
            raise ValueError(
                f"origin {aligned.isoformat()} is not aligned to a {self.slot_minutes}-minute "
                "boundary; floor it with `align_origin` first"
            )
        object.__setattr__(self, "origin", aligned)

    @property
    def width(self) -> timedelta:
        return timedelta(minutes=self.slot_minutes)

    @property
    def end(self) -> datetime:
        """Exclusive end of the grid."""
        return self.origin + self.count * self.width

    def slot_start(self, index: int) -> datetime:
        """Inclusive start of slot `index`."""
        if not 0 <= index < self.count:
            raise IndexError(f"slot {index} is outside a grid of {self.count} slots")
        return self.origin + index * self.width

    def slot_end(self, index: int) -> datetime:
        """**Exclusive** end of slot `index`."""
        return self.slot_start(index) + self.width

    def slot_index(self, moment: datetime) -> int | None:
        """The slot containing `moment`, or None if it falls outside the grid.

        None rather than a clamped index: a timestamp outside the horizon is a real
        condition — a job released after the horizon ends, say — and clamping it would
        silently schedule that job into the last slot.
        """
        moment = ensure_utc(moment, name="moment")
        if moment < self.origin or moment >= self.end:
            return None
        return int((moment - self.origin) // self.width)

    def slots(self) -> range:
        return range(self.count)

    def occupied_slots(self, start_index: int, duration_h: float) -> list[int]:
        """Every slot a job started at `start_index` occupies.

        `ceil` on purpose: a 90-minute job started at 14:00 runs to 15:30 and therefore
        occupies the 14:00 **and** 15:00 slots. Charging only the first would let two such
        jobs share a single slot's capacity while both actually run in the second hour —
        a plan that looks feasible and oversubscribes the cluster.

        A zero-duration job still occupies its starting slot: it has to be somewhere, and
        an empty list would exempt it from capacity entirely.
        """
        if duration_h < 0:
            raise ValueError(f"duration_h cannot be negative, got {duration_h}")
        slots_needed = max(1, math.ceil(duration_h * 60.0 / self.slot_minutes - 1e-9))
        return [
            index for index in range(start_index, start_index + slots_needed) if index < self.count
        ]

    def feasible_slots(
        self, *, release: datetime, deadline: datetime, duration_h: float
    ) -> list[int]:
        """Slots where a job can start and still finish before its deadline.

        Two conditions, and the second is the one that matters:

        * the slot starts at or after `release` — a job cannot run before it exists;
        * `slot_start + duration <= deadline` — finishing exactly *at* the deadline is
          allowed, because the deadline is the moment by which the job must be done.

        **This pruning is why the solver is fast.** T3.3 creates a variable per
        `(job, feasible slot)` pair, and creating them for infeasible slots is the single
        biggest waste in a naive formulation. It is also a correctness boundary: a slot
        that survives this filter is one the solver may legitimately choose, so a bug that
        lets an infeasible slot through becomes a missed deadline the optimiser chose
        deliberately.
        """
        release = ensure_utc(release, name="release")
        deadline = ensure_utc(deadline, name="deadline")
        if duration_h < 0:
            raise ValueError(f"duration_h cannot be negative, got {duration_h}")

        runtime = timedelta(hours=duration_h)
        feasible: list[int] = []
        for index in self.slots():
            start = self.slot_start(index)
            if start < release:
                continue
            if start + runtime > deadline:
                # Slots only get later, so nothing after this one can fit either.
                break
            feasible.append(index)
        return feasible


def align_origin(moment: datetime, slot_minutes: int = SLOT_MINUTES) -> datetime:
    """Floor `moment` to a slot boundary.

    Floors rather than rounds: rounding up would produce an origin *after* the tick that
    created it, and a job released at the tick would have no feasible slot at all.
    """
    moment = ensure_utc(moment, name="moment")
    return moment.replace(
        minute=(moment.minute // slot_minutes) * slot_minutes, second=0, microsecond=0
    )


def latest_safe_start(*, deadline: datetime, duration_h: float, margin: timedelta) -> datetime:
    """`deadline - duration - margin` (ARCHITECTURE §7).

    The instant after which the Deadline Safety Guard must dispatch regardless of carbon.
    Lives here rather than in the guard because the solver needs the same value to prune,
    and two implementations of this subtraction would eventually disagree — with the
    disagreement showing up as a missed deadline.
    """
    deadline = ensure_utc(deadline, name="deadline")
    if duration_h < 0:
        raise ValueError(f"duration_h cannot be negative, got {duration_h}")
    if margin < timedelta(0):
        raise ValueError(f"margin cannot be negative, got {margin}")
    return deadline - timedelta(hours=duration_h) - margin
