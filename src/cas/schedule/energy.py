"""Energy and emissions model (T3.1, ARCHITECTURE §8).

Every number this module produces is an **estimate**, and the thesis has to say so.
Energy is derived from *allocated* resources, not measured at the wall — there is no
power meter in this system — so each coefficient is a stated assumption carrying a
sensitivity analysis (T6.5, RESULTS-CONTRACT §4). Presenting these as measurements would
be the single easiest way to make the whole results chapter indefensible.

    power_w    = cores * W_PER_CORE + mem_gb * W_PER_GB + BASE_W
    energy_kwh = power_w * runtime_h / 1000 * PUE

**Emissions are integrated, not multiplied by an average.** A job running from 17:00 to
21:00 spans the UK evening peak and then its decline; multiplying its total energy by the
mean intensity over that window is a different — and smaller — number than summing each
half hour against what the grid actually did. The whole claim of the project is that
*when* you run matters, so the arithmetic has to be sensitive to when.

**The counterfactual uses OBSERVED intensity, never forecast.** ARCHITECTURE §8 is
explicit and the reason is falsifiability: a saving computed against what we *predicted*
would have happened cannot be checked by anyone, including us. Against what was observed,
it can.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from cas.core.errors import DataQualityError
from cas.core.logging import get_logger
from cas.core.models import ResourceEstimate
from cas.core.settings import EnergySettings
from cas.core.timeutil import ensure_utc

log = get_logger(__name__)

#: Granularity the emissions integral walks. Matches storage (ARCHITECTURE §4), so every
#: slice lands inside exactly one observed period and nothing has to be interpolated.
INTEGRATION_MINUTES = 30

_WATTS_PER_KW = 1000.0
_MINUTES_PER_HOUR = 60.0


def estimate_power_w(resources: ResourceEstimate, energy: EnergySettings) -> float:
    """Power draw for an allocation, in watts.

    Linear in cores and memory with a fixed base. A real machine is not linear — it has
    idle floors, turbo, and thermal behaviour — and this model is chosen because its
    three coefficients can each be *stated and varied* in a sensitivity analysis. A
    higher-fidelity model with unmeasurable parameters would look more precise and be
    less defensible.
    """
    return (
        resources.cpu_cores * energy.w_per_core + resources.mem_gb * energy.w_per_gb + energy.base_w
    )


def estimate_energy_kwh(
    resources: ResourceEstimate, duration_h: float, energy: EnergySettings
) -> float:
    """Energy for a run of `duration_h` hours, in kWh, including PUE.

    PUE multiplies the whole figure because datacentre overhead — cooling, conversion
    losses — scales with the energy drawn. It is applied here rather than at reporting
    time so that no caller can forget it and quietly understate a footprint.
    """
    if duration_h < 0:
        raise ValueError(f"duration_h cannot be negative, got {duration_h}")
    return estimate_power_w(resources, energy) * duration_h / _WATTS_PER_KW * energy.pue


@dataclass(frozen=True)
class EmissionsBreakdown:
    """Integrated emissions, with the arithmetic left visible.

    The per-slice detail is kept because ARCHITECTURE §7 and CONVENTIONS §6 both want the
    reasoning behind a number to be inspectable — and because "the saving came from
    avoiding the 18:00 peak" is the sentence the thesis actually needs to make.
    """

    total_gco2: float
    energy_kwh: float
    #: `(slice_start, hours, intensity, gco2)` per 30-minute slice.
    slices: tuple[tuple[datetime, float, float, float], ...]

    @property
    def mean_intensity(self) -> float:
        """Energy-weighted mean intensity actually experienced.

        Weighted by energy rather than by time, so a run that is not uniform in duration
        across slices still reports the intensity it actually paid.
        """
        return self.total_gco2 / self.energy_kwh if self.energy_kwh else 0.0


def integrate_emissions(
    *,
    start: datetime,
    end: datetime,
    energy_kwh: float,
    intensity: Mapping[datetime, float],
) -> EmissionsBreakdown:
    """Emissions for running `energy_kwh` uniformly over `[start, end)`.

    The interval is split at 30-minute boundaries and each slice is charged at the
    intensity of the period containing it. `start` and `end` need not align to a boundary:
    a job from 10:15 to 11:45 produces four slices of 15, 30, 30 and 15 minutes.

    **Energy is assumed uniform over the run**, which is a stated simplification: a real
    job ramps. Non-uniformity would need a power trace this system does not have, and
    assuming a shape we cannot observe would be worse than assuming none.

    Raises `DataQualityError` on a missing observation rather than skipping it. A skipped
    slice silently understates emissions, and this number is reported in the thesis — a
    gap has to be a failure, not a quieter answer.
    """
    start = ensure_utc(start, name="start")
    end = ensure_utc(end, name="end")
    if end < start:
        raise ValueError(f"end {end.isoformat()} precedes start {start.isoformat()}")
    if energy_kwh < 0:
        raise ValueError(f"energy_kwh cannot be negative, got {energy_kwh}")

    total_hours = (end - start).total_seconds() / 3600.0
    if total_hours == 0:
        return EmissionsBreakdown(total_gco2=0.0, energy_kwh=energy_kwh, slices=())

    step = timedelta(minutes=INTEGRATION_MINUTES)
    slices: list[tuple[datetime, float, float, float]] = []
    total = 0.0
    missing: list[datetime] = []

    cursor = start
    while cursor < end:
        boundary = _next_boundary(cursor, step)
        slice_end = min(boundary, end)
        hours = (slice_end - cursor).total_seconds() / 3600.0

        period = _period_of(cursor, step)
        value = intensity.get(period)
        if value is None:
            missing.append(period)
            cursor = slice_end
            continue

        # Energy is spread evenly, so a slice carries its share of the total by duration.
        slice_energy = energy_kwh * (hours / total_hours)
        gco2 = slice_energy * value
        slices.append((cursor, hours, value, gco2))
        total += gco2
        cursor = slice_end

    if missing:
        raise DataQualityError(
            f"cannot integrate emissions over [{start.isoformat()}, {end.isoformat()}): "
            f"{len(missing)} observed period(s) missing, first {missing[0].isoformat()}. "
            "Skipping them would understate the result, and this number is reported.",
            start=start.isoformat(),
            end=end.isoformat(),
            missing_periods=len(missing),
            first_missing=missing[0].isoformat(),
        )

    return EmissionsBreakdown(total_gco2=total, energy_kwh=energy_kwh, slices=tuple(slices))


def counterfactual_emissions(
    *,
    submitted_at: datetime,
    duration_h: float,
    energy_kwh: float,
    intensity: Mapping[datetime, float],
) -> EmissionsBreakdown:
    """What the job would have emitted run immediately on submission.

    The baseline the whole saving is measured against: first-come-first-served, which is
    what the system being argued against does. Uses **observed** intensity over
    `[submitted_at, submitted_at + duration)` — never forecast, or the saving becomes
    unfalsifiable (ARCHITECTURE §8).
    """
    submitted_at = ensure_utc(submitted_at, name="submitted_at")
    return integrate_emissions(
        start=submitted_at,
        end=submitted_at + timedelta(hours=duration_h),
        energy_kwh=energy_kwh,
        intensity=intensity,
    )


def avoided_gco2(counterfactual: EmissionsBreakdown, actual: EmissionsBreakdown) -> float:
    """`counterfactual - actual`. **Negative is a legitimate result.**

    A job deferred into a window that turned out dirtier than the moment it arrived emits
    more, and the honest report of that is a negative saving. Clamping at zero would make
    the aggregate a sum of successes with the failures deleted — which is how a modest
    real saving becomes an impressive fictional one.
    """
    return counterfactual.total_gco2 - actual.total_gco2


def _next_boundary(moment: datetime, step: timedelta) -> datetime:
    """The next `step` boundary strictly after `moment`."""
    floored = _period_of(moment, step)
    return floored + step


def _period_of(moment: datetime, step: timedelta) -> datetime:
    """The observation period containing `moment`."""
    minutes = int(step.total_seconds() // 60)
    return moment.replace(minute=(moment.minute // minutes) * minutes, second=0, microsecond=0)
