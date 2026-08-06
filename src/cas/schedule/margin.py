"""Safety margin from forecast uncertainty (T3.2, ARCHITECTURE §7).

The margin is what separates a job's deadline from the last moment the Deadline Safety
Guard will let it wait. It is a **reported thesis parameter**, not an implementation
detail, so the derivation has to survive being written down.

ARCHITECTURE §7 states it as:

    margin(j)      = clamp(k * forecast_sigma(horizon), MIN_MARGIN, MAX_MARGIN)
    forecast_sigma = (q90 - q10) / 2.563

**That formula does not typecheck, and pretending otherwise would be worse than saying
so.** `forecast_sigma` is derived from intensity quantiles, so its unit is gCO2eq/kWh;
`MIN_MARGIN` and `MAX_MARGIN` are durations. Multiplying an intensity by a dimensionless
`k` cannot produce a duration, and clamping it against 15 minutes is a category error.

Taking the formula at face value makes it useless rather than merely odd: UK sigma runs
around 30-45 gCO2eq/kWh, so `1.5 * sigma` is 45-68, and clamped into [15 min, 4 h] as if
it were hours it saturates at `MAX_MARGIN` for **every job that ever runs**. The margin
would stop responding to uncertainty entirely — the one thing it exists to do.

**What this module does instead (D-027):** normalise sigma against the forecast level
before scaling, and read `k` as *hours of margin per unit of relative uncertainty*.

    relative_sigma = sigma / q50            # dimensionless, "how uncertain, proportionally"
    margin         = clamp(k hours * relative_sigma, MIN_MARGIN, MAX_MARGIN)

This is dimensionally sound, keeps the configuration surface identical (`k` is still
`CAS_GUARD__K`, still 1.5 by default), and preserves the intent exactly: an uncertain
forecast buys a job a wider margin, a confident one a narrower. At typical UK values
(sigma 39, q50 130) it yields about 27 minutes, comfortably inside the clamp and
responsive in both directions — which is the behaviour §7 was reaching for.

The thesis must report the formula **as implemented here**, not as printed in §7.

**When the forecast cannot be reached at all, the margin is `MAX_MARGIN`.** Unknown
uncertainty is not the same as no uncertainty, and the guard's guarantee is the one thing
in this system that is never traded for a carbon saving (ARCHITECTURE §7).
"""

from __future__ import annotations

import math
from datetime import timedelta

from cas.core.settings import GuardSettings

#: Converts a q10-q90 spread into a normal-equivalent standard deviation. For a normal
#: distribution the 10th and 90th percentiles sit +/-1.2816 sigma from the mean, so the
#: spread is 2.5631 sigma. ARCHITECTURE §7 rounds this to 2.563 and so does this module —
#: the extra digits are far below the noise in the quantiles themselves.
SIGMA_DIVISOR = 2.563


def forecast_sigma(*, q10: float, q90: float) -> float:
    """Normal-equivalent sigma from a forecast interval, in gCO2eq/kWh.

    An inverted interval (`q90 < q10`) is a model bug, not a narrow forecast, and it
    would produce a *negative* sigma that quietly shrinks the margin — the single
    direction in which this function can cause a missed deadline. So it raises.
    """
    if not (math.isfinite(q10) and math.isfinite(q90)):
        # NaN or infinity from a broken model. Returning NaN would propagate silently into
        # `timedelta`, which raises deep inside the guard's tick — found by T3.9's
        # corrupted-forecast case, which crashed the guard rather than degrading it. The
        # conservative answer belongs here, at the point the bad value arrives.
        raise ValueError(
            f"forecast interval is not finite: q10={q10}, q90={q90}. "
            "A non-finite sigma cannot size a margin."
        )
    if q90 < q10:
        raise ValueError(
            f"forecast interval is inverted: q10={q10} exceeds q90={q90}. "
            "A negative sigma would shrink the safety margin, so this cannot be tolerated."
        )
    return (q90 - q10) / SIGMA_DIVISOR


def safety_margin(*, sigma: float, level: float, guard: GuardSettings) -> timedelta:
    """The margin for a job, clamped into `[min_margin_min, max_margin_h]`.

    `level` is the point forecast (q50) the sigma belongs to, used to make the
    uncertainty relative — see the module docstring for why the literal §7 formula
    cannot be used.

    A non-positive `level` means the forecast is degenerate (a zero-carbon grid, or a
    model returning nonsense), and dividing by it would either explode the margin or
    raise. Both are worse than the conservative answer, so it returns `MAX_MARGIN`.
    """
    if sigma < 0:
        raise ValueError(f"sigma cannot be negative, got {sigma}")

    if not (math.isfinite(sigma) and math.isfinite(level)) or level <= 0:
        # A non-finite or non-positive level means the forecast is degenerate. Every one
        # of those cases gets the most conservative answer rather than an exception,
        # because this runs inside the guard's tick and an exception there stops the
        # component that protects every deadline (T3.9, corrupted-forecast case).
        return max_margin(guard)

    margin = timedelta(hours=guard.k * (sigma / level))
    if not math.isfinite(margin.total_seconds()):
        return max_margin(guard)
    return _clamp(margin, guard)


def max_margin(guard: GuardSettings) -> timedelta:
    """The most conservative margin available.

    Used whenever forecast uncertainty is *unknown* rather than known to be small: the
    forecast service is unreachable, no model is loaded, or the returned interval is
    missing because the model is uncalibrated. Each of those is a reason to protect the
    deadline harder, never a reason to relax.
    """
    return timedelta(hours=guard.max_margin_h)


def min_margin(guard: GuardSettings) -> timedelta:
    """The floor. Even a perfect forecast does not buy a zero margin.

    Dispatch, image pull, and scheduling latency are real and none of them are in the
    forecast, so a margin of zero would be a claim about the executor that this system
    has no evidence for.
    """
    return timedelta(minutes=guard.min_margin_min)


def _clamp(value: timedelta, guard: GuardSettings) -> timedelta:
    return min(max(value, min_margin(guard)), max_margin(guard))
