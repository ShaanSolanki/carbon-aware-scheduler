"""Split-conformal interval calibration (T2.4 remedy).

The raw quantile models came out at **65.1% coverage against a nominal 80%**, and the
four-bin histogram showed the failure is asymmetric: 27.2% of observations landed above
q90 where 10% should, while the lower tail was nearly correct at 7.7%. That is
consistent with the data rather than surprising — UK intensity is right-skewed, spiking
to 303 gCO₂/kWh against a mean of 127, and quantile regression under-fits a long tail.

This is the remedy the T2.4 prompt names. Split conformal prediction adjusts the
interval **after** training, using a calibration set the model never saw, and comes with
a finite-sample guarantee: if the calibration and evaluation data are exchangeable, the
adjusted interval covers at least the target fraction. It changes no model weights and
makes no distributional assumption — it measures how wrong the interval actually was and
widens it by exactly that much.

**The offsets are asymmetric on purpose**, because the defect is. A single symmetric
width would have to widen the lower bound too, which was already close to correct, and
would trade a too-narrow interval for a needlessly loose one. The Safety Guard's margin
comes from this spread (ARCHITECTURE §7), so an interval wider than the evidence
requires costs real deadline slack.

**A negative offset is a legitimate result.** The lower tail sits at 7.7% where 10% is
wanted, so its offset tightens rather than widens. Clamping offsets at zero would leave
the interval permanently wider than the data supports on one side.

⚠️ **The calibration set must be disjoint from both training and evaluation.** Fitting
on the evaluation window would be calibrating on the test set — a subtler cousin of the
leakage T2.1 exists to prevent, and one that would make the reported coverage
meaningless while looking rigorous.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from cas.core.logging import get_logger

log = get_logger(__name__)

#: Written into the model directory so **inference serves the calibrated interval**.
#: Without this the adjustment would live only inside a backtest run, and the service
#: would hand the Safety Guard the raw 65%-coverage interval the gate rejected — the
#: evaluation would be honest and the deployment would not.
FILENAME = "conformal.json"

#: Target central coverage, matching the q10-q90 nominal.
DEFAULT_TARGET_COVERAGE = 0.80

#: Fraction of the evaluation window spent fitting the adjustment. 30% of two months of
#: issue times is a few thousand points — ample for two tail quantiles — while leaving
#: the majority of the window for the numbers that get reported.
DEFAULT_CALIBRATION_FRACTION = 0.30


@dataclass(frozen=True)
class ConformalAdjustment:
    """How much to widen each side of the interval, and the evidence for it."""

    lower_offset: float
    upper_offset: float
    target_coverage: float
    calibration_n: int
    calibration_start: str
    calibration_end: str
    #: Coverage measured on the calibration set *before* adjustment. Recorded so the
    #: report can show what was wrong, not only that it was fixed.
    raw_coverage: float
    raw_below_q10: float
    raw_above_q90: float

    def apply(self, q10: float, q90: float) -> tuple[float, float]:
        """The adjusted interval.

        `max` guards the one pathological case: a large negative lower offset combined
        with a tight raw interval could otherwise invert the bounds, and an interval
        whose lower bound exceeds its upper is not a narrow interval, it is nonsense.
        """
        lower = q10 - self.lower_offset
        upper = q90 + self.upper_offset
        return (lower, upper) if lower <= upper else (min(lower, upper), max(lower, upper))

    @property
    def widened(self) -> bool:
        return self.lower_offset > 0 or self.upper_offset > 0

    def describe(self) -> str:
        return (
            f"lower bound {_signed(-self.lower_offset)} gCO₂/kWh, "
            f"upper bound {_signed(self.upper_offset)} gCO₂/kWh, "
            f"fitted on {self.calibration_n:,} held-out points "
            f"({self.calibration_start[:10]} to {self.calibration_end[:10]}) "
            f"where raw coverage was {self.raw_coverage:.1%}"
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def fit(
    *,
    q10: list[float],
    q90: list[float],
    actual: list[float],
    start: datetime,
    end: datetime,
    target_coverage: float = DEFAULT_TARGET_COVERAGE,
) -> ConformalAdjustment | None:
    """Fit tail offsets so each tail carries `(1 - target) / 2` of the mass.

    Returns None when the calibration set is too small for the tail quantiles to mean
    anything — better no adjustment than one fitted to a handful of points, which would
    add noise while looking like rigour.
    """
    if not (len(q10) == len(q90) == len(actual)):
        raise ValueError("q10, q90 and actual must be the same length")
    if not 0.0 < target_coverage < 1.0:
        raise ValueError(f"target_coverage must be in (0, 1), got {target_coverage}")

    tail = (1.0 - target_coverage) / 2.0
    minimum = math.ceil(2.0 / tail)  # enough points for the tail index to exist
    if len(actual) < minimum:
        log.warning(
            "conformal.calibration_too_small",
            have=len(actual),
            need=minimum,
            effect="no adjustment fitted; the raw interval is reported as-is",
        )
        return None

    # Positive when the observation fell outside that side of the interval.
    below = [lo - value for lo, value in zip(q10, actual, strict=True)]
    above = [value - hi for value, hi in zip(actual, q90, strict=True)]

    raw_below = sum(1 for score in below if score > 0) / len(below)
    raw_above = sum(1 for score in above if score > 0) / len(above)

    adjustment = ConformalAdjustment(
        lower_offset=_conformal_quantile(below, 1.0 - tail),
        upper_offset=_conformal_quantile(above, 1.0 - tail),
        target_coverage=target_coverage,
        calibration_n=len(actual),
        calibration_start=start.isoformat(),
        calibration_end=end.isoformat(),
        raw_coverage=1.0 - raw_below - raw_above,
        raw_below_q10=raw_below,
        raw_above_q90=raw_above,
    )
    log.info(
        "conformal.fitted",
        n=adjustment.calibration_n,
        lower_offset=round(adjustment.lower_offset, 3),
        upper_offset=round(adjustment.upper_offset, 3),
        raw_coverage=round(adjustment.raw_coverage, 4),
        target=target_coverage,
    )
    return adjustment


def save(adjustment: ConformalAdjustment, model_dir: Path) -> Path:
    """Store the adjustment next to the model it calibrates.

    Beside the model rather than in a separate registry, because the two are only valid
    together: an adjustment fitted for one model's residuals means nothing applied to
    another's.
    """
    path = model_dir / FILENAME
    path.write_text(
        json.dumps(adjustment.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("conformal.saved", path=str(path))
    return path


def load(model_dir: Path) -> ConformalAdjustment | None:
    """The stored adjustment, or None if the model has not been calibrated yet.

    None is a legitimate state — a freshly trained model has no adjustment until a
    backtest has produced one — and callers must treat it as "serve the raw interval and
    say so" rather than as an error.
    """
    path = model_dir / FILENAME
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return ConformalAdjustment(**payload)
    except (json.JSONDecodeError, TypeError) as exc:
        # An unreadable adjustment must not take inference down. Serving the raw
        # interval with a warning is worse than serving a calibrated one and far better
        # than serving nothing.
        log.warning("conformal.unreadable", path=str(path), error=str(exc))
        return None


def _conformal_quantile(scores: list[float], level: float) -> float:
    """The finite-sample conformal quantile at `level`.

    Uses the `ceil((n + 1) * level)`-th order statistic rather than the plain empirical
    quantile. The `+1` is what turns an asymptotic statement into a finite-sample
    coverage guarantee — the standard split-conformal correction, and cheap.
    """
    ordered = sorted(scores)
    n = len(ordered)
    index = math.ceil((n + 1) * level) - 1
    # With a small n the corrected index can exceed the sample; the largest observed
    # score is then the most conservative honest answer.
    return ordered[min(max(index, 0), n - 1)]


def _signed(value: float) -> str:
    return f"{value:+.1f}"
