"""What each job actually saved (T5.2, ARCHITECTURE §8).

```
actual_gco2      = integral over [dispatched_at, completed_at)      using OBSERVED intensity
counterfactual   = integral over [submitted_at, submitted_at + runtime) using OBSERVED intensity
avoided_gco2     = counterfactual - actual
slack_consumed_h = dispatched_at - submitted_at
```

**Both integrals use observed intensity. The forecast is never consulted, and this module
cannot consult it — it has no forecast dependency to call.** A saving computed against what
we *predicted* would have happened cannot be checked by anyone, including us; against what
was *measured*, it can. That distinction is the difference between a result and a press
release, and an examiner will look for it. `tests/integration/test_attribution.py` asserts
it with a spy that fails if any forecast call happens during attribution.

**`avoided_gco2` may be negative, and negatives are stored and reported.** The scheduler
defers on a forecast, and forecasts are wrong sometimes; a job moved into a window that
turned out dirtier than the moment it arrived really did emit more. Clamping at zero would
make the total a sum of successes with the failures deleted — which is exactly how a modest
real saving becomes an impressive fictional one. **The count of negative-avoidance jobs is
itself a reportable result** (RESULTS-CONTRACT §5): it measures how often the forecast was
wrong enough to matter, which no other number in this project captures.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.attribution.energy import EnergySource, counterfactual_window, job_energy
from cas.core.errors import DataQualityError
from cas.core.logging import get_logger
from cas.core.settings import EnergySettings
from cas.core.states import JobState
from cas.core.tables import AttributionRow, CarbonIntensityRow, JobRow
from cas.schedule.energy import avoided_gco2, integrate_emissions

log = get_logger(__name__)


@dataclass(frozen=True)
class Attribution:
    """One job's carbon account. Every field is derived from measurements."""

    job_id: UUID
    region: str
    energy_kwh: float
    energy_source: EnergySource
    actual_gco2: float
    counterfactual_gco2: float
    avoided_gco2: float
    slack_consumed_h: float
    actual_start: datetime
    baseline_start: datetime
    runtime_s: int
    caveats: tuple[str, ...] = ()

    @property
    def is_negative(self) -> bool:
        """The job emitted more than running it immediately would have.

        Not an error and not a bug — a legitimate outcome of deferring on an imperfect
        forecast, and one the results chapter has to count.
        """
        return self.avoided_gco2 < 0


async def attribute(
    session: AsyncSession, job: JobRow, energy: EnergySettings
) -> Attribution | None:
    """Compute one job's attribution. None when the job has not completed.

    Raises `DataQualityError` when an observed intensity is missing over either window.
    Skipping the gap would silently understate a number the thesis reports, and a partial
    integral is indistinguishable from a complete one once it is a single figure in a
    table.
    """
    if job.state is not JobState.COMPLETED:
        return None

    measured = job_energy(job, energy)
    window = counterfactual_window(job)
    if measured is None or window is None or job.dispatched_at is None:
        return None
    if job.completed_at is None:  # pragma: no cover - implied by `measured`
        return None

    baseline_start, baseline_end = window
    region = job.assigned_region or job.region_pref or ""

    # One read covering both windows, which may be far apart — the counterfactual sits at
    # submission time and the actual run at dispatch time, and the whole point of the
    # system is that those differ.
    observed = await observed_intensity(
        session,
        region=region,
        start=min(baseline_start, job.dispatched_at),
        end=max(baseline_end, job.completed_at),
    )

    actual = integrate_emissions(
        start=job.dispatched_at,
        end=job.completed_at,
        energy_kwh=measured.kwh,
        intensity=observed,
    )
    counterfactual = integrate_emissions(
        start=baseline_start,
        end=baseline_end,
        energy_kwh=measured.kwh,
        intensity=observed,
    )
    saved = avoided_gco2(counterfactual, actual)

    result = Attribution(
        job_id=job.id,
        region=region,
        energy_kwh=measured.kwh,
        energy_source=measured.source,
        actual_gco2=actual.total_gco2,
        counterfactual_gco2=counterfactual.total_gco2,
        avoided_gco2=saved,
        slack_consumed_h=(job.dispatched_at - job.submitted_at).total_seconds() / 3600.0,
        actual_start=job.dispatched_at,
        baseline_start=baseline_start,
        runtime_s=int(measured.runtime_s),
        caveats=measured.caveats,
    )

    log.info(
        "attribution.computed",
        job_id=str(job.id),
        region=region,
        avoided_gco2=round(saved, 3),
        actual_gco2=round(actual.total_gco2, 3),
        counterfactual_gco2=round(counterfactual.total_gco2, 3),
        mean_actual_intensity=round(actual.mean_intensity, 1),
        mean_baseline_intensity=round(counterfactual.mean_intensity, 1),
        slack_consumed_h=round(result.slack_consumed_h, 3),
        energy_source=measured.source.value,
        negative=result.is_negative,
    )
    if result.is_negative:
        # Logged at WARNING because it is worth noticing, not because it is wrong. A run
        # of these means the forecast is misleading the scheduler.
        log.warning(
            "attribution.negative_saving",
            job_id=str(job.id),
            avoided_gco2=round(saved, 3),
            note="the job ran dirtier than running it immediately would have",
        )

    return result


async def observed_intensity(
    session: AsyncSession, *, region: str, start: datetime, end: datetime
) -> Mapping[datetime, float]:
    """Settled half-hourly intensity over `[start, end)`, keyed by period start.

    Reads `carbon_intensity` directly rather than going through the provider (T1.6). The
    provider's job is to always answer, falling back to a cached value or a seasonal
    profile when the live source is down — which is right for scheduling and wrong here.
    An attribution built on a seasonal average is a claim about a typical Tuesday, not
    about the grid this job actually ran on.

    `is_estimated` rows are included, because for some regions every row is derived by
    construction (EIA, D-017) and excluding them would make attribution impossible there.
    The distinction is reported at the source level rather than silently filtered.
    """
    result = await session.execute(
        select(CarbonIntensityRow.ts, CarbonIntensityRow.intensity_gco2_kwh)
        .where(CarbonIntensityRow.region == region)
        # A half-hour of margin at each end: the integral charges the *period containing*
        # each boundary, and a window starting at 10:15 needs the 10:00 row.
        .where(CarbonIntensityRow.ts >= start - timedelta(minutes=30))
        .where(CarbonIntensityRow.ts < end + timedelta(minutes=30))
        .order_by(CarbonIntensityRow.ts)
    )
    return {ts: value for ts, value in result.all()}


async def persist(session: AsyncSession, attribution: Attribution) -> None:
    """Store one attribution, replacing any earlier one for the same job.

    Recomputing must be idempotent: a job attributed twice would otherwise appear twice in
    every total, and the cumulative figure is the headline number of the results chapter.
    """
    existing = await session.get(AttributionRow, attribution.job_id)
    if existing is None:
        session.add(_to_row(attribution))
        return

    existing.region = attribution.region
    existing.energy_kwh = attribution.energy_kwh
    existing.actual_gco2 = attribution.actual_gco2
    existing.counterfactual_gco2 = attribution.counterfactual_gco2
    existing.avoided_gco2 = attribution.avoided_gco2
    existing.slack_consumed_h = attribution.slack_consumed_h
    existing.actual_start = attribution.actual_start
    existing.baseline_start = attribution.baseline_start
    existing.runtime_s = attribution.runtime_s


def _to_row(attribution: Attribution) -> AttributionRow:
    return AttributionRow(
        job_id=attribution.job_id,
        region=attribution.region,
        energy_kwh=attribution.energy_kwh,
        actual_gco2=attribution.actual_gco2,
        counterfactual_gco2=attribution.counterfactual_gco2,
        avoided_gco2=attribution.avoided_gco2,
        slack_consumed_h=attribution.slack_consumed_h,
        actual_start=attribution.actual_start,
        baseline_start=attribution.baseline_start,
        runtime_s=attribution.runtime_s,
    )


__all__ = [
    "Attribution",
    "DataQualityError",
    "attribute",
    "observed_intensity",
    "persist",
]
