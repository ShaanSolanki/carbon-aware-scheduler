"""Energy for a job that has actually run (T5.1, ARCHITECTURE §8).

The scheduler estimates energy *before* a job runs, to decide where to put it (T3.1).
This module answers the different question attribution asks afterwards: how much energy did
the job that just finished actually use?

**The difference is the runtime.** Planning uses `duration_est_s`, which is a guess.
Attribution uses `completed_at - dispatched_at`, which is a measurement. Jobs overrun and
undershoot, and a saving computed from the estimate would be a claim about the schedule
rather than about the job — which is the same mistake in a different place as building a
counterfactual on a forecast.

Power is still modelled, not metered: there is no wattmeter in this system, so
`cores * W_PER_CORE + mem_gb * W_PER_GB + BASE_W` remains a stated assumption carrying a
sensitivity analysis (RESULTS-CONTRACT §4). The measurement here is the *time*, and that
part is real.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from cas.core.logging import get_logger
from cas.core.models import ResourceEstimate
from cas.core.settings import EnergySettings
from cas.core.tables import JobRow
from cas.schedule.energy import estimate_energy_kwh

log = get_logger(__name__)

#: How far measured runtime may drift from the estimate before a caller-supplied energy
#: figure is worth flagging. A job that ran twice as long as its owner predicted did not
#: use the energy its owner predicted either.
RUNTIME_DRIFT_WARN = 1.5


class EnergySource(StrEnum):
    """Where a job's energy figure came from. Recorded so a result can be audited.

    A results table mixing caller-declared and model-derived figures without saying which
    is which cannot be checked by anyone — and the two have very different error bars.
    """

    CALLER = "caller"
    MODEL = "model"


@dataclass(frozen=True)
class JobEnergy:
    kwh: float
    source: EnergySource
    runtime_s: float
    caveats: tuple[str, ...] = ()


def measured_runtime_s(job: JobRow) -> float | None:
    """`completed_at - dispatched_at`, or None if the job has not run to completion.

    Returns None rather than falling back to the estimate. A job with no measured window
    has no attributable emissions, and inventing a runtime for it would put a fabricated
    row into the results.
    """
    if job.dispatched_at is None or job.completed_at is None:
        return None
    seconds = (job.completed_at - job.dispatched_at).total_seconds()
    return seconds if seconds >= 0 else None


def job_energy(job: JobRow, energy: EnergySettings) -> JobEnergy | None:
    """Energy actually used, in kWh. None when the job never ran.

    A caller-supplied `energy_estimate_kwh` wins, because someone who has measured their
    own workload knows more about it than a three-coefficient linear model does. But it is
    taken **as given**, not rescaled to the measured runtime — the caller declared a total,
    not a rate, and silently multiplying someone's stated figure would be inventing a
    number and attributing it to them.

    That has a real cost when the job overruns, so it is flagged rather than hidden: the
    caveat travels with the record and the thesis can report how often it applied.
    """
    runtime_s = measured_runtime_s(job)
    if runtime_s is None:
        return None

    if job.energy_estimate_kwh is not None:
        caveats: list[str] = []
        estimated_s = float(job.duration_est_s)
        if estimated_s > 0:
            drift = runtime_s / estimated_s
            if drift >= RUNTIME_DRIFT_WARN or drift <= 1 / RUNTIME_DRIFT_WARN:
                caveats.append(
                    f"caller-supplied energy of {job.energy_estimate_kwh} kWh was declared "
                    f"for {estimated_s:.0f}s but the job ran {runtime_s:.0f}s "
                    f"({drift:.2f}x); the figure is used unchanged"
                )
                log.warning(
                    "attribution.energy_runtime_drift",
                    job_id=str(job.id),
                    declared_kwh=job.energy_estimate_kwh,
                    estimated_s=estimated_s,
                    measured_s=runtime_s,
                    drift=round(drift, 3),
                )
        return JobEnergy(
            kwh=job.energy_estimate_kwh,
            source=EnergySource.CALLER,
            runtime_s=runtime_s,
            caveats=tuple(caveats),
        )

    return JobEnergy(
        kwh=estimate_energy_kwh(
            ResourceEstimate(cpu_cores=job.cpu_cores, mem_gb=job.mem_gb),
            runtime_s / 3600.0,
            energy,
        ),
        source=EnergySource.MODEL,
        runtime_s=runtime_s,
    )


def counterfactual_window(job: JobRow) -> tuple[datetime, datetime] | None:
    """`[submitted_at, submitted_at + measured runtime)` — when the job *would* have run.

    The baseline is first-come-first-served: run it the moment it arrived. Its length is
    the **measured** runtime, not the estimate, because the counterfactual has to be the
    same job doing the same work — only earlier. Using the estimated duration here would
    compare a real run against a hypothetical one of a different length, and the
    difference between those two lengths would leak into the reported saving.
    """
    runtime_s = measured_runtime_s(job)
    if runtime_s is None:
        return None
    return job.submitted_at, job.submitted_at + timedelta(seconds=runtime_s)
