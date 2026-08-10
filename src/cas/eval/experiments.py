"""Robustness and sensitivity experiments (T6.4, T6.5).

Both answer questions a viva will ask, and both are built so the answer cannot be tuned.

**T6.4 — robustness.** Degrade the forecast and watch two numbers move in opposite
directions. Carbon benefit should collapse as error grows; **deadline violations must stay
at zero at every level, including an inverted forecast.** That separation is the strongest
claim the project makes: the saving depends on the model being right, the guarantee does
not. A non-zero violation anywhere is a P0 guard bug to be fixed, never a claim to soften.

**T6.5 — sensitivity.** Vary one parameter at a time and report how the headline number
moves. This exists to pre-empt "what if your power numbers are wrong?" with a table rather
than an argument. The parameters varied here are exactly the ones RESULTS-CONTRACT §4
registers as assumptions — they are reported, and varying them here is the only sanctioned
place to change them.
"""

from __future__ import annotations

import math
from dataclasses import replace as dc_replace
from datetime import datetime
from typing import Any

from cas.core.settings import EnergySettings, GuardSettings, SchedulerSettings
from cas.eval.replay import ReplayInputs, capacity_for, compare, run_carbon, run_fcfs
from cas.eval.trace import TraceJob

#: Forecast error levels for T6.4, as a fraction of the observed value.
ERROR_LEVELS = (0.0, 0.10, 0.25, 0.50, 1.00)


def perturb(inputs: ReplayInputs, *, error: float = 0.0, invert: bool = False) -> ReplayInputs:
    """A copy whose forecasts are wrong in a stated, reproducible way.

    The error is deterministic rather than random — a fixed sinusoid in the slot index —
    so a robustness run reproduces exactly like every other number here. Random noise would
    need its own seed discipline and would buy nothing: what is being tested is behaviour
    under a wrong forecast, not under one particular draw of wrongness.

    `invert` reflects each value about the series mean, turning every trough into a peak.
    **This is the important row.** A merely noisy forecast still points roughly the right
    way; an inverted one actively sends jobs to the dirtiest hours, so if deadlines still
    hold there, they hold structurally rather than by luck.
    """
    if not inputs.forecasts:
        return inputs

    every = [v for points in inputs.forecasts.values() for v in points.values()]
    mean = sum(every) / len(every)

    perturbed: dict[datetime, dict[datetime, float]] = {}
    for issued, points in inputs.forecasts.items():
        new: dict[datetime, float] = {}
        for index, slot in enumerate(sorted(points)):
            value = points[slot]
            if invert:
                # Reflected about the mean, floored: an inverted forecast must still be a
                # plausible intensity, or the solver would be rejecting it as garbage
                # rather than acting on it confidently and wrongly, which is the point.
                value = max(10.0, 2 * mean - value)
            if error:
                value = max(10.0, value * (1 + error * math.sin(index * 0.7)))
            new[slot] = round(value, 3)
        perturbed[issued] = new

    return ReplayInputs(
        region=inputs.region,
        observed=inputs.observed,
        forecasts=perturbed,
        # Sigma is left alone. Widening it with the error would let the guard compensate
        # for a fault it has no way of detecting, and the robustness claim would then be
        # about the harness being fair rather than about the guard being independent.
        sigma=inputs.sigma,
    )


def robustness(
    trace: list[TraceJob],
    inputs: ReplayInputs,
    *,
    scheduler: SchedulerSettings,
    energy: EnergySettings,
    guard: GuardSettings,
) -> list[dict[str, Any]]:
    """T6.4: carbon benefit and violations across forecast error levels."""
    capacity = capacity_for(trace)
    baseline = run_fcfs(trace, inputs, scheduler=scheduler, energy=energy, capacity=capacity)

    rows = []
    cases: list[tuple[str, ReplayInputs]] = [
        (f"error_{int(level * 100)}pct", perturb(inputs, error=level)) for level in ERROR_LEVELS
    ]
    cases.append(("inverted", perturb(inputs, invert=True)))

    for name, case in cases:
        result = run_carbon(
            trace, case, scheduler=scheduler, energy=energy, guard=guard, capacity=capacity
        )
        table = compare(baseline, result)
        rows.append(
            {
                "case": name,
                "carbon_reduction": table["carbon_reduction"],
                "carbon_kgco2e": table["carbon_kgco2e"],
                "deadline_violations": table["carbon_violations"],
                "violations_after_timely_release": table["carbon_violations_after_timely_release"],
                "forced_dispatches": table["forced_dispatches"],
            }
        )
    return rows


def sensitivity(
    trace: list[TraceJob],
    inputs: ReplayInputs,
    *,
    scheduler: SchedulerSettings,
    energy: EnergySettings,
    guard: GuardSettings,
) -> list[dict[str, Any]]:
    """T6.5: one parameter at a time, and what the headline number does.

    Slack is varied by rescaling every job's deadline rather than regenerating the trace,
    so the workload is otherwise identical and the delta is attributable to slack alone.
    """
    rows: list[dict[str, Any]] = []

    def record(
        dimension: str,
        value: object,
        *,
        t: list[TraceJob] | None = None,
        sch: SchedulerSettings | None = None,
        en: EnergySettings | None = None,
        gu: GuardSettings | None = None,
        head: float = 1.0,
    ) -> None:
        local_trace = t or trace
        capacity = capacity_for(local_trace, headroom=head)
        s, e, g = sch or scheduler, en or energy, gu or guard
        base = run_fcfs(local_trace, inputs, scheduler=s, energy=e, capacity=capacity)
        carbon = run_carbon(local_trace, inputs, scheduler=s, energy=e, guard=g, capacity=capacity)
        table = compare(base, carbon)
        rows.append(
            {
                "dimension": dimension,
                "value": value,
                "carbon_reduction": table["carbon_reduction"],
                "deadline_violations": table["carbon_violations"],
                # The number that must be zero. The raw count above includes jobs the
                # guard released on time into a cluster with no room for them, which is a
                # capacity outcome and not a deadline-logic one.
                "violations_after_timely_release": table["carbon_violations_after_timely_release"],
                "capacity_blocked": table["capacity_blocked"]["carbon"],
                "mean_slack_consumed_h": table["carbon_mean_slack_consumed_h"],
                "forced_dispatches": table["forced_dispatches"],
                "capacity_cores": capacity.cores,
            }
        )

    record("baseline", "as configured")

    # Slack: the parameter the headline is most exposed to, and the one a sceptical reader
    # will assume was chosen to flatter the result.
    for factor in (0.5, 2.0):
        record("slack_multiplier", factor, t=_rescale_slack(trace, factor))

    # Capacity: headroom above the peak the baseline needs.
    for head in (1.5, 3.0):
        record("capacity_headroom", head, head=head)

    # Guard margin: how much of the deadline the guard reserves against forecast error.
    for k in (guard.k * 0.5, guard.k * 2):
        record("guard_k", round(k, 3), gu=guard.model_copy(update={"k": k}))

    # Energy coefficients: the "what if your power numbers are wrong" question. A uniform
    # rescale cancels out of a *ratio*, so the reduction should barely move — which is
    # itself the answer worth reporting.
    for factor in (0.5, 2.0):
        record(
            "energy_w_per_core",
            round(energy.w_per_core * factor, 2),
            en=energy.model_copy(update={"w_per_core": energy.w_per_core * factor}),
        )

    # Slot granularity: finer slots give the solver more places to put a job.
    for minutes in (30, 120):
        record("slot_minutes", minutes, sch=scheduler.model_copy(update={"slot_minutes": minutes}))

    return rows


def _rescale_slack(trace: list[TraceJob], factor: float) -> list[TraceJob]:
    from datetime import timedelta

    out = []
    for job in trace:
        submitted = datetime.fromisoformat(job.submitted_at)
        slack = job.slack_h * factor
        out.append(
            dc_replace(
                job,
                slack_h=round(slack, 3),
                deadline=(
                    submitted + timedelta(seconds=job.duration_est_s, hours=slack)
                ).isoformat(),
            )
        )
    return out
