"""Figures and the written report (T6.3, T6.4).

Three figures, each answering a question somebody will actually ask:

- `dispatch_timeline.png` — where the work went, over the measured curve. The figure that
  makes the project legible in one glance.
- `savings_vs_slack.png` — how much flexibility you actually need before this is worth
  deploying. The practical question, and the honest answer is a curve, not a number.
- `violations_vs_error.png` — **the strongest result in the project.** Carbon benefit
  against forecast error, with deadline violations plotted flat at zero underneath it.
  Benefit degrades; the guarantee does not.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Agg before pyplot: these run headless in CI, and the default backend would try to find a
# display and fail there rather than here.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cas.eval.replay import ReplayInputs, ReplayResult

CLEAN = "#2f9e44"
DIRTY = "#e03131"
CURVE = "#f08c00"


def dispatch_timeline(
    path: Path, *, inputs: ReplayInputs, baseline: ReplayResult, carbon: ReplayResult
) -> None:
    """Dispatches over the measured intensity curve, both arms.

    Drawn over *observed* intensity, not the forecast, so a dispatch sitting in a trough is
    evidence about what happened rather than about what the model believed.
    """
    series = sorted(inputs.observed.items())
    times = [ts for ts, _ in series]
    values = [v for _, v in series]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
    for axis, result, title in (
        (axes[0], baseline, "FCFS baseline — dispatch on submission"),
        (axes[1], carbon, "Carbon-aware — dispatch at the chosen slot"),
    ):
        axis.fill_between(times, values, alpha=0.18, color=CURVE)
        axis.plot(times, values, color=CURVE, linewidth=1.2, label="Measured intensity")

        from datetime import datetime

        chosen = [
            datetime.fromisoformat(j["dispatched_at"])
            for j in result.jobs
            if j["dispatched_at"] and not j["forced"]
        ]
        forced = [
            datetime.fromisoformat(j["dispatched_at"])
            for j in result.jobs
            if j["dispatched_at"] and j["forced"]
        ]
        lookup = dict(series)

        if chosen:
            axis.scatter(
                chosen, _at(lookup, chosen), s=14, color=CLEAN, zorder=3, label="Dispatched"
            )
        if forced:
            axis.scatter(
                forced,
                _at(lookup, forced),
                s=18,
                color=DIRTY,
                marker="^",
                zorder=3,
                label="Forced by guard",
            )
        axis.set_title(title, fontsize=11)
        axis.set_ylabel("gCO₂/kWh")
        axis.legend(loc="upper right", fontsize=8)
        axis.grid(alpha=0.15)

    fig.suptitle(f"Dispatch timeline — {carbon.region}, {carbon.metrics['jobs']} jobs", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _at(lookup: dict[Any, float], stamps: list[Any]) -> list[float]:
    """Intensity at each stamp, nearest reading rather than interpolated.

    The signal is a half-hourly step, and interpolating would invent a value the grid never
    reported.
    """
    return [min(lookup.items(), key=lambda kv: abs(kv[0] - stamp))[1] for stamp in stamps]


def savings_vs_slack(path: Path, *, baseline: ReplayResult, carbon: ReplayResult) -> None:
    """Carbon saved per job, bucketed by how much slack that job had.

    The practical question — "how much flexibility do we need before this pays?" — has a
    curve for an answer, not a number, and the curve is what a reader should take away.
    """
    from datetime import datetime

    base = {j["ref"]: j for j in baseline.jobs}
    buckets: dict[str, list[float]] = {}
    edges = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 12), (12, 24), (24, 10**6)]

    for job in carbon.jobs:
        other = base.get(job["ref"])
        if other is None or not job["dispatched_at"]:
            continue
        submitted = datetime.fromisoformat(job["submitted_at"])
        deadline = datetime.fromisoformat(job["deadline"])
        slack_h = (deadline - submitted).total_seconds() / 3600 - job["duration_s"] / 3600
        saved = other["gco2e"] - job["gco2e"]
        for low, high in edges:
            if low <= slack_h < high:
                buckets.setdefault(f"{low}-{high if high < 10**6 else '24+'}h", []).append(saved)
                break

    labels = [f"{low}-{high if high < 10**6 else '24+'}h" for low, high in edges]
    labels = [label for label in labels if label in buckets]
    means = [sum(buckets[label]) / len(buckets[label]) for label in labels]
    counts = [len(buckets[label]) for label in labels]

    fig, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, means, color=[CLEAN if m >= 0 else DIRTY for m in means])
    # Negative bars are jobs that ended up dirtier. Drawn, not clipped: the honest shape of
    # this curve includes the buckets where deferring did not pay.
    axis.axhline(0, color="#666", linewidth=0.8)
    for bar, count in zip(bars, counts, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"n={count}",
            ha="center",
            va="bottom" if bar.get_height() >= 0 else "top",
            fontsize=8,
            color="#555",
        )
    axis.set_xlabel("Deadline slack available to the job")
    axis.set_ylabel("Mean gCO₂e saved vs FCFS")
    axis.set_title(f"Carbon saved by available slack — {carbon.region}")
    axis.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def violations_vs_error(path: Path, rows: list[dict[str, Any]]) -> None:
    """The separation result: benefit degrades with forecast error, violations do not."""
    labels = [row["case"].replace("error_", "").replace("pct", "%") for row in rows]
    reduction = [row["carbon_reduction"] * 100 for row in rows]
    # The guard-attributable count, not the raw one. A job the guard released on time into
    # a full cluster is a capacity result; plotting it here would show the guarantee
    # degrading when what degraded was the headroom.
    violations = [row["violations_after_timely_release"] for row in rows]
    blocked = [row["deadline_violations"] - row["violations_after_timely_release"] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[2, 1])
    # Red where the saving went negative. An inverted forecast makes things actively
    # worse, and drawing that in the same green as a benefit would undercut the one row
    # this figure exists to show.
    axes[0].bar(labels, reduction, color=[CLEAN if r >= 0 else DIRTY for r in reduction])
    axes[0].axhline(0, color="#666", linewidth=0.8)
    axes[0].set_ylabel("Carbon reduction (%)")
    axes[0].set_title("Forecast error degrades the saving")
    axes[0].grid(axis="y", alpha=0.15)

    axes[1].bar(labels, violations, color=DIRTY, label="Guard released late")
    if any(blocked):
        axes[1].bar(
            labels, blocked, bottom=violations, color="#adb5bd", label="Cluster had no room"
        )
        axes[1].legend(fontsize=8, loc="upper left")
    # Fixed floor so a flat line at zero reads as "zero" rather than as an empty axis that
    # autoscaled to nothing.
    axes[1].set_ylim(0, max(1, max(v + b for v, b in zip(violations, blocked, strict=True)) * 1.2))
    axes[1].set_ylabel("Deadline\nviolations")
    axes[1].set_xlabel("Injected forecast error")
    axes[1].set_title("It does not degrade the guarantee", fontsize=10)
    axes[1].grid(axis="y", alpha=0.15)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summary(
    path: Path,
    *,
    table: dict[str, Any],
    robustness_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    trace_summary: dict[str, Any],
) -> None:
    """The written report. Numbers only — interpretation belongs in the thesis."""
    reduction = table["carbon_reduction"]
    lines = [
        f"# Evaluation results — {table['region']}",
        "",
        "Generated by `cas eval report`. Every number here is reproducible from the",
        "committed trace and frozen forecast snapshots; re-run to regenerate.",
        "",
        "## Headline (RESULTS-CONTRACT §3)",
        "",
        "| Metric | FCFS baseline | Carbon-aware | Delta |",
        "|---|---|---|---|",
        f"| Total emissions (kgCO₂eq) | {table['fcfs_kgco2e']} | {table['carbon_kgco2e']} | "
        f"-{table['avoided_kgco2e']} |",
        f"| **Carbon reduction** | 0 (reference) | **{reduction:.2%}** | {reduction:.2%} |",
        f"| **Deadline violations** | {table['fcfs_violations']} | "
        f"**{table['carbon_violations']}** | — |",
        f"| Mean slack consumed (h) | {table['fcfs_mean_slack_consumed_h']} | "
        f"{table['carbon_mean_slack_consumed_h']} | — |",
        f"| Forced dispatches | 0 | {table['forced_dispatches']} | — |",
        f"| Mean solver latency (ms) | n/a | {(table.get('timings') or {}).get('mean', 'n/a')} |"
        " — |",
        "",
        f"Jobs: {table['jobs']}. Rejected at admission: {table['rejected']}. "
        f"Capacity-blocked dispatches: {table['capacity_blocked']['carbon']}.",
        "",
        "## Workload",
        "",
        f"- {trace_summary['jobs']} jobs, {trace_summary['total_compute_hours']} compute-hours",
        f"- {trace_summary['daytime_share']:.1%} arrive 06:00-18:00 UTC",
        f"- slack: median {trace_summary['slack_h']['median']} h, "
        f"p25 {trace_summary['slack_h']['p25']} h, max {trace_summary['slack_h']['max']} h",
        "",
        "## Robustness to forecast error (T6.4)",
        "",
        "| Forecast | Carbon reduction | Guard released late | Blocked by capacity |",
        "|---|---|---|---|",
    ]
    for row in robustness_rows:
        lines.append(
            f"| {row['case']} | {row['carbon_reduction']:.2%} | "
            f"**{row['violations_after_timely_release']}** | "
            f"{row['deadline_violations'] - row['violations_after_timely_release']} |"
        )
    lines += [
        "",
        "**The inverted-forecast row is the result to read.** A forecast that actively sends",
        "jobs to the dirtiest hours turns the saving *negative* and leaves the deadline",
        "guarantee untouched, because the Deadline Safety Guard never consults the optimiser.",
        "",
        'The two violation columns are kept apart deliberately. "Guard released late" is the',
        'scheduler\'s responsibility and is the number that must be zero. "Blocked by capacity"',
        "counts jobs the guard released on time into a cluster with no room for them — a",
        "dispatch failure, which `schedule/dispatch.py` insists is not a deadline violation,",
        "because folding it in would make the zero-violation claim a statement about someone",
        "else's infrastructure.",
        "",
        "## Sensitivity (T6.5)",
        "",
        "| Parameter | Value | Carbon reduction | Guard released late |",
        "|---|---|---|---|",
    ]
    for row in sensitivity_rows:
        lines.append(
            f"| {row['dimension']} | {row['value']} | {row['carbon_reduction']:.2%} | "
            f"{row['violations_after_timely_release']} |"
        )

    baseline_row = next(
        (r for r in sensitivity_rows if r["dimension"] == "baseline"), {"carbon_reduction": 0}
    )
    spread = [r["carbon_reduction"] for r in sensitivity_rows]
    lines += [
        "",
        f"Across every parameter varied, carbon reduction ranges "
        f"**{min(spread):.2%} to {max(spread):.2%}** against a baseline of "
        f"{baseline_row['carbon_reduction']:.2%}, and deadline violations stay at "
        f"{max(r['violations_after_timely_release'] for r in sensitivity_rows)} throughout.",
        "",
        "## Figures",
        "",
        "- `dispatch_timeline.png`",
        "- `savings_vs_slack.png`",
        "- `violations_vs_error.png`",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
