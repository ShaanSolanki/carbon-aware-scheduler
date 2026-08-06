"""Prometheus metrics (CONVENTIONS §6).

One module for every metric in the system, so that names and label sets are
visible together rather than scattered across the packages that emit them. The
minimum set the conventions require is declared here as it is implemented;
`cas_solver_duration_seconds`, `cas_deadline_violations_total` and the rest arrive
with Phases 3-5.

Metric objects are module-level singletons because the default Prometheus registry
is process-global and registering the same name twice raises. Tests read values
through `REGISTRY.get_sample_value(...)` rather than constructing their own, which
also checks the label names are what a dashboard would query.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# M1 — collector
# ---------------------------------------------------------------------------

COLLECTOR_POLLS = Counter(
    "cas_collector_polls_total",
    "Region polls attempted, by source and outcome.",
    ["source", "status"],
)

COLLECTOR_LAG = Gauge(
    "cas_collector_lag_seconds",
    "Age of the newest stored observation for a series.",
    ["region", "source"],
)

COLLECTOR_ROWS = Counter(
    "cas_collector_rows_written_total",
    "Rows inserted or corrected, by table.",
    ["table"],
)
"""Not in the original metric list, added because `polls_total` cannot express the
failure it catches: a source that answers 200 with an empty body polls
successfully forever while the database stops growing. Rows written is the signal
that separates "working" from "responding"."""

FORECAST_REQUESTS = Counter(
    "cas_forecast_requests_total",
    "Forecast requests by region and outcome (cache_hit / computed / degraded).",
    ["region", "outcome"],
)
"""`degraded` is a separate outcome from `computed` on purpose: a rising degraded count
means the service is answering with the no-weather variant, which is a different accuracy
than the one whoever reads the number is expecting (T2.5)."""

INTENSITY_TIER = Counter(
    "cas_intensity_tier_total",
    "Intensity reads by the degradation tier that served them (ARCHITECTURE §11).",
    ["region", "tier"],
)
"""Not telemetry for its own sake. A results table built on profile-filled points is
a claim about a grid nobody observed, so which tier answered has to be countable —
and a rising `profile` count is the signal that a reported number is drifting away
from measurement (CONVENTIONS §10)."""

# ---------------------------------------------------------------------------
# M3 — admission
# ---------------------------------------------------------------------------

JOB_ADMISSIONS = Counter(
    "cas_job_admissions_total",
    "Submissions by outcome and, when rejected, by reason.",
    ["outcome", "reason"],
)
"""Rejections are labelled by reason because the thesis has to be able to state them.
"Zero deadline violations" reads very differently beside a large pile of rejections, and
a system that achieves the former by quietly doing the latter has not solved anything —
so the two numbers must be reportable together (ARCHITECTURE §5)."""

JOB_MARGIN = Histogram(
    "cas_job_margin_seconds",
    "Safety margin applied at admission, in seconds.",
    buckets=(900, 1800, 3600, 7200, 10800, 14400),
)
"""The margin is a reported thesis parameter, so its *distribution* matters, not just its
formula. A histogram piled entirely at the 14400s bucket means every job is getting
`MAX_MARGIN` — the forecast is unreachable or uncalibrated — and the scheduler has lost
most of its room to move work without anything else failing (D-027)."""

# ---------------------------------------------------------------------------
# M4 — solver
# ---------------------------------------------------------------------------

SOLVER_DURATION = Histogram(
    "cas_solver_duration_seconds",
    "Wall time of a CP-SAT solve.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)
"""Bucketed around the 2s p95 target T3.8 measures against, with room either side. The
buckets are the target, so moving them later would quietly move the goalposts."""

SOLVER_RUNS = Counter(
    "cas_solver_runs_total",
    "Solves by CP-SAT status (OPTIMAL / FEASIBLE / INFEASIBLE / UNKNOWN).",
    ["status"],
)
"""Every status is counted separately because they mean genuinely different things.
`FEASIBLE` is a good plan that ran out of time to prove itself; `INFEASIBLE` is a bug or a
capacity crisis; `UNKNOWN` is a timeout with nothing found. A single success/failure
counter would collapse the one distinction an operator most needs."""

SCHEDULER_TICKS = Counter(
    "cas_scheduler_ticks_total",
    "Re-optimisation ticks by outcome.",
    ["outcome"],
)
"""`skipped_locked` is a normal outcome — two schedulers running is a supported
configuration and one of them skipping is the lock working. `no_forecast` is not: it means
the queue is being left to first-come-first-served, which is the baseline this project
argues against, so a rising count is the signal that the carbon result is quietly
degrading (ARCHITECTURE §11)."""

# ---------------------------------------------------------------------------
# M5 — Deadline Safety Guard
# ---------------------------------------------------------------------------

GUARD_TICKS = Counter(
    "cas_guard_ticks_total",
    "Guard ticks by outcome (clean / forced / violation / error).",
    ["outcome"],
)

GUARD_FORCED_DISPATCHES = Counter(
    "cas_guard_forced_dispatches_total",
    "Jobs released by the guard because their slack ran out, by executor acceptance.",
    ["accepted"],
)
"""A forced dispatch is the guard working, not the system failing — it means a job reached
its bound before a cleaner window arrived. But a *rising* rate means margins are too wide
or deadlines too tight for the scheduler to find anything, and the carbon result is
collapsing towards first-come-first-served without any component reporting an error."""

GUARD_INVARIANT_VIOLATIONS = Counter(
    "cas_guard_invariant_violations_total",
    "Jobs found QUEUED or SCHEDULED past latest_safe_start after the guard's dispatch pass.",
)
"""**This must stay at zero.** It is the single number behind the project's central claim,
so it is a counter rather than a log line: a log can be missed, a counter is queryable and
a test can assert on it (ARCHITECTURE §7, T3.9)."""

# ---------------------------------------------------------------------------
# M6 — dispatch
# ---------------------------------------------------------------------------

DISPATCH_ATTEMPTS = Counter(
    "cas_dispatch_attempts_total",
    "Dispatch attempts by outcome. Retries are counted individually.",
    ["outcome"],
)
"""Counted **separately from deadline violations**, and that separation is the point
(RESULTS-CONTRACT §5). A scheduler that released every job on time into an executor
refusing all of them would score a perfect deadline record while running nothing, so the
thesis has to be able to report the two numbers side by side."""

DISPATCH_FAILURES = Counter(
    "cas_dispatch_failures_total",
    "Jobs the executor would not take after every retry.",
)

#: Emitted when a poll is refused because the source's breaker is open. Kept
#: distinct from `failed` so a dashboard can tell "the source is down" from "we
#: stopped asking", which are different operational situations.
STATUS_SKIPPED = "skipped_breaker_open"
STATUS_OK = "ok"
STATUS_SOURCE_FAILED = "source_failed"
STATUS_STORE_FAILED = "store_failed"
