"""Seeded synthetic workload traces (T6.1).

A trace is a week of job submissions: when each arrived, how long it runs, what it needs,
and when it is due. Both arms of the evaluation replay the *same* trace, so the only
difference between them is dispatch timing — which is the only way the comparison means
anything.

**Submissions cluster in working hours, and that clustering is the premise of the project**
(synopsis §3). Batch work is created by people, during the day, and the grid is dirtiest
during the day. If arrivals were uniform across the clock, roughly half of them would
already land in clean periods and there would be far less for a scheduler to win back. A
uniform trace would therefore understate the opportunity and misrepresent the workload, so
the clustering is explicit, parameterised, and reported.

**The slack distribution is a reported parameter, not a tuning knob** (RESULTS-CONTRACT §4).
It is fixed here, on stated grounds, before any result has been seen — because the headline
number moves with it, and a slack distribution chosen after seeing the results is not a
finding, it is a dial. T6.5 varies it deliberately and reports the sensitivity; nothing else
may.

Every number below is a stated assumption. None of it is measured from a real cluster,
because no real trace was available for this project — that limitation belongs in the
thesis, not hidden in a generator.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

#: Bumped when the *distribution* changes, never for a re-run. A committed trace and the
#: numbers computed from it must always agree, so a changed distribution gets a new name
#: (`week_v2`) rather than quietly different contents under the old one.
TRACE_VERSION = "week_v1"

SEED = 20260810


@dataclass(frozen=True)
class JobClass:
    """One kind of workload, with its stated parameters.

    `weight` is the share of submissions. `slack_h` is the *range* of deadline slack, drawn
    uniformly — uniform rather than something shaped, because there is no empirical basis
    for a shape and inventing one would dress an assumption up as knowledge.
    """

    name: str
    weight: float
    duration_s: tuple[int, int]
    cores: tuple[float, float]
    mem_gb: tuple[float, float]
    slack_h: tuple[float, float]
    why: str


#: The five classes from the synopsis. Durations and resources are plausible rather than
#: measured; the point of the mix is that it spans the range from "hours of slack" to
#: "effectively none", because the saving comes entirely from the flexible end and a trace
#: without the tight end would be self-serving.
CLASSES = (
    JobClass(
        name="ml_training",
        weight=0.15,
        duration_s=(2 * 3600, 6 * 3600),
        cores=(8, 32),
        mem_gb=(16, 64),
        slack_h=(6.0, 24.0),
        why="Long runs, usually wanted 'by tomorrow' rather than now. The most deferrable "
        "class and the one with the most to gain.",
    ),
    JobClass(
        name="video_transcode",
        weight=0.15,
        duration_s=(1800, 3 * 3600),
        cores=(4, 16),
        mem_gb=(8, 32),
        slack_h=(2.0, 12.0),
        why="Variable length, moderate flexibility — a publishing deadline rather than an "
        "interactive one.",
    ),
    JobClass(
        name="etl",
        weight=0.25,
        duration_s=(900, 2 * 3600),
        cores=(2, 8),
        mem_gb=(4, 32),
        slack_h=(4.0, 18.0),
        why="Log and data pipelines feeding reports that are read the next morning. Short "
        "but generously deferrable, and numerous.",
    ),
    JobClass(
        name="db_backup",
        weight=0.15,
        duration_s=(1800, 2 * 3600),
        cores=(2, 4),
        mem_gb=(4, 16),
        slack_h=(1.0, 6.0),
        why="Must land within the backup window. Some flexibility, not much.",
    ),
    JobClass(
        name="ci",
        weight=0.30,
        duration_s=(300, 1800),
        cores=(2, 8),
        mem_gb=(4, 16),
        slack_h=(0.25, 2.0),
        why="High count, short, and close to interactive — somebody is waiting for the "
        "result. Included precisely because it is the class the scheduler can do least "
        "for; a trace without it would overstate the saving.",
    ),
)

#: Hourly arrival weights, **indexed by UTC hour**, Monday-Friday. Peaks mid-morning and
#: mid-afternoon, with a small overnight floor for scheduled and automated work.
#:
#: UTC rather than local because the whole system is UTC (ARCHITECTURE §4) and converting
#: here would silently make the trace region-dependent — the same trace replayed against
#: two regions has to be the same trace. For the UK in summer this puts arrivals an hour
#: earlier relative to the local working day than a British office would see; the effect on
#: the result is bounded by how much the intensity curve moves in an hour, and the arrival
#: profile is one of the things T6.5 varies anyway.
#:
#: Shaped by hand rather than fitted, because no real arrival trace was available. The
#: shape is what matters — daytime-heavy — not its exact form.
WEEKDAY_HOURS = (
    0.02,
    0.02,
    0.02,
    0.02,
    0.02,
    0.03,  # 00-05 overnight floor: cron, nightly pipelines
    0.04,
    0.06,
    0.09,
    0.11,
    0.10,
    0.08,  # 06-11 morning ramp, peak around 09-10
    0.06,
    0.07,
    0.09,
    0.09,
    0.07,
    0.05,  # 12-17 lunch dip, afternoon peak, tail off
    0.03,
    0.02,
    0.02,
    0.02,
    0.02,
    0.02,  # 18-23 evening
)

#: Weekends are quieter but not empty — automated work does not stop.
WEEKEND_SCALE = 0.35


@dataclass(frozen=True)
class TraceJob:
    """One submission. Serialised straight to JSON."""

    ref: str
    job_class: str
    submitted_at: str
    duration_est_s: int
    cpu_cores: float
    mem_gb: float
    deadline: str
    slack_h: float


def _pick_class(rng: random.Random) -> JobClass:
    return rng.choices(CLASSES, weights=[c.weight for c in CLASSES], k=1)[0]


def _arrival_weight(moment: datetime) -> float:
    weight = WEEKDAY_HOURS[moment.hour]
    # Monday is 0; 5 and 6 are the weekend.
    return weight * (WEEKEND_SCALE if moment.weekday() >= 5 else 1.0)


def generate(
    *,
    start: datetime,
    days: int = 7,
    jobs_per_day: int = 120,
    seed: int = SEED,
) -> list[TraceJob]:
    """A week of submissions, reproducible from `seed` alone.

    Arrival times are drawn by rejection sampling against `WEEKDAY_HOURS` rather than by
    bucketing per hour, so the within-hour distribution stays uniform and two runs with the
    same seed produce byte-identical output — which T6.2's determinism test depends on.
    """
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware; UTC everywhere (ARCHITECTURE §4)")

    rng = random.Random(seed)
    total = days * jobs_per_day
    horizon_s = days * 86400
    peak = max(WEEKDAY_HOURS)

    jobs: list[TraceJob] = []
    while len(jobs) < total:
        offset = rng.randrange(horizon_s)
        moment = start + timedelta(seconds=offset)
        if rng.random() > _arrival_weight(moment) / peak:
            continue

        spec = _pick_class(rng)
        duration = rng.randint(*spec.duration_s)
        slack_h = rng.uniform(*spec.slack_h)
        jobs.append(
            TraceJob(
                ref=f"{TRACE_VERSION}-{len(jobs):04d}",
                job_class=spec.name,
                submitted_at=moment.isoformat(),
                duration_est_s=duration,
                # Rounded: a cluster allocates whole-ish cores, and unrounded floats here
                # would put spurious precision into every downstream table.
                cpu_cores=round(rng.uniform(*spec.cores)),
                mem_gb=round(rng.uniform(*spec.mem_gb)),
                deadline=(moment + timedelta(seconds=duration, hours=slack_h)).isoformat(),
                slack_h=round(slack_h, 3),
            )
        )

    # Sorted by arrival, which is the order a scheduler sees them in. The rejection
    # sampling above produces them out of order.
    jobs.sort(key=lambda job: job.submitted_at)
    return [
        TraceJob(**{**asdict(job), "ref": f"{TRACE_VERSION}-{n:04d}"}) for n, job in enumerate(jobs)
    ]


def summarise(jobs: list[TraceJob]) -> dict[str, Any]:
    """Counts and distributions, for the trace README and the thesis appendix."""
    by_class: dict[str, int] = {}
    by_hour = [0] * 24
    slack = []
    for job in jobs:
        by_class[job.job_class] = by_class.get(job.job_class, 0) + 1
        by_hour[datetime.fromisoformat(job.submitted_at).hour] += 1
        slack.append(job.slack_h)

    slack.sort()
    return {
        "jobs": len(jobs),
        "by_class": by_class,
        "arrivals_by_hour": by_hour,
        "slack_h": {
            "min": round(slack[0], 2),
            "p25": round(slack[len(slack) // 4], 2),
            "median": round(slack[len(slack) // 2], 2),
            "p75": round(slack[3 * len(slack) // 4], 2),
            "max": round(slack[-1], 2),
            "mean": round(sum(slack) / len(slack), 2),
        },
        "total_compute_hours": round(sum(j.duration_est_s for j in jobs) / 3600, 1),
        # The share arriving 06:00-18:00. The premise of the project in one number: if this
        # were near 50% the workload would not be daytime-clustered at all.
        "daytime_share": round(sum(by_hour[6:18]) / len(jobs), 3),
    }


def write(path: Path, *, start: datetime, days: int = 7, jobs_per_day: int = 120) -> dict[str, Any]:
    """Generate and write the trace. Returns the summary."""
    jobs = generate(start=start, days=days, jobs_per_day=jobs_per_day)
    summary = summarise(jobs)

    document = {
        "version": TRACE_VERSION,
        "seed": SEED,
        "start": start.isoformat(),
        "days": days,
        "jobs_per_day": jobs_per_day,
        "generated_by": "cas.eval.trace.write",
        "summary": summary,
        "jobs": [asdict(job) for job in jobs],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys and a trailing newline so a regeneration produces no spurious diff.
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def load(path: Path) -> list[TraceJob]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return [TraceJob(**job) for job in document["jobs"]]


#: The trace's own clock origin. Fixed so the committed file never depends on when it was
#: generated — a trace whose contents changed with the wall clock could not be regenerated
#: identically, and every number derived from it would be unreproducible.
DEFAULT_START = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
