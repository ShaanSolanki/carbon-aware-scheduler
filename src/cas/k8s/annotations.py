"""Reading a Kubernetes Job's carbon-aware annotations (T4.2, ARCHITECTURE §9).

The opt-in surface of the whole system. A Job carrying `cas.io/deadline` is handed to the
scheduler; a Job without it is left completely alone.

**Nothing in this module raises on bad input.** Every parse returns a value or `None`, and
the caller admits the Job either way. That is not defensive habit — it is the central
safety property of an admission webhook. This code runs inside the API server's write path
for every matching Job in the cluster, and a rejection there stops someone's workload from
being created at all. **Breaking a cluster over a typo in an opt-in annotation is not a
trade anyone would accept**, and no carbon saving is worth it. A malformed annotation gets
a warning and the Job runs normally, exactly as if the annotation had never been written.

Resource totals follow Kubernetes' own rule rather than a simplification: regular
containers *add up* because they run together, while init containers run one at a time, so
their contribution is the largest single one. Summing everything would over-reserve for any
Job with an init container and quietly shrink the schedulable window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from cas.core.logging import get_logger

log = get_logger(__name__)

PREFIX = "cas.io"

#: The one annotation that opts a Job in. Absent means "not ours".
DEADLINE = f"{PREFIX}/deadline"
REGION = f"{PREFIX}/region"
REGION_FLEXIBLE = f"{PREFIX}/region-flexible"
INPUT_DATA_GB = f"{PREFIX}/input-data-gb"
ENERGY_KWH = f"{PREFIX}/energy-kwh"

#: Written back by the controller (T4.3), never read as input.
SCHEDULED_SLOT = f"{PREFIX}/scheduled-slot"
CO2_AVOIDED_G = f"{PREFIX}/co2-avoided-g"
JOB_ID = f"{PREFIX}/job-id"

#: `90m`, `9h`, `1h30m`, `2d`. Kubernetes users write durations this way everywhere else,
#: so accepting an absolute RFC3339 timestamp *only* would be the surprising choice.
_DURATION = re.compile(
    r"^(?:(?P<days>\d+)d)?(?:(?P<hours>\d+)h)?(?:(?P<minutes>\d+)m)?(?:(?P<seconds>\d+)s)?$"
)

_CPU_SUFFIX = {"m": 0.001, "": 1.0}
_MEM_SUFFIX = {
    "Ki": 1 / 1024**2,
    "Mi": 1 / 1024,
    "Gi": 1.0,
    "Ti": 1024.0,
    "K": 1e3 / 1024**3,
    "M": 1e6 / 1024**3,
    "G": 1e9 / 1024**3,
    "T": 1e12 / 1024**3,
    "": 1 / 1024**3,
}


@dataclass(frozen=True)
class JobRequest:
    """What a Job's annotations and pod template say it needs."""

    deadline: datetime
    duration_est_s: int
    cpu_cores: float
    mem_gb: float
    region: str | None = None
    region_flexible: bool = False
    input_data_gb: float = 0.0
    energy_estimate_kwh: float | None = None
    #: `namespace/name`, so the controller can find the Job again.
    external_ref: str = ""


def parse_deadline(raw: str, *, now: datetime) -> datetime | None:
    """An RFC3339 instant or a relative duration. `None` if it is neither.

    Relative durations are resolved against `now` — the moment of admission — because that
    is when the user asked. Resolving them later, at first schedule, would silently extend
    every deadline by however long the scheduler took to notice the Job.
    """
    text = raw.strip()
    if not text:
        return None

    relative = parse_duration(text)
    if relative is not None:
        return now + relative

    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    # A bare local timestamp is ambiguous by hours, and for this system that is the
    # difference between a met deadline and a missed one (ARCHITECTURE §4).
    return parsed if parsed.tzinfo is not None else None


def parse_duration(text: str) -> timedelta | None:
    """`90m`, `9h`, `1h30m`, `2d` as a timedelta. `None` if it is not one.

    Public because `cas submit` takes durations on the command line and must accept exactly
    the syntax the Kubernetes annotations do. Two parsers for one syntax would be two
    chances for them to drift apart, and the drift would show up as a deadline meaning
    something different depending on how the job was submitted.
    """
    match = _DURATION.fullmatch(text)
    if match is None or not any(match.groupdict().values()):
        return None
    parts = {unit: int(value) for unit, value in match.groupdict().items() if value}
    return timedelta(**parts)


def parse_job(
    manifest: dict[str, Any], *, now: datetime, namespace: str = ""
) -> tuple[JobRequest | None, list[str]]:
    """Build a `JobRequest` from a Job manifest. Returns `(request, warnings)`.

    `(None, [])` means the Job is not annotated and should be left untouched.
    `(None, [reason])` means it opted in but the annotation could not be used — the caller
    admits it unchanged and surfaces the warning.
    """
    metadata = manifest.get("metadata") or {}
    annotations = metadata.get("annotations") or {}
    raw_deadline = annotations.get(DEADLINE)

    if raw_deadline is None:
        return None, []

    warnings: list[str] = []
    deadline = parse_deadline(str(raw_deadline), now=now)
    if deadline is None:
        return None, [
            f"{DEADLINE}={raw_deadline!r} is neither an RFC3339 timestamp with an offset "
            "nor a duration like '9h' or '90m'; the Job was admitted unchanged and will "
            "run immediately"
        ]
    if deadline <= now:
        return None, [
            f"{DEADLINE}={raw_deadline!r} resolves to {deadline.isoformat()}, which is not "
            "in the future; the Job was admitted unchanged and will run immediately"
        ]

    spec = manifest.get("spec") or {}
    pod_spec = ((spec.get("template") or {}).get("spec")) or {}
    cpu_cores, mem_gb = pod_resources(pod_spec)

    name = metadata.get("name") or metadata.get("generateName") or "<unnamed>"
    ns = metadata.get("namespace") or namespace or "default"

    duration_s = _positive_int(annotations.get(f"{PREFIX}/duration-est-s"), warnings)
    if duration_s is None:
        # Kubernetes never tells us how long a Job will take, and guessing high wastes the
        # window while guessing low risks the deadline. `activeDeadlineSeconds` is the only
        # runtime bound the user ever states, so it is the honest fallback; failing that,
        # a documented default that the thesis reports.
        active = spec.get("activeDeadlineSeconds")
        duration_s = int(active) if isinstance(active, int) and active > 0 else DEFAULT_DURATION_S
        warnings.append(
            f"no {PREFIX}/duration-est-s on {ns}/{name}; assuming {duration_s}s"
            + (" from activeDeadlineSeconds" if active else " (default)")
        )

    return (
        JobRequest(
            deadline=deadline,
            duration_est_s=duration_s,
            cpu_cores=cpu_cores,
            mem_gb=mem_gb,
            region=_clean(annotations.get(REGION)),
            region_flexible=_parse_bool(annotations.get(REGION_FLEXIBLE), warnings),
            input_data_gb=_positive_float(annotations.get(INPUT_DATA_GB), warnings) or 0.0,
            energy_estimate_kwh=_positive_float(annotations.get(ENERGY_KWH), warnings),
            external_ref=f"{ns}/{name}",
        ),
        warnings,
    )


#: Assumed runtime when neither an annotation nor `activeDeadlineSeconds` says otherwise.
#: A stated assumption (RESULTS-CONTRACT §4), not a measurement.
DEFAULT_DURATION_S = 3600


#: Annotations that mean something on a CronJob and must reach each Job it creates.
PROPAGATED = (
    DEADLINE,
    REGION,
    REGION_FLEXIBLE,
    INPUT_DATA_GB,
    ENERGY_KWH,
    f"{PREFIX}/duration-est-s",
)


def cronjob_propagation(manifest: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Annotations to copy from a CronJob down onto the Jobs it creates.

    Returns `({}, [])` when the CronJob is not annotated.

    **Kubernetes does not propagate a CronJob's own annotations to its Jobs** — only
    `spec.jobTemplate.metadata` is inherited. So a user who annotates the CronJob, which is
    the obvious thing to do, gets a CronJob that looks scheduled and Jobs that are not.
    Copying them down is the whole of this feature.

    CronJobs are the highest-value case this project has: nightly backups, scheduled test
    suites and report builds are the most deferrable workloads that exist, and they are
    exactly the ones nobody is watching at 3am. Worth saying so in the thesis'
    applications section.
    """
    metadata = manifest.get("metadata") or {}
    annotations = metadata.get("annotations") or {}
    if DEADLINE not in annotations:
        return {}, []

    warnings: list[str] = []
    raw = str(annotations[DEADLINE]).strip()
    if parse_duration(raw) is None:
        # An absolute timestamp on a *recurring* schedule is almost certainly a mistake:
        # the first invocation might meet it and every later one is already past it. The
        # Job webhook will refuse each of those individually, so nothing breaks — but the
        # user deserves to hear it once, here, rather than discovering it tomorrow.
        warnings.append(
            f"{DEADLINE}={raw!r} on a CronJob is an absolute time, so only the first "
            "invocation can meet it. A duration like '6h' is interpreted per-invocation "
            "and is almost certainly what was meant."
        )

    return {key: str(annotations[key]) for key in PROPAGATED if key in annotations}, warnings


def pod_resources(pod_spec: dict[str, Any]) -> tuple[float, float]:
    """Effective CPU cores and memory GB for a pod, by Kubernetes' own rule.

    Regular containers run concurrently, so their requests **add**. Init containers run
    sequentially, so their contribution is the **largest single one**, not the sum. The
    effective request is the greater of the two.

    Getting this wrong is not academic: summing init containers over-reserves for any Job
    that has one, and an over-reserved job is harder to place, so it lands in a worse slot
    and the carbon result quietly degrades.
    """
    containers = pod_spec.get("containers") or []
    init_containers = pod_spec.get("initContainers") or []

    cpu_sum = sum(_container_cpu(c) for c in containers)
    mem_sum = sum(_container_mem(c) for c in containers)
    cpu_init = max((_container_cpu(c) for c in init_containers), default=0.0)
    mem_init = max((_container_mem(c) for c in init_containers), default=0.0)

    # A pod with no requests at all is legal in Kubernetes; treating it as needing nothing
    # would let the solver pack unlimited copies into one slot.
    return max(cpu_sum, cpu_init, MIN_CPU_CORES), max(mem_sum, mem_init, MIN_MEM_GB)


#: Floors for a pod that declares no requests. Small, but non-zero — zero would make the
#: capacity constraint meaningless for exactly the Jobs least likely to have been sized.
MIN_CPU_CORES = 0.1
MIN_MEM_GB = 0.125


def _container_cpu(container: dict[str, Any]) -> float:
    return parse_cpu(_request(container, "cpu")) or 0.0


def _container_mem(container: dict[str, Any]) -> float:
    return parse_memory(_request(container, "memory")) or 0.0


def _request(container: dict[str, Any], key: str) -> str | None:
    resources = container.get("resources") or {}
    requests = resources.get("requests") or {}
    value = requests.get(key)
    if value is None:
        # Kubernetes defaults a missing request to the limit, so honouring limits here
        # matches what the scheduler will actually reserve.
        value = (resources.get("limits") or {}).get(key)
    return None if value is None else str(value)


def parse_cpu(raw: str | None) -> float | None:
    """Kubernetes CPU quantity to cores. `500m` is half a core."""
    if raw is None:
        return None
    text = raw.strip()
    suffix = "m" if text.endswith("m") else ""
    try:
        value = float(text.removesuffix("m"))
    except ValueError:
        return None
    return value * _CPU_SUFFIX[suffix] if value >= 0 else None


def parse_memory(raw: str | None) -> float | None:
    """Kubernetes memory quantity to gibibytes.

    Both suffix families are handled because both appear in real manifests: `Gi` is
    binary, `G` is decimal, and they differ by about 7%. Treating them alike would
    misreport memory by that much on every Job written the less common way.
    """
    if raw is None:
        return None
    text = raw.strip()
    for suffix in sorted(_MEM_SUFFIX, key=len, reverse=True):
        if suffix and text.endswith(suffix):
            try:
                value = float(text.removesuffix(suffix))
            except ValueError:
                return None
            return value * _MEM_SUFFIX[suffix] if value >= 0 else None
    try:
        return float(text) * _MEM_SUFFIX[""]
    except ValueError:
        return None


def _clean(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _parse_bool(value: object, warnings: list[str]) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0", ""}:
        return False
    warnings.append(f"{REGION_FLEXIBLE}={value!r} is not a boolean; treated as false")
    return False


def _positive_float(value: object, warnings: list[str]) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value))
    except ValueError:
        warnings.append(f"{value!r} is not a number; ignored")
        return None
    if parsed <= 0:
        warnings.append(f"{value!r} is not positive; ignored")
        return None
    return parsed


def _positive_int(value: object, warnings: list[str]) -> int | None:
    parsed = _positive_float(value, warnings)
    return None if parsed is None else int(parsed)
