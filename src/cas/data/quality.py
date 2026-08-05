"""Data quality checks (T1.7, M1).

Runs before training and before evaluation, and is designed to be used as a **CI
gate**: it exits non-zero below a coverage threshold. That matters more than it
sounds. A forecast model trained over a series with a three-day hole will train
happily, validate happily, and be quietly wrong about exactly the periods it never
saw — and nothing downstream looks broken. The gate is what makes that a build
failure instead of a thesis result.

Five checks, each answering a question that could otherwise be assumed:

* **coverage** — what fraction of the expected periods exist at all
* **gaps** — where the missing ones are, and how long each hole is
* **outliers** — values a rolling window says are implausible
* **duplicates** — must be zero, and it is a real check rather than a formality:
  the natural key makes duplicates impossible, so a non-zero count means the schema
  changed under us
* **staleness** — how far behind real time the newest period is

Outliers are **reported, never removed.** A 700 gCO₂/kWh half-hour in a UK winter
evening is real; the check exists to make a human look, not to quietly delete
inconvenient data (CONVENTIONS §7 — never delete raw observations).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.tables import CarbonIntensityRow
from cas.core.timeutil import ensure_utc, utcnow

log = get_logger(__name__)

#: Native settlement-period length, and the grid coverage is measured against
#: (ARCHITECTURE §4).
PERIOD_MINUTES = 30

#: Absolute z-score above which a value is flagged. 4 is deliberately loose: the
#: intent is "look at this", and a tighter threshold on a genuinely volatile series
#: produces a list nobody reads.
OUTLIER_Z = 4.0

#: Rolling window for the outlier baseline, in periods. 48 = one day, so a value is
#: compared against its own day rather than against a two-year mean that no single
#: hour resembles.
OUTLIER_WINDOW = 48

#: Coverage below this fails the gate. 98% over two years still allows ~14 days
#: missing, which is generous — tighten it once a region's real coverage is known.
DEFAULT_MIN_COVERAGE = 0.98

#: Newest period older than this is stale. Two settlement periods of slack, so a
#: collector that has simply not ticked yet is not reported as broken.
DEFAULT_MAX_STALENESS_H = 3.0


@dataclass(frozen=True)
class Gap:
    start: str
    end: str
    missing_periods: int
    duration_h: float


@dataclass(frozen=True)
class Outlier:
    ts: str
    value: float
    rolling_mean: float
    z: float


@dataclass
class QualityReport:
    """The answer, serialisable as it stands — `eval/reports/eda/coverage.json`."""

    region: str
    source: str | None
    generated_at: str
    first_period: str | None
    last_period: str | None
    expected_periods: int
    actual_periods: int
    coverage: float
    estimated_periods: int
    estimated_fraction: float
    duplicate_keys: int
    staleness_h: float | None
    stale: bool
    min_intensity: float | None
    max_intensity: float | None
    mean_intensity: float | None
    gaps: list[Gap] = field(default_factory=list)
    outliers: list[Outlier] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Whether this is fit to train or evaluate on.

        Duplicates are a hard failure regardless of coverage: they mean the natural
        key is no longer doing its job, and every aggregate computed afterwards is
        suspect.
        """
        return (
            self.coverage >= self.thresholds.get("min_coverage", DEFAULT_MIN_COVERAGE)
            and self.duplicate_keys == 0
            and not self.stale
        )

    @property
    def failures(self) -> list[str]:
        """Why the gate failed, in an operator's terms.

        The no-data case returns early and on its own. Listing "coverage 0.0000
        below the floor" and "newest period is unknown hours old" underneath it
        would be three symptoms of one condition, and the useful sentence is the
        first one.
        """
        if self.actual_periods == 0:
            return ["no observations stored for this region and range — run `cas backfill`"]

        reasons: list[str] = []
        floor = self.thresholds.get("min_coverage", DEFAULT_MIN_COVERAGE)
        if self.coverage < floor:
            reasons.append(f"coverage {self.coverage:.4f} below the {floor:.4f} floor")
        if self.duplicate_keys:
            reasons.append(f"{self.duplicate_keys} duplicate natural key(s) — schema regression")
        if self.stale and self.staleness_h is not None:
            reasons.append(f"newest period is {self.staleness_h:.1f}h old")
        return reasons

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8", newline="\n")
        return path


async def assess(
    session: AsyncSession,
    region: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    source: str | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    max_staleness_h: float = DEFAULT_MAX_STALENESS_H,
    outlier_z: float = OUTLIER_Z,
    now: datetime | None = None,
) -> QualityReport:
    """Assess one region's stored carbon series.

    `start`/`end` default to the stored extent, so the common case — "is what we
    have any good?" — needs no arguments. Passing them asks a different and equally
    useful question: "is the range I am about to train on complete?", which a
    default-extent check can never answer, because a series that stops early looks
    fully covered when it defines its own bounds.
    """
    moment = ensure_utc(now) if now is not None else utcnow()
    period = timedelta(minutes=PERIOD_MINUTES)

    extent = await _extent(session, region, source)
    if extent is None:
        log.warning("quality.no_data", region=region, source=source)
        return _empty_report(region, source, moment, min_coverage, max_staleness_h)

    stored_first, stored_last = extent
    window_start = ensure_utc(start, name="start") if start else stored_first
    # Half-open: the last stored period starts at `stored_last`, so the range it
    # occupies ends one period later.
    window_end = ensure_utc(end, name="end") if end else stored_last + period

    rows = await _series(session, region, source, window_start, window_end)
    expected = max(0, int((window_end - window_start) / period))
    actual = len(rows)

    values = [value for _, value, _ in rows]
    estimated = sum(1 for _, _, is_estimated in rows if is_estimated)

    report = QualityReport(
        region=region,
        source=source,
        generated_at=moment.isoformat(),
        first_period=rows[0][0].isoformat() if rows else None,
        last_period=rows[-1][0].isoformat() if rows else None,
        expected_periods=expected,
        actual_periods=actual,
        coverage=(actual / expected) if expected else 0.0,
        estimated_periods=estimated,
        estimated_fraction=(estimated / actual) if actual else 0.0,
        duplicate_keys=await _duplicate_keys(session, region),
        staleness_h=(moment - stored_last).total_seconds() / 3600.0,
        stale=False,  # set below, once staleness is known
        min_intensity=min(values) if values else None,
        max_intensity=max(values) if values else None,
        mean_intensity=(sum(values) / len(values)) if values else None,
        gaps=_find_gaps([ts for ts, _, _ in rows], period),
        outliers=_find_outliers(rows, outlier_z),
        thresholds={
            "min_coverage": min_coverage,
            "max_staleness_h": max_staleness_h,
            "outlier_z": outlier_z,
        },
    )
    report.stale = (report.staleness_h or 0.0) > max_staleness_h

    log.info(
        "quality.assessed",
        region=region,
        coverage=round(report.coverage, 6),
        gaps=len(report.gaps),
        outliers=len(report.outliers),
        duplicates=report.duplicate_keys,
        staleness_h=round(report.staleness_h or 0.0, 2),
        passed=report.passed,
    )
    return report


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _find_gaps(timestamps: list[datetime], period: timedelta) -> list[Gap]:
    """Every run of missing periods, with its duration.

    A count of missing periods alone is not actionable: 48 missing periods spread as
    48 single holes is a flaky collector, and the same 48 in one block is a day the
    source was down. Those call for different responses, so the gaps are reported
    individually.
    """
    gaps: list[Gap] = []
    for index in range(1, len(timestamps)):
        previous, current = timestamps[index - 1], timestamps[index]
        delta = current - previous
        if delta <= period:
            continue
        missing = int(delta / period) - 1
        gaps.append(
            Gap(
                start=(previous + period).isoformat(),
                end=current.isoformat(),
                missing_periods=missing,
                duration_h=round(missing * period.total_seconds() / 3600.0, 3),
            )
        )
    return gaps


def _find_outliers(
    rows: list[tuple[datetime, float, bool]], threshold: float, window: int = OUTLIER_WINDOW
) -> list[Outlier]:
    """Values a rolling window finds implausible. **Reported, never removed.**

    The baseline is the surrounding day rather than the whole series: UK intensity
    varies by a factor of three within a day, so a global mean would flag every
    winter evening and miss a genuinely broken reading in summer.
    """
    outliers: list[Outlier] = []
    values = [value for _, value, _ in rows]

    for index, (ts, value, _) in enumerate(rows):
        lo = max(0, index - window // 2)
        hi = min(len(values), index + window // 2 + 1)
        # Exclude the point itself: a value included in its own baseline pulls the
        # mean toward itself and hides exactly the spike being looked for.
        neighbours = values[lo:index] + values[index + 1 : hi]
        if len(neighbours) < window // 2:
            continue

        mean = sum(neighbours) / len(neighbours)
        variance = sum((n - mean) ** 2 for n in neighbours) / len(neighbours)
        std = variance**0.5
        if std <= 0:
            continue

        z = (value - mean) / std
        if abs(z) >= threshold:
            outliers.append(
                Outlier(
                    ts=ts.isoformat(),
                    value=value,
                    rolling_mean=round(mean, 3),
                    z=round(z, 3),
                )
            )
    return outliers


async def _duplicate_keys(session: AsyncSession, region: str) -> int:
    """Count natural keys appearing more than once.

    The primary key makes this impossible, which is the point: a non-zero result
    means the schema is not what the code believes, and every aggregate computed
    afterwards is suspect. Cheap to check, catastrophic to assume.
    """
    grouped = (
        select(func.count().label("n"))
        .where(CarbonIntensityRow.region == region)
        .group_by(CarbonIntensityRow.region, CarbonIntensityRow.ts, CarbonIntensityRow.source)
        .having(func.count() > 1)
        .subquery()
    )
    total = await session.execute(select(func.coalesce(func.sum(grouped.c.n), 0)))
    return int(total.scalar_one())


async def _extent(
    session: AsyncSession, region: str, source: str | None
) -> tuple[datetime, datetime] | None:
    stmt = select(func.min(CarbonIntensityRow.ts), func.max(CarbonIntensityRow.ts)).where(
        CarbonIntensityRow.region == region
    )
    if source is not None:
        stmt = stmt.where(CarbonIntensityRow.source == source)
    first, last = (await session.execute(stmt)).one()
    if first is None or last is None:
        return None
    return ensure_utc(first), ensure_utc(last)


async def _series(
    session: AsyncSession, region: str, source: str | None, start: datetime, end: datetime
) -> list[tuple[datetime, float, bool]]:
    stmt = (
        select(
            CarbonIntensityRow.ts,
            CarbonIntensityRow.intensity_gco2_kwh,
            CarbonIntensityRow.is_estimated,
        )
        .where(
            CarbonIntensityRow.region == region,
            CarbonIntensityRow.ts >= start,
            CarbonIntensityRow.ts < end,
        )
        .order_by(CarbonIntensityRow.ts)
    )
    if source is not None:
        stmt = stmt.where(CarbonIntensityRow.source == source)
    return [
        (ensure_utc(ts), float(value), bool(is_estimated))
        for ts, value, is_estimated in (await session.execute(stmt)).all()
    ]


def _empty_report(
    region: str,
    source: str | None,
    moment: datetime,
    min_coverage: float,
    max_staleness_h: float,
) -> QualityReport:
    """No data is a failure, not a vacuous pass.

    Zero coverage against a zero expectation is arithmetically 100%, and reporting
    that would let an empty database sail through the gate it exists to guard.
    """
    return QualityReport(
        region=region,
        source=source,
        generated_at=moment.isoformat(),
        first_period=None,
        last_period=None,
        expected_periods=0,
        actual_periods=0,
        coverage=0.0,
        estimated_periods=0,
        estimated_fraction=0.0,
        duplicate_keys=0,
        staleness_h=None,
        stale=True,
        min_intensity=None,
        max_intensity=None,
        mean_intensity=None,
        thresholds={
            "min_coverage": min_coverage,
            "max_staleness_h": max_staleness_h,
            "outlier_z": OUTLIER_Z,
        },
    )
