"""Cumulative results (T5.3, RESULTS-CONTRACT §3).

The numbers the dashboard shows and the thesis reports: total avoided, jobs attributed,
deadline violations, mean slack consumed, how often the saving came out negative, and the
same split per region.

**Three of these exist specifically to stop the headline number being read alone.**

* `deadline_violations` — a scheduler can always avoid carbon by ignoring deadlines. The
  claim is that this one does not, so the figure that proves it belongs next to the saving,
  not in a different section.
* `negative_jobs` — how often deferring made things *worse*. A total avoided figure with no
  loss count is a sum of wins.
* `rejected_jobs` — a scheduler can also reach a perfect record by refusing work. Reported
  from `job_events`, not from attribution, because rejected jobs never run and so never
  produce an attribution row at all.

Rollups are read from a maintained summary rather than aggregated over the whole table on
every request, and `verify` re-derives them the slow way so the two can be compared. The
fast path being wrong is a much worse failure than it being slow, so the check is a test
rather than a comment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import Float, Integer, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from cas.attribution.engine import Attribution
from cas.core.logging import get_logger
from cas.core.states import JobState
from cas.core.tables import AttributionRow, JobRow, StatsRollupRow

log = get_logger(__name__)


@dataclass(frozen=True)
class RegionStats:
    region: str
    jobs: int = 0
    avoided_gco2: float = 0.0
    actual_gco2: float = 0.0
    counterfactual_gco2: float = 0.0
    slack_consumed_h: float = 0.0
    negative_jobs: int = 0

    @property
    def mean_slack_h(self) -> float:
        return self.slack_consumed_h / self.jobs if self.jobs else 0.0

    @property
    def saving_share(self) -> float:
        """Avoided as a fraction of the counterfactual — the "X% reduction" figure.

        Derived rather than stored, so it can never disagree with the two numbers it comes
        from. Zero when nothing has run, rather than a division error.
        """
        return self.avoided_gco2 / self.counterfactual_gco2 if self.counterfactual_gco2 else 0.0


@dataclass(frozen=True)
class Stats:
    """The whole picture. `deadline_violations` must be zero."""

    jobs: int = 0
    avoided_gco2: float = 0.0
    actual_gco2: float = 0.0
    counterfactual_gco2: float = 0.0
    slack_consumed_h: float = 0.0
    negative_jobs: int = 0
    deadline_violations: int = 0
    rejected_jobs: int = 0
    by_region: tuple[RegionStats, ...] = field(default_factory=tuple)

    @property
    def mean_slack_h(self) -> float:
        return self.slack_consumed_h / self.jobs if self.jobs else 0.0

    @property
    def saving_share(self) -> float:
        return self.avoided_gco2 / self.counterfactual_gco2 if self.counterfactual_gco2 else 0.0

    @property
    def healthy(self) -> bool:
        return self.deadline_violations == 0


async def record(session: AsyncSession, attribution: Attribution) -> None:
    """Fold one attribution into the rollup.

    An upsert that **adds** to the running totals rather than recomputing them, so the cost
    of a new attribution does not grow with the number already stored.

    The caller must persist the attribution row and call this in the **same transaction**.
    Split across two, a crash between them leaves the rollup disagreeing with the rows it
    summarises — and the rollup is what the dashboard and the thesis read.
    """
    values = {
        "region": attribution.region,
        "jobs": 1,
        "avoided_gco2": attribution.avoided_gco2,
        "actual_gco2": attribution.actual_gco2,
        "counterfactual_gco2": attribution.counterfactual_gco2,
        "slack_consumed_h": attribution.slack_consumed_h,
        "negative_jobs": 1 if attribution.is_negative else 0,
    }
    statement = pg_insert(StatsRollupRow).values(**values)
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[StatsRollupRow.region],
            set_={
                "jobs": StatsRollupRow.jobs + 1,
                "avoided_gco2": StatsRollupRow.avoided_gco2 + attribution.avoided_gco2,
                "actual_gco2": StatsRollupRow.actual_gco2 + attribution.actual_gco2,
                "counterfactual_gco2": (
                    StatsRollupRow.counterfactual_gco2 + attribution.counterfactual_gco2
                ),
                "slack_consumed_h": (
                    StatsRollupRow.slack_consumed_h + attribution.slack_consumed_h
                ),
                "negative_jobs": StatsRollupRow.negative_jobs
                + (1 if attribution.is_negative else 0),
                "updated_at": func.now(),
            },
        )
    )


async def read(session: AsyncSession, *, now: datetime | None = None) -> Stats:
    """The current totals, from the rollup plus two live counts.

    Violations and rejections are counted live rather than rolled up, because both are
    *supposed* to be rare — a scan over a handful of rows is cheaper than the bookkeeping
    to maintain a counter for something that should never increment.
    """
    regions = await _regions(session)
    violations = await _violations(session, now=now)
    rejected = await _rejected(session)

    return Stats(
        jobs=sum(r.jobs for r in regions),
        avoided_gco2=sum(r.avoided_gco2 for r in regions),
        actual_gco2=sum(r.actual_gco2 for r in regions),
        counterfactual_gco2=sum(r.counterfactual_gco2 for r in regions),
        slack_consumed_h=sum(r.slack_consumed_h for r in regions),
        negative_jobs=sum(r.negative_jobs for r in regions),
        deadline_violations=violations,
        rejected_jobs=rejected,
        by_region=regions,
    )


async def _regions(session: AsyncSession) -> tuple[RegionStats, ...]:
    result = await session.execute(select(StatsRollupRow).order_by(StatsRollupRow.region))
    return tuple(
        RegionStats(
            region=row.region,
            jobs=row.jobs,
            avoided_gco2=row.avoided_gco2,
            actual_gco2=row.actual_gco2,
            counterfactual_gco2=row.counterfactual_gco2,
            slack_consumed_h=row.slack_consumed_h,
            negative_jobs=row.negative_jobs,
        )
        for row in result.scalars().all()
    )


async def _violations(session: AsyncSession, *, now: datetime | None) -> int:
    """Jobs that are live and past their bound, or that completed after their deadline.

    Two conditions because a violation can be caught in two states: still waiting when it
    should not be, or finished too late. Counting only the first would let a job that
    overran its deadline pass unrecorded.
    """
    live = await session.execute(
        select(func.count())
        .select_from(JobRow)
        .where(JobRow.state.in_([JobState.QUEUED, JobState.SCHEDULED]))
        .where(JobRow.latest_safe_start.is_not(None))
        .where(JobRow.latest_safe_start < (now or func.now()))
    )
    late = await session.execute(
        select(func.count())
        .select_from(JobRow)
        .where(JobRow.state == JobState.COMPLETED)
        .where(JobRow.completed_at.is_not(None))
        .where(JobRow.completed_at > JobRow.deadline)
    )
    return int(live.scalar_one()) + int(late.scalar_one())


async def _rejected(session: AsyncSession) -> int:
    result = await session.execute(
        select(func.count()).select_from(JobRow).where(JobRow.state == JobState.REJECTED)
    )
    return int(result.scalar_one())


async def verify(session: AsyncSession) -> tuple[Stats, Stats]:
    """`(rollup, recomputed)` — the fast path beside the slow truth.

    The DoD's invariant: cumulative avoided must equal the exact sum of per-job avoided,
    **including negatives**. Recomputing here rather than trusting the rollup is what makes
    that checkable, and a drift between the two means the rollup has silently been wrong
    for however long it has been drifting.
    """
    fast = await read(session)

    result = await session.execute(
        select(
            AttributionRow.region,
            func.count().cast(Integer),
            func.coalesce(func.sum(AttributionRow.avoided_gco2), 0.0).cast(Float),
            func.coalesce(func.sum(AttributionRow.actual_gco2), 0.0).cast(Float),
            func.coalesce(func.sum(AttributionRow.counterfactual_gco2), 0.0).cast(Float),
            func.coalesce(func.sum(AttributionRow.slack_consumed_h), 0.0).cast(Float),
            func.count().filter(AttributionRow.avoided_gco2 < 0).cast(Integer),
        )
        .group_by(AttributionRow.region)
        .order_by(AttributionRow.region)
    )
    regions = tuple(
        RegionStats(
            region=region,
            jobs=jobs,
            avoided_gco2=avoided,
            actual_gco2=actual,
            counterfactual_gco2=counterfactual,
            slack_consumed_h=slack,
            negative_jobs=negative,
        )
        for region, jobs, avoided, actual, counterfactual, slack, negative in result.all()
    )

    slow = Stats(
        jobs=sum(r.jobs for r in regions),
        avoided_gco2=sum(r.avoided_gco2 for r in regions),
        actual_gco2=sum(r.actual_gco2 for r in regions),
        counterfactual_gco2=sum(r.counterfactual_gco2 for r in regions),
        slack_consumed_h=sum(r.slack_consumed_h for r in regions),
        negative_jobs=sum(r.negative_jobs for r in regions),
        deadline_violations=fast.deadline_violations,
        rejected_jobs=fast.rejected_jobs,
        by_region=regions,
    )
    return fast, slow
