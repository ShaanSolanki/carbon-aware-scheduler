"""Exploratory data analysis and thesis figures (T1.8, RESULTS-CONTRACT §1).

These five artifacts are the motivation section of the thesis. The daily curve is
the figure that has to exist for the project to make sense at all: if UK intensity
did not swing by a large factor within a day, there would be nothing for a scheduler
to exploit and no thesis to write.

**The required statistic is the max-hour to min-hour ratio of mean intensity, per
region.** The synopsis claims "a factor of three or more". This module computes the
real number and reports it. If a region comes out at 1.4x, that is a finding — it is
the evidence behind the region recommendation (B2), and RESULTS-CONTRACT §1 says to
report it as 1.4x rather than quietly choosing a different statistic that flatters
the claim.

Two choices worth stating, because both affect a reported number:

**Estimated rows are excluded from every figure.** A profile-filled or
forecast-substituted value is our arithmetic, not an observation, and a motivation
figure built partly on modelled points would be arguing for the scheduler using
output the scheduler produced (D-017, T1.6).

**The ratio is computed over hour-of-day means, not over raw extremes.** The
loosest possible reading of "factor of three" is max-period over min-period, which
on two years of half-hourly data is a comparison of two outliers and would be a
much larger and much less honest number. Hour-of-day means are what a scheduler can
actually act on, since it chooses an hour to run in.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, quantiles

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.tables import CarbonIntensityRow
from cas.core.timeutil import ensure_utc

log = get_logger(__name__)

#: The claim from the synopsis this module exists to check.
SYNOPSIS_RATIO_CLAIM = 3.0

MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class HourStat:
    hour: int
    mean: float
    p25: float
    p50: float
    p75: float
    samples: int


@dataclass(frozen=True)
class SwingRatio:
    """The statistic RESULTS-CONTRACT §1 requires stated in the thesis."""

    ratio: float
    max_hour: int
    max_mean: float
    min_hour: int
    min_mean: float
    meets_synopsis_claim: bool
    claim: float = SYNOPSIS_RATIO_CLAIM

    def as_sentence(self) -> str:
        verdict = "supports" if self.meets_synopsis_claim else "does NOT support"
        return (
            f"{self.ratio:.2f}x between hour {self.max_hour:02d} "
            f"({self.max_mean:.1f} gCO2/kWh) and hour {self.min_hour:02d} "
            f"({self.min_mean:.1f}) — {verdict} the synopsis' "
            f"'factor of {self.claim:g} or more' claim"
        )


@dataclass(frozen=True)
class WithinDaySwing:
    """Per-day max/min intensity, summarised across days.

    A **different question** from `SwingRatio`, and it must not be presented as a
    second attempt at the same one. `SwingRatio` answers "does the *average* day
    swing by 3x?", which is what the synopsis claims and what RESULTS-CONTRACT §1
    requires reported. This answers "how much does a *given* day swing?", which is
    what bounds the saving a scheduler with a day of deadline slack can actually
    capture — it schedules tomorrow, not the average of two years.

    Pooling hour-of-day means across seasons cancels the swing: a January evening
    peak and a June midday trough land in different buckets and partly offset. The
    gap between the two numbers is itself the finding.
    """

    median: float
    p25: float
    p75: float
    days: int
    complete_days_only: bool = True


@dataclass
class RegionEDA:
    """Everything the figures and the coverage report need for one region."""

    region: str
    observations: int
    excluded_estimated: int
    first_period: str | None
    last_period: str | None
    by_hour: list[HourStat] = field(default_factory=list)
    by_weekday: dict[str, float] = field(default_factory=dict)
    by_month: dict[str, float] = field(default_factory=dict)
    swing: SwingRatio | None = None
    within_day: WithinDaySwing | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        if self.swing is not None:
            payload["swing_sentence"] = self.swing.as_sentence()
        return payload


async def analyse(
    session: AsyncSession,
    region: str,
    *,
    include_estimated: bool = False,
    start: datetime | None = None,
    end: datetime | None = None,
) -> RegionEDA:
    """Aggregate one region's stored series into the shapes the figures need.

    `include_estimated` defaults to False and should stay that way for anything
    reported. It exists so the effect of the exclusion can be measured and stated,
    not so it can be turned off for a nicer figure.
    """
    rows = await _rows(session, region, include_estimated, start, end)
    excluded = 0 if include_estimated else await _count_estimated(session, region, start, end)

    if not rows:
        log.warning("eda.no_data", region=region)
        return RegionEDA(
            region=region,
            observations=0,
            excluded_estimated=excluded,
            first_period=None,
            last_period=None,
        )

    by_hour = _hour_stats(rows)
    result = RegionEDA(
        region=region,
        observations=len(rows),
        excluded_estimated=excluded,
        first_period=rows[0][0].isoformat(),
        last_period=rows[-1][0].isoformat(),
        by_hour=by_hour,
        by_weekday=_grouped_means(rows, lambda ts: DAY_NAMES[ts.weekday()]),
        by_month=_grouped_means(rows, lambda ts: MONTH_NAMES[ts.month - 1]),
        swing=_swing(by_hour),
        within_day=_within_day_swing(rows),
    )

    log.info(
        "eda.analysed",
        region=region,
        observations=result.observations,
        excluded_estimated=excluded,
        swing_ratio=None if result.swing is None else round(result.swing.ratio, 3),
        within_day_median=None if result.within_day is None else round(result.within_day.median, 3),
    )
    return result


#: Periods a complete day must contain, at half-hourly storage granularity.
PERIODS_PER_DAY = 48


def _within_day_swing(rows: list[tuple[datetime, float]]) -> WithinDaySwing | None:
    """Max/min within each calendar day, summarised across days.

    Complete days only. A partial day's range is bounded by whichever hours happen
    to be present, so including one would report a smaller swing for a reason that
    has nothing to do with the grid.
    """
    by_day: dict[str, list[float]] = {}
    for ts, value in rows:
        by_day.setdefault(ts.date().isoformat(), []).append(value)

    ratios = [
        max(values) / min(values)
        for values in by_day.values()
        if len(values) == PERIODS_PER_DAY and min(values) > 0
    ]
    if len(ratios) < 4:
        return None

    p25, p50, p75 = _quartiles(ratios)
    return WithinDaySwing(median=p50, p25=p25, p75=p75, days=len(ratios))


def _swing(by_hour: list[HourStat]) -> SwingRatio | None:
    """Max-hour over min-hour mean intensity.

    Returns None rather than a ratio when the minimum is zero or negative: a
    division that produces infinity is not a finding, and a grid hour with a
    non-positive mean intensity is a data problem for T1.7 to report.
    """
    if not by_hour:
        return None
    hottest = max(by_hour, key=lambda stat: stat.mean)
    cleanest = min(by_hour, key=lambda stat: stat.mean)
    if cleanest.mean <= 0:
        log.warning("eda.non_positive_minimum", hour=cleanest.hour, mean=cleanest.mean)
        return None

    ratio = hottest.mean / cleanest.mean
    return SwingRatio(
        ratio=ratio,
        max_hour=hottest.hour,
        max_mean=hottest.mean,
        min_hour=cleanest.hour,
        min_mean=cleanest.mean,
        meets_synopsis_claim=ratio >= SYNOPSIS_RATIO_CLAIM,
    )


def _hour_stats(rows: list[tuple[datetime, float]]) -> list[HourStat]:
    """Mean and an interquartile band per hour of day.

    The band is the point of the daily-curve figure: a mean alone would suggest the
    swing is reliable, and the IQR is what shows whether an hour is *dependably*
    clean or merely clean on average. A scheduler acting on the mean of a
    wide-spread hour is gambling.
    """
    buckets: dict[int, list[float]] = {hour: [] for hour in range(24)}
    for ts, value in rows:
        buckets[ts.hour].append(value)

    stats: list[HourStat] = []
    for hour in range(24):
        values = buckets[hour]
        if not values:
            continue
        p25, p50, p75 = _quartiles(values)
        stats.append(
            HourStat(
                hour=hour,
                mean=mean(values),
                p25=p25,
                p50=p50,
                p75=p75,
                samples=len(values),
            )
        )
    return stats


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) < 4:
        # `quantiles` needs at least two points and is meaningless on three; the
        # median is still honest.
        median = sorted(values)[len(values) // 2]
        return median, median, median
    cuts = quantiles(values, n=4, method="inclusive")
    return cuts[0], cuts[1], cuts[2]


def _grouped_means(
    rows: list[tuple[datetime, float]], label_of: Callable[[datetime], str]
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for ts, value in rows:
        grouped.setdefault(label_of(ts), []).append(value)
    return {label: mean(values) for label, values in grouped.items()}


async def _rows(
    session: AsyncSession,
    region: str,
    include_estimated: bool,
    start: datetime | None,
    end: datetime | None,
) -> list[tuple[datetime, float]]:
    stmt = (
        select(CarbonIntensityRow.ts, CarbonIntensityRow.intensity_gco2_kwh)
        .where(CarbonIntensityRow.region == region)
        .order_by(CarbonIntensityRow.ts)
    )
    if not include_estimated:
        stmt = stmt.where(CarbonIntensityRow.is_estimated.is_(False))
    if start is not None:
        stmt = stmt.where(CarbonIntensityRow.ts >= ensure_utc(start, name="start"))
    if end is not None:
        stmt = stmt.where(CarbonIntensityRow.ts < ensure_utc(end, name="end"))
    return [(ensure_utc(ts), float(value)) for ts, value in (await session.execute(stmt)).all()]


async def _count_estimated(
    session: AsyncSession, region: str, start: datetime | None, end: datetime | None
) -> int:
    stmt = (
        select(func.count())
        .select_from(CarbonIntensityRow)
        .where(
            CarbonIntensityRow.region == region,
            CarbonIntensityRow.is_estimated.is_(True),
        )
    )
    if start is not None:
        stmt = stmt.where(CarbonIntensityRow.ts >= ensure_utc(start, name="start"))
    if end is not None:
        stmt = stmt.where(CarbonIntensityRow.ts < ensure_utc(end, name="end"))
    return int((await session.execute(stmt)).scalar_one())


async def regions_with_data(session: AsyncSession) -> list[str]:
    """Regions that actually have stored observations.

    So the comparison figure covers what exists rather than what is configured — a
    region in `.env` with no data would otherwise produce an empty line on the
    single most important motivation figure.
    """
    stmt = (
        select(CarbonIntensityRow.region)
        .where(CarbonIntensityRow.is_estimated.is_(False))
        .group_by(CarbonIntensityRow.region)
        .having(func.count() > 0)
        .order_by(CarbonIntensityRow.region)
    )
    return list((await session.execute(stmt)).scalars())


def write_summary(results: list[RegionEDA], path: Path) -> Path:
    """Write the EDA half of `eval/reports/eda/coverage.json`.

    Merged into the existing file rather than replacing it: T1.7 owns the coverage
    and gap sections of the same document, and the two commands are run
    independently.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, object] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except json.JSONDecodeError:
            log.warning("eda.replacing_unreadable_summary", path=str(path))

    existing["eda"] = {result.region: result.to_dict() for result in results}
    # `newline="\n"` explicitly: this file is committed evidence, and on Windows the
    # default would write CRLF, which .gitattributes then normalises — producing a
    # diff on every regeneration that has nothing to do with the numbers.
    path.write_text(
        json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path
