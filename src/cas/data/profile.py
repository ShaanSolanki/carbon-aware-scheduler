"""Seasonal intensity profile (T1.6, ARCHITECTURE §11).

A `(region, month, day_type, hour) → mean intensity` table, built from stored
history and used as the **last** tier of the degradation ladder. It is not a
forecast and must never be mistaken for one: every value it serves is flagged
`is_estimated=True`, and the tier that served a request is recorded so a results
table can never quietly include profile-filled points.

Two decisions worth stating:

**Settled observations only, where any exist.** Building the profile from rows that
the profile itself produced would be a feedback loop — an outage would bend the
fallback toward the fallback. A region served exclusively by a derived source has no
settled rows at all (EIA marks everything estimated by construction, D-017), so
there the profile is built from derived values and the row records that it was.

**Hourly buckets, serving 30-minute slots.** Storage granularity is half-hourly
(ARCHITECTURE §4) but the profile is hourly, so both halves of an hour get the same
value. That is a documented loss of detail, not an oversight: a half-hourly profile
halves the samples per bucket, and the sub-hourly shape is the part a mean was never
going to capture anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import Integer, case, cast, delete, extract, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.models import IntensityObservation
from cas.core.tables import CarbonIntensityRow, SeasonalProfileRow
from cas.core.timeutil import ensure_utc

log = get_logger(__name__)

WEEKDAY = "weekday"
WEEKEND = "weekend"

#: Storage granularity the profile is expanded to (ARCHITECTURE §4).
SLOT_MINUTES = 30

#: Below this, a bucket's mean is too thin to be worth serving. Buckets are
#: (month, day_type, hour), so a year of history gives ~20 weekday samples and ~8
#: weekend samples per bucket — the weekend buckets are the constraint.
MIN_SAMPLES = 3


def day_type_of(moment: datetime) -> str:
    """`weekday` or `weekend`.

    Deliberately not holiday-aware: a UK bank holiday behaves like a weekend on the
    grid, and misclassifying eight days a year is a smaller error than the sample
    thinning a third bucket class would cause. Recorded as a limitation rather than
    silently assumed away.
    """
    return WEEKEND if moment.weekday() >= 5 else WEEKDAY


@dataclass(frozen=True)
class ProfilePoint:
    month: int
    day_type: str
    hour: int
    mean_gco2_kwh: float
    sample_count: int


@dataclass(frozen=True)
class SeasonalProfile:
    """An in-memory profile for one region, ready to fill slots."""

    region: str
    points: dict[tuple[int, str, int], ProfilePoint]
    built_from_estimated: bool

    def __bool__(self) -> bool:
        return bool(self.points)

    def value_at(self, moment: datetime) -> float | None:
        """The profile mean for `moment`, or None if that bucket is empty.

        None rather than a region-wide average: a bucket with no history is a fact
        about coverage, and papering over it would turn "we have never seen a
        February weekend here" into a confident number.
        """
        point = self.points.get((moment.month, day_type_of(moment), moment.hour))
        return None if point is None else point.mean_gco2_kwh

    def fill_range(
        self, start: datetime, end: datetime, *, slot_minutes: int = SLOT_MINUTES
    ) -> list[IntensityObservation]:
        """Every slot in `[start, end)` the profile can serve, flagged estimated.

        Slots the profile cannot serve are **omitted**, not invented — so a caller
        can tell a partial fallback from a complete one instead of receiving a
        confident-looking full series.
        """
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        step = timedelta(minutes=slot_minutes)

        series: list[IntensityObservation] = []
        cursor = start
        while cursor < end:
            value = self.value_at(cursor)
            if value is not None:
                series.append(
                    IntensityObservation(
                        region=self.region,
                        ts=cursor,
                        intensity_gco2_kwh=value,
                        source=f"{self.region}:seasonal_profile",
                        # Never negotiable. This is a modelled value.
                        is_estimated=True,
                    )
                )
            cursor += step
        return series


async def compute_profile(
    session: AsyncSession, region: str, *, min_samples: int = MIN_SAMPLES
) -> tuple[list[ProfilePoint], bool]:
    """Aggregate stored history into profile buckets.

    Returns the points and whether they had to be built from estimated rows.
    """
    settled = await _aggregate(session, region, estimated_only=False, min_samples=min_samples)
    if settled:
        return settled, False

    # No settled history. Either the region is new, or it is served by a source
    # that marks everything estimated by construction (D-017). Try again including
    # those rows rather than returning an empty profile — a fallback that exists is
    # worth more than one that is theoretically purer.
    derived = await _aggregate(session, region, estimated_only=True, min_samples=min_samples)
    if derived:
        log.warning(
            "profile.built_from_estimated",
            region=region,
            buckets=len(derived),
            reason="no settled observations available for this region",
            effect="profile values are derived, and rows record that",
        )
    return derived, bool(derived)


async def _aggregate(
    session: AsyncSession, region: str, *, estimated_only: bool, min_samples: int
) -> list[ProfilePoint]:
    month = cast(extract("month", CarbonIntensityRow.ts), Integer).label("month")
    hour = cast(extract("hour", CarbonIntensityRow.ts), Integer).label("hour")
    # Postgres `dow`: 0 = Sunday, 6 = Saturday.
    dow = extract("dow", CarbonIntensityRow.ts)
    day_type = case((dow.in_([0, 6]), WEEKEND), else_=WEEKDAY).label("day_type")

    stmt = (
        select(
            month,
            day_type,
            hour,
            func.avg(CarbonIntensityRow.intensity_gco2_kwh).label("mean"),
            func.count().label("samples"),
        )
        .where(CarbonIntensityRow.region == region)
        .group_by(month, day_type, hour)
        .having(func.count() >= min_samples)
    )
    if not estimated_only:
        stmt = stmt.where(CarbonIntensityRow.is_estimated.is_(False))

    rows = (await session.execute(stmt)).all()
    return [
        ProfilePoint(
            month=int(row.month),
            day_type=str(row.day_type),
            hour=int(row.hour),
            mean_gco2_kwh=float(row.mean),
            sample_count=int(row.samples),
        )
        for row in rows
    ]


async def refresh_profile(
    session: AsyncSession, region: str, *, min_samples: int = MIN_SAMPLES
) -> int:
    """Recompute and persist the profile for one region. Returns bucket count.

    Replaces the stored profile wholesale rather than merging. A bucket that no
    longer meets the sample threshold — because rows were corrected, or the
    threshold changed — must disappear rather than linger at a value nothing
    supports any more.
    """
    points, from_estimated = await compute_profile(session, region, min_samples=min_samples)

    await session.execute(delete(SeasonalProfileRow).where(SeasonalProfileRow.region == region))
    if points:
        stmt = pg_insert(SeasonalProfileRow).values(
            [
                {
                    "region": region,
                    "month": point.month,
                    "day_type": point.day_type,
                    "hour": point.hour,
                    "mean_gco2_kwh": point.mean_gco2_kwh,
                    "sample_count": point.sample_count,
                    "built_from_estimated": from_estimated,
                }
                for point in points
            ]
        )
        await session.execute(stmt)

    log.info(
        "profile.refreshed",
        region=region,
        buckets=len(points),
        built_from_estimated=from_estimated,
        min_samples=min_samples,
    )
    return len(points)


async def load_profile(session: AsyncSession, region: str) -> SeasonalProfile:
    """Read the persisted profile. Empty is a valid answer, not an error."""
    stmt = select(SeasonalProfileRow).where(SeasonalProfileRow.region == region)
    rows = list((await session.execute(stmt)).scalars())
    return SeasonalProfile(
        region=region,
        points={
            (row.month, row.day_type, row.hour): ProfilePoint(
                month=row.month,
                day_type=row.day_type,
                hour=row.hour,
                mean_gco2_kwh=row.mean_gco2_kwh,
                sample_count=row.sample_count,
            )
            for row in rows
        },
        built_from_estimated=any(row.built_from_estimated for row in rows),
    )
