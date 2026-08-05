"""Idempotent writes for the M1 observation tables (T1.4).

Every write here is an `ON CONFLICT DO UPDATE` on the table's natural key, because
the collector re-polls overlapping windows **on purpose**: the UK operator publishes
`forecast` for a settlement period it has not settled yet and replaces it with
`actual` later (T1.1). Re-fetching the last few hours is how an estimated row
becomes a settled one, and that only works if a second write to the same period
corrects the row instead of duplicating it (CONVENTIONS §7).

Two details are load-bearing:

1. **An unchanged re-poll writes nothing.** The `ON CONFLICT` carries a `WHERE`
   clause comparing the incoming values against the stored ones, so `ingested_at`
   means "when this value last *changed*", not "when we last looked". That makes
   idempotency checkable rather than merely asserted — a test can require the
   timestamp to be untouched, which a blind `DO UPDATE` would move on every poll
   while still passing a row-count check.
2. **`is_distinct_from`, not `!=`.** Weather values are nullable, and `NULL != NULL`
   is NULL, not true — a plain comparison would treat every nullable column as
   unchanged and silently stop applying corrections to it.

`official_forecast` is deliberately **not** deduplicated across issue times: its key
includes `ts_issued`, so each poll adds a new forecast rather than replacing the
last one. That accumulation is what makes the T2.2 baseline comparison
leakage-free (RESULTS-CONTRACT §2); collapsing it would quietly invalidate the
results chapter.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any, TypeVar, cast

from sqlalchemy import ColumnElement, CursorResult, Executable, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.logging import get_logger
from cas.core.models import IntensityForecast, IntensityObservation, WeatherObservation
from cas.core.tables import CarbonIntensityRow, OfficialForecastRow, WeatherRow

log = get_logger(__name__)

#: Rows per statement. A poll window is a few hundred rows, but a backfill chunk
#: (T1.5) can be tens of thousands, and one statement that large is a needless
#: memory spike on both sides of the connection.
CHUNK_ROWS = 1000

#: PEP 695 syntax would read better, but the project pins Python 3.11 to match the
#: synopsis, and 3.11 has no `def f[T]()`.
_T = TypeVar("_T")


class ObservationRepository:
    """Writes and reads the three M1 tables. One instance per session."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _affected(self, stmt: Executable) -> int:
        """Run a DML statement and return how many rows it actually changed.

        `AsyncSession.execute` is typed as returning `Result`, which has no
        `rowcount`; DML always produces a `CursorResult`, which does. The cast says
        so once instead of at three call sites.
        """
        result = await self._session.execute(stmt)
        return cast("CursorResult[Any]", result).rowcount

    # -- carbon intensity --------------------------------------------------

    async def upsert_intensity(self, observations: Sequence[IntensityObservation]) -> int:
        """Store observations, correcting any period already held.

        Returns the number of rows actually inserted or changed — **not** the
        number supplied. A poll that re-reads an unchanged window returns 0, which
        is the signal the idempotency test asserts on.
        """
        written = 0
        for batch in _chunks(observations, CHUNK_ROWS):
            values = [
                {
                    "region": obs.region,
                    "ts": obs.ts,
                    "source": obs.source,
                    "intensity_gco2_kwh": obs.intensity_gco2_kwh,
                    "is_estimated": obs.is_estimated,
                }
                for obs in batch
            ]
            stmt = pg_insert(CarbonIntensityRow).values(values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["region", "ts", "source"],
                set_={
                    "intensity_gco2_kwh": stmt.excluded.intensity_gco2_kwh,
                    "is_estimated": stmt.excluded.is_estimated,
                    # Refreshed only when something changed, by the WHERE below.
                    "ingested_at": func.now(),
                },
                where=or_(
                    CarbonIntensityRow.intensity_gco2_kwh.is_distinct_from(
                        stmt.excluded.intensity_gco2_kwh
                    ),
                    CarbonIntensityRow.is_estimated.is_distinct_from(stmt.excluded.is_estimated),
                ),
            )
            written += await self._affected(stmt)
        return written

    async def latest_intensity_ts(self, region: str, source: str) -> datetime | None:
        """The newest period held for a series, or None if it is empty.

        The collector uses this to report ingestion lag: how far behind real time
        the stored series actually is, which is the number that reveals a source
        that is up but no longer publishing.
        """
        stmt = select(func.max(CarbonIntensityRow.ts)).where(
            CarbonIntensityRow.region == region,
            CarbonIntensityRow.source == source,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    # -- weather -----------------------------------------------------------

    async def upsert_weather(self, observations: Sequence[WeatherObservation]) -> int:
        written = 0
        for batch in _chunks(observations, CHUNK_ROWS):
            values = [
                {
                    "region": obs.region,
                    "ts": obs.ts,
                    "source": obs.source,
                    "wind_mps": obs.wind_mps,
                    "solar_irradiance_wm2": obs.solar_irradiance_wm2,
                    "temp_c": obs.temp_c,
                }
                for obs in batch
            ]
            stmt = pg_insert(WeatherRow).values(values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["region", "ts", "source"],
                set_={
                    "wind_mps": stmt.excluded.wind_mps,
                    "solar_irradiance_wm2": stmt.excluded.solar_irradiance_wm2,
                    "temp_c": stmt.excluded.temp_c,
                    "ingested_at": func.now(),
                },
                # Every column here is nullable, which is exactly why these are
                # `is_distinct_from` comparisons.
                where=or_(
                    WeatherRow.wind_mps.is_distinct_from(stmt.excluded.wind_mps),
                    WeatherRow.solar_irradiance_wm2.is_distinct_from(
                        stmt.excluded.solar_irradiance_wm2
                    ),
                    WeatherRow.temp_c.is_distinct_from(stmt.excluded.temp_c),
                ),
            )
            written += await self._affected(stmt)
        return written

    # -- official forecast -------------------------------------------------

    async def upsert_official_forecast(self, forecasts: Sequence[IntensityForecast]) -> int:
        """Store an operator forecast issue.

        The key includes `ts_issued`, so successive polls accumulate issues rather
        than overwriting one another. A conflict therefore only happens when the
        same issue is written twice — a retry — and updating is the harmless
        resolution.
        """
        written = 0
        for batch in _chunks(forecasts, CHUNK_ROWS):
            values = [
                {
                    "region": forecast.region,
                    "ts_issued": forecast.ts_issued,
                    "ts_target": forecast.ts_target,
                    "intensity_gco2_kwh": forecast.intensity_gco2_kwh,
                    "source": forecast.source,
                }
                for forecast in batch
            ]
            stmt = pg_insert(OfficialForecastRow).values(values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["region", "ts_issued", "ts_target"],
                set_={"intensity_gco2_kwh": stmt.excluded.intensity_gco2_kwh},
                where=_forecast_changed(stmt.excluded.intensity_gco2_kwh),
            )
            written += await self._affected(stmt)
        return written


def _forecast_changed(incoming: Any) -> ColumnElement[bool]:  # noqa: ANN401 — SQLAlchemy excluded column
    return OfficialForecastRow.intensity_gco2_kwh.is_distinct_from(incoming)


def _chunks(items: Sequence[_T], size: int) -> Iterable[Sequence[_T]]:
    """Non-empty slices of `items`. Yields nothing for an empty sequence.

    Yielding nothing matters: an `INSERT ... VALUES ()` with no rows is a syntax
    error, so a poll that legitimately found no new data must issue no statement
    at all rather than a malformed one.
    """
    for start in range(0, len(items), size):
        yield items[start : start + size]
