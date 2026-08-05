"""The `CarbonSource` contract (T1.1).

Every carbon data provider implements this and nothing else. Adding a region or a
source must never require touching scheduler code (ARCHITECTURE §3), which is
what keeps the multi-region story in the thesis cheap rather than invasive.

`supports_history` exists because it is the axis the providers actually differ
on, and the difference decides what the project can claim. A live-only source
cannot train a model or replay a week for evaluation, which is precisely why the
UK National Grid API is primary and Electricity Maps is optional (D-001).
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from cas.core.models import IntensityForecast, IntensityObservation, WeatherObservation


@runtime_checkable
class CarbonSource(Protocol):
    """A provider of grid carbon intensity for one or more regions."""

    #: Stable identifier written into the `source` column of every row this
    #: provider produces, so a series can always be traced to its origin.
    name: str

    @property
    def supports_history(self) -> bool:
        """Whether `fetch_range` can serve arbitrary past ranges.

        False for live-only providers. The backfill and evaluation paths refuse
        to use a source for which this is False, rather than silently producing a
        short series that would invalidate a results table.
        """
        ...

    def supports_region(self, region: str) -> bool:
        """Whether this provider can serve `region`."""
        ...

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[IntensityObservation]:
        """Observations covering the half-open interval `[start, end)`.

        Implementations must return a series that is sorted by timestamp, free of
        duplicates, and strictly inside the requested range — chunking an upstream
        request must not leak periods outside it (ARCHITECTURE §4).
        """
        ...

    async def fetch_forecast(self, region: str) -> list[IntensityForecast] | None:
        """The provider's own forward forecast, or None if it publishes none.

        Where a provider does publish one it becomes an evaluation baseline, and a
        strong one — see D-002 for why it is reported even though our model may
        lose to it at short horizons.
        """
        ...


@runtime_checkable
class WeatherSource(Protocol):
    """A provider of the weather drivers the forecast model uses.

    Separate from `CarbonSource` because the two differ in an important way: a
    weather gap is recoverable — the model has a calendar-only fallback variant
    (ARCHITECTURE §11) — whereas a carbon gap is not.
    """

    name: str

    def supports_region(self, region: str) -> bool: ...

    async def fetch_range(
        self, region: str, start: datetime, end: datetime
    ) -> list[WeatherObservation]:
        """Observations covering `[start, end)`, sorted and free of duplicates.

        Implementations must cover the whole requested range even when that means
        combining more than one upstream endpoint, and must not leak hours outside
        it.
        """
        ...
