"""`IntensityProvider` — the degradation ladder (T1.6, ARCHITECTURE §11).

Every reader of carbon intensity goes through this, and it resolves in one order:

    live source → cache (within TTL) → seasonal profile

The point is that a source outage costs **accuracy**, not **availability**. With no
intensity at all the solver has nothing to optimise against and every job reverts to
first-come-first-served — the exact baseline the thesis argues against — so an
outage would not merely degrade the result, it would erase it.

**The tier that served each request is recorded**, on the result and as a metric.
That is not telemetry for its own sake: a results table built on profile-filled
points would be a claim about a grid we did not observe, and CONVENTIONS §10 makes
that the difference between an estimate and a fabrication. `is_estimated` on each
observation carries the same information downstream, so a training filter cannot
miss it.

One deliberate simplification: the cache is used only when it covers the **whole**
requested range. Stitching a partially-covering cache together with profile fill
would produce a series that is half observed and half modelled, and while
`is_estimated` would mark which is which, nothing downstream would find that easier
to reason about than "this range came from the profile".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.errors import CASError
from cas.core.logging import get_logger
from cas.core.metrics import INTENSITY_TIER
from cas.core.models import IntensityObservation
from cas.core.timeutil import ensure_utc
from cas.data.cache import IntensityCache
from cas.data.profile import SLOT_MINUTES, load_profile
from cas.data.sources.base import CarbonSource

log = get_logger(__name__)


class Tier(StrEnum):
    """Which rung of the ladder answered."""

    LIVE = "live"
    CACHE = "cache"
    PROFILE = "profile"
    #: Nothing could answer. Distinct from an empty live response, which is a
    #: legitimate "the grid has no data for that window".
    NONE = "none"


@dataclass(frozen=True)
class IntensityResult:
    observations: list[IntensityObservation]
    tier: Tier
    detail: str | None = None

    @property
    def all_estimated(self) -> bool:
        return bool(self.observations) and all(o.is_estimated for o in self.observations)

    @property
    def degraded(self) -> bool:
        return self.tier is not Tier.LIVE


class IntensityProvider:
    """Resolves intensity for one region through the degradation ladder."""

    def __init__(
        self,
        *,
        source: CarbonSource,
        cache: IntensityCache,
        session_factory: async_sessionmaker[AsyncSession],
        slot_minutes: int = SLOT_MINUTES,
    ) -> None:
        self._source = source
        self._cache = cache
        self._session_factory = session_factory
        self._slot_minutes = slot_minutes

    async def get_range(self, region: str, start: datetime, end: datetime) -> IntensityResult:
        """Intensity over `[start, end)` from the best tier that can serve it."""
        start = ensure_utc(start, name="start")
        end = ensure_utc(end, name="end")
        if end <= start:
            return IntensityResult(observations=[], tier=Tier.LIVE)

        live = await self._try_live(region, start, end)
        if live is not None:
            return self._record(region, live)

        cached = await self._try_cache(region, start, end)
        if cached is not None:
            return self._record(region, cached)

        return self._record(region, await self._try_profile(region, start, end))

    # -- tiers -------------------------------------------------------------

    async def _try_live(
        self, region: str, start: datetime, end: datetime
    ) -> IntensityResult | None:
        try:
            observations = await self._source.fetch_range(region, start, end)
        except CASError as exc:
            log.warning(
                "provider.live_failed",
                region=region,
                source=self._source.name,
                error=exc.detail,
                next_tier="cache",
            )
            return None

        # Written to the cache even when short: it is the freshest truth available,
        # and refusing to cache a partial window would mean an outage right after a
        # quiet period falls straight through to the profile.
        await self._cache.put(region, observations)
        return IntensityResult(observations=observations, tier=Tier.LIVE)

    async def _try_cache(
        self, region: str, start: datetime, end: datetime
    ) -> IntensityResult | None:
        entry = await self._cache.get(region)
        if entry is None:
            log.warning(
                "provider.cache_miss",
                region=region,
                reason="no entry, or the TTL expired",
                next_tier="seasonal profile",
            )
            return None

        covering = [o for o in entry.observations if start <= o.ts < end]
        expected = self._expected_slots(start, end)
        if len(covering) < expected:
            log.warning(
                "provider.cache_partial",
                region=region,
                have=len(covering),
                want=expected,
                stored_at=entry.stored_at.isoformat(),
                next_tier="seasonal profile",
            )
            return None

        log.info(
            "provider.served_from_cache",
            region=region,
            periods=len(covering),
            stored_at=entry.stored_at.isoformat(),
        )
        return IntensityResult(
            observations=sorted(covering, key=lambda o: o.ts),
            tier=Tier.CACHE,
            detail=f"cached at {entry.stored_at.isoformat()}",
        )

    async def _try_profile(self, region: str, start: datetime, end: datetime) -> IntensityResult:
        async with session_scope(self._session_factory) as session:
            profile = await load_profile(session, region)

        if not profile:
            # Nothing left. ERROR because it needs a human: a region with no live
            # source, no cache and no profile cannot be scheduled against at all.
            log.error(
                "provider.exhausted",
                region=region,
                reason="live failed, cache empty, and no seasonal profile exists",
                remedy="run `cas profile refresh` once history is available",
            )
            return IntensityResult(observations=[], tier=Tier.NONE, detail="no tier could serve")

        observations = profile.fill_range(start, end, slot_minutes=self._slot_minutes)
        expected = self._expected_slots(start, end)

        # WARNING, not ERROR: degraded but handled, which is exactly what this tier
        # is for (CONVENTIONS §6).
        log.warning(
            "provider.served_from_profile",
            region=region,
            periods=len(observations),
            expected=expected,
            complete=len(observations) == expected,
            built_from_estimated=profile.built_from_estimated,
            note="every value is modelled and flagged is_estimated",
        )
        return IntensityResult(
            observations=observations,
            tier=Tier.PROFILE,
            detail=(
                "seasonal profile"
                + (
                    ""
                    if len(observations) == expected
                    else f" (partial: {len(observations)}/{expected})"
                )
            ),
        )

    # -- internals ---------------------------------------------------------

    def _expected_slots(self, start: datetime, end: datetime) -> int:
        step = timedelta(minutes=self._slot_minutes)
        return max(0, int((end - start) / step))

    def _record(self, region: str, result: IntensityResult) -> IntensityResult:
        INTENSITY_TIER.labels(region=region, tier=str(result.tier)).inc()
        return result
