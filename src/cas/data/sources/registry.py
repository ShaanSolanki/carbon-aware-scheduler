"""Region → source resolution, validated at startup (T1.3).

Adding a region must never mean touching scheduler code (ARCHITECTURE §3). This
module is where that promise is kept: configuration names a source per region,
the registry resolves it, and every consumer downstream sees only the
`CarbonSource` protocol.

The design point worth stating is **when** this fails. A region mapped to a source
that needs a key nobody supplied is a configuration error, and it is detected at
startup — before a scheduler tick, a training run or an overnight backfill starts
depending on data that will never arrive. `ConfigError` reports **every** problem
it found, not the first: fixing a misconfiguration one restart at a time is how a
five-minute setup becomes an afternoon.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import httpx

from cas.core.errors import CASError, ConfigError
from cas.core.logging import get_logger
from cas.core.settings import Settings
from cas.data.sources.base import CarbonSource, WeatherSource
from cas.data.sources.eia import DEFAULT_MAX_UNATTRIBUTED_SHARE, EIASource
from cas.data.sources.electricitymaps import ElectricityMapsSource
from cas.data.sources.open_meteo import OpenMeteoSource
from cas.data.sources.uk_nationalgrid import UKNationalGridSource

log = get_logger(__name__)

#: A source builder gets the shared HTTP client and the settings, and either
#: returns a source or raises `ConfigError` explaining what is missing.
SourceBuilder = Callable[[httpx.AsyncClient, Settings], CarbonSource]


def _build_uk(client: httpx.AsyncClient, settings: Settings) -> CarbonSource:
    return UKNationalGridSource(client, max_retries=settings.sources.max_retries)


def _build_eia(client: httpx.AsyncClient, settings: Settings) -> CarbonSource:
    key = settings.sources.eia_api_key
    if key is None:
        raise ConfigError(
            "source 'eia' needs CAS_SOURCES__EIA_API_KEY; "
            "get a free key at https://www.eia.gov/opendata/register.php",
            source="eia",
        )
    # Both parameters are stated thesis assumptions (RESULTS-CONTRACT §4). Absent
    # from configuration they fall through to the adapter's documented defaults —
    # the value is not restated here, so the two can never disagree.
    share = settings.sources.eia_max_unattributed_share
    return EIASource(
        client,
        key,
        max_retries=settings.sources.max_retries,
        emission_factors=settings.sources.eia_emission_factors,
        max_unattributed_share=(share if share is not None else DEFAULT_MAX_UNATTRIBUTED_SHARE),
    )


def _build_electricitymaps(client: httpx.AsyncClient, settings: Settings) -> CarbonSource:
    key = settings.sources.electricitymaps_api_key
    if key is None:
        raise ConfigError(
            "source 'electricitymaps' needs CAS_SOURCES__ELECTRICITYMAPS_API_KEY",
            source="electricitymaps",
        )
    return ElectricityMapsSource(client, key, max_retries=settings.sources.max_retries)


#: Every carbon source the build knows how to construct, keyed by the name used in
#: `CAS_SOURCES__REGION_SOURCE_MAP`. Registering a new adapter is one entry here.
CARBON_SOURCE_BUILDERS: Final[dict[str, SourceBuilder]] = {
    UKNationalGridSource.name: _build_uk,
    EIASource.name: _build_eia,
    ElectricityMapsSource.name: _build_electricitymaps,
}


class SourceRegistry:
    """Resolved region → carbon source mapping.

    Construct via `build_source_registry`, which validates. Constructing this
    directly with a hand-built mapping is fine for tests but skips the checks that
    make startup trustworthy.
    """

    def __init__(self, by_region: dict[str, CarbonSource]) -> None:
        self._by_region = dict(by_region)

    @property
    def regions(self) -> list[str]:
        return sorted(self._by_region)

    def for_region(self, region: str) -> CarbonSource:
        """The source serving `region`.

        Raises `ConfigError` rather than returning None: every caller would have
        to handle the None case identically, and the only correct handling is to
        refuse to continue.
        """
        source = self._by_region.get(region)
        if source is None:
            raise ConfigError(
                f"no carbon source configured for region {region!r}; "
                f"configured regions are {self.regions}",
                region=region,
            )
        return source

    def sources(self) -> list[CarbonSource]:
        """Distinct sources, deduplicated by identity.

        Two regions served by one adapter share one instance, so a caller that
        wants to poll or probe each source once must not iterate regions.
        """
        seen: dict[int, CarbonSource] = {}
        for source in self._by_region.values():
            seen.setdefault(id(source), source)
        return sorted(seen.values(), key=lambda s: s.name)

    def history_capable_regions(self) -> list[str]:
        """Regions whose source can serve arbitrary past ranges.

        Backfill, training and evaluation use this instead of reading
        `supports_history` themselves — a live-only source silently producing a
        24-hour "history" is the failure that reaches the results chapter.
        """
        return sorted(r for r, s in self._by_region.items() if s.supports_history)


def build_source_registry(settings: Settings, client: httpx.AsyncClient) -> SourceRegistry:
    """Resolve every configured region to a usable source, or fail loudly.

    Three distinct failures are all configuration errors and all reported
    together: an unknown source name, a source whose key is missing, and a source
    that exists but cannot serve the region it was mapped to (`UK: eia` parses
    perfectly and can never work).
    """
    problems: list[dict[str, str]] = []
    built: dict[str, CarbonSource] = {}
    by_region: dict[str, CarbonSource] = {}

    for region in settings.sources.regions:
        source_name = settings.sources.region_source_map.get(region)
        if source_name is None:
            problems.append(
                {"region": region, "problem": "no entry in CAS_SOURCES__REGION_SOURCE_MAP"}
            )
            continue

        builder = CARBON_SOURCE_BUILDERS.get(source_name)
        if builder is None:
            problems.append(
                {
                    "region": region,
                    "problem": (
                        f"unknown source {source_name!r}; known sources are "
                        f"{sorted(CARBON_SOURCE_BUILDERS)}"
                    ),
                }
            )
            continue

        source = built.get(source_name)
        if source is None:
            try:
                source = builder(client, settings)
            except CASError as exc:
                problems.append({"region": region, "problem": exc.detail})
                continue
            built[source_name] = source

        if not source.supports_region(region):
            problems.append(
                {
                    "region": region,
                    "problem": f"source {source_name!r} does not serve this region",
                }
            )
            continue

        by_region[region] = source

    if problems:
        raise ConfigError(
            f"{len(problems)} configured region(s) have no usable carbon source",
            errors=problems,
        )

    registry = SourceRegistry(by_region)
    log.info(
        "sources.registry_built",
        regions=registry.regions,
        sources=[s.name for s in registry.sources()],
        history_capable=registry.history_capable_regions(),
    )
    return registry


def build_weather_source(settings: Settings, client: httpx.AsyncClient) -> WeatherSource:
    """The weather provider, with the same startup guarantee.

    Weather is keyless, so the only thing that can be missing is a centroid — and
    a region without one fails at the first poll rather than at boot unless it is
    checked here.
    """
    source = OpenMeteoSource(
        client,
        centroids=dict(settings.sources.region_centroids),
        max_retries=settings.sources.max_retries,
    )
    missing = [r for r in settings.sources.regions if not source.supports_region(r)]
    if missing:
        raise ConfigError(
            f"regions {missing} have no weather centroid; set CAS_SOURCES__REGION_CENTROIDS",
            regions=missing,
        )
    return source


def make_http_client(settings: Settings) -> httpx.AsyncClient:
    """One client for every source, with the configured timeout.

    Shared so connection pooling and the timeout policy are decided once. A
    timeout is not optional: an adapter without one waits forever on a hung
    socket and takes the collector's loop with it.
    """
    return httpx.AsyncClient(timeout=settings.sources.http_timeout_s)
