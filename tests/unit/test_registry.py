"""Region → source resolution and its startup validation (T1.3).

`_env_file=None` throughout, for the reason `test_settings.py` gives: a
developer's real `.env` must not decide whether these pass.

The behaviour under test is *when* a misconfiguration is noticed. Every case here
is caught before a scheduler tick, a training run or an overnight backfill starts
depending on data that will never arrive.
"""

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import respx

from cas.core.errors import ConfigError
from cas.core.settings import Settings, load_settings
from cas.data.sources.base import CarbonSource
from cas.data.sources.eia import BASE_URL as EIA_URL
from cas.data.sources.eia import EIASource
from cas.data.sources.electricitymaps import ElectricityMapsSource
from cas.data.sources.registry import (
    CARBON_SOURCE_BUILDERS,
    SourceRegistry,
    build_source_registry,
    build_weather_source,
    make_http_client,
)
from cas.data.sources.uk_nationalgrid import UKNationalGridSource


def settings(**overrides: Any) -> Settings:
    return load_settings(_env_file=None, **overrides)


def sources_settings(**fields: Any) -> dict[str, Any]:
    return {"sources": fields}


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


class TestZeroKeyDefault:
    """The whole build has to work with no credentials at all (D-001)."""

    def test_the_default_configuration_resolves(self, client: httpx.AsyncClient):
        registry = build_source_registry(settings(), client)

        assert registry.regions == ["UK"]
        assert isinstance(registry.for_region("UK"), UKNationalGridSource)

    def test_the_default_region_can_serve_history(self, client: httpx.AsyncClient):
        # Backfill, training and evaluation all read this. If the keyless default
        # were not history-capable, Phase 1 could not produce a results table.
        registry = build_source_registry(settings(), client)

        assert registry.history_capable_regions() == ["UK"]

    def test_every_registered_builder_is_reachable_by_its_source_name(self):
        # A builder keyed by a name no configuration can produce is dead code that
        # looks like support.
        assert set(CARBON_SOURCE_BUILDERS) == {
            UKNationalGridSource.name,
            EIASource.name,
            ElectricityMapsSource.name,
        }


class TestMissingKeys:
    def test_a_key_gated_source_without_its_key_fails_at_startup(self, client: httpx.AsyncClient):
        """The DoD case.

        Deferring this to the first poll means the failure surfaces in production,
        at 3am, as an empty series rather than as a configuration error.
        """
        config = settings(
            **sources_settings(regions=["US-CISO"], region_source_map={"US-CISO": "eia"})
        )

        with pytest.raises(ConfigError) as exc:
            build_source_registry(config, client)

        assert "EIA_API_KEY" in str(exc.value.context)

    def test_the_error_says_how_to_fix_it(self, client: httpx.AsyncClient):
        # An actionable message is the difference between a two-minute fix and a
        # search through source code.
        config = settings(
            **sources_settings(regions=["US-CISO"], region_source_map={"US-CISO": "eia"})
        )

        with pytest.raises(ConfigError) as exc:
            build_source_registry(config, client)

        assert "eia.gov/opendata/register" in str(exc.value.context)

    def test_electricitymaps_without_a_key_fails_at_startup(self, client: httpx.AsyncClient):
        config = settings(
            **sources_settings(regions=["IN"], region_source_map={"IN": "electricitymaps"})
        )

        with pytest.raises(ConfigError, match="no usable carbon source"):
            build_source_registry(config, client)

    def test_a_supplied_key_makes_the_source_available(self, client: httpx.AsyncClient):
        config = settings(
            **sources_settings(
                regions=["US-CISO"],
                region_source_map={"US-CISO": "eia"},
                eia_api_key="fixture-only-not-a-key",  # pragma: allowlist secret
            )
        )

        registry = build_source_registry(config, client)

        assert isinstance(registry.for_region("US-CISO"), EIASource)


class TestInvalidMappings:
    def test_an_unknown_source_name_is_rejected(self, client: httpx.AsyncClient):
        config = settings(
            **sources_settings(regions=["UK"], region_source_map={"UK": "not_a_source"})
        )

        with pytest.raises(ConfigError) as exc:
            build_source_registry(config, client)

        assert "unknown source" in str(exc.value.context)

    def test_a_source_that_cannot_serve_its_region_is_rejected(self, client: httpx.AsyncClient):
        """`UK: eia` parses perfectly and can never work.

        A name check alone would accept it, and the failure would arrive as an
        empty series rather than as the configuration error it is.
        """
        config = settings(
            **sources_settings(
                regions=["UK"],
                region_source_map={"UK": "eia"},
                eia_api_key="fixture-only-not-a-key",  # pragma: allowlist secret
            )
        )

        with pytest.raises(ConfigError) as exc:
            build_source_registry(config, client)

        assert "does not serve" in str(exc.value.context)

    def test_every_problem_is_reported_at_once(self, client: httpx.AsyncClient):
        """Not just the first.

        Fixing a misconfiguration one restart at a time is how a five-minute setup
        becomes an afternoon.
        """
        config = settings(
            **sources_settings(
                regions=["UK", "US-CISO", "IN"],
                region_source_map={
                    "UK": "not_a_source",
                    "US-CISO": "eia",  # no key
                    "IN": "electricitymaps",  # no key
                },
            )
        )

        with pytest.raises(ConfigError) as exc:
            build_source_registry(config, client)

        errors = exc.value.context["errors"]
        assert isinstance(errors, list)
        assert len(errors) == 3
        assert {problem["region"] for problem in errors} == {"UK", "US-CISO", "IN"}


class TestResolution:
    def test_regions_sharing_a_source_share_one_instance(self, client: httpx.AsyncClient):
        """One adapter, one HTTP client, one retry budget.

        A caller that polls or probes each source once must be able to iterate
        sources rather than regions.
        """
        config = settings(
            **sources_settings(
                regions=["UK", "UK-Scotland"],
                region_source_map={"UK": "uk_nationalgrid", "UK-Scotland": "uk_nationalgrid"},
            )
        )

        registry = build_source_registry(config, client)

        assert registry.for_region("UK") is registry.for_region("UK-Scotland")
        assert len(registry.sources()) == 1

    def test_an_unconfigured_region_raises_rather_than_returning_none(self):
        # Every caller would handle None identically, and the only correct
        # handling is to refuse to continue.
        registry = SourceRegistry({})

        with pytest.raises(ConfigError, match="no carbon source configured"):
            registry.for_region("UK")

    def test_a_live_only_source_is_excluded_from_history_capable_regions(
        self, client: httpx.AsyncClient
    ):
        """Electricity Maps reports no history until a paid tier is probed.

        So a region served by it must not appear here — this is the mechanism that
        stops a free-tier key from backing a results table (D-001).
        """
        config = settings(
            **sources_settings(
                regions=["UK", "IN"],
                region_source_map={"UK": "uk_nationalgrid", "IN": "electricitymaps"},
                electricitymaps_api_key="fixture-only-not-a-token",  # pragma: allowlist secret
            )
        )

        registry = build_source_registry(config, client)

        assert registry.regions == ["IN", "UK"]
        assert registry.history_capable_regions() == ["UK"]

    def test_resolved_sources_satisfy_the_protocol(self, client: httpx.AsyncClient):
        # Consumers downstream see only `CarbonSource`; adding a region must never
        # mean touching scheduler code (ARCHITECTURE §3).
        registry = build_source_registry(settings(), client)

        assert all(isinstance(source, CarbonSource) for source in registry.sources())


def _eia_hour(**generation: float) -> dict[str, Any]:
    """One hour of EIA fuel-mix rows, inline — this is about plumbing, not shape."""
    return {
        "response": {
            "total": str(len(generation)),
            "frequency": "hourly",
            "data": [
                {"period": "2026-07-01T00", "fueltype": fuel, "value": str(mwh)}
                for fuel, mwh in generation.items()
            ],
        }
    }


class TestEiaParameterPlumbing:
    """The two thesis assumptions have to actually arrive at the adapter.

    Config that is read, validated and then dropped on the floor is worse than no
    config: T6.5 would report a sensitivity analysis over a parameter that never
    changed anything.
    """

    @respx.mock
    async def test_configured_emission_factors_change_the_derived_intensity(
        self, client: httpx.AsyncClient
    ):
        config = settings(
            **sources_settings(
                regions=["US-CISO"],
                region_source_map={"US-CISO": "eia"},
                eia_api_key="fixture-only-not-a-key",  # pragma: allowlist secret
                eia_emission_factors={"NG": 1000.0, "WND": 0.0},
            )
        )
        registry = build_source_registry(config, client)
        respx.get(EIA_URL).mock(httpx.Response(200, json=_eia_hour(NG=500, WND=500)))

        series = await registry.for_region("US-CISO").fetch_range(
            "US-CISO", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 1, tzinfo=UTC)
        )

        # 500*1000 + 500*0 over 1000 MWh — the overridden table, not the default
        # 490/11 pair, which would give 250.5.
        assert series[0].intensity_gco2_kwh == pytest.approx(500.0)

    @respx.mock
    async def test_the_configured_unattributed_limit_is_enforced(self, client: httpx.AsyncClient):
        config = settings(
            **sources_settings(
                regions=["US-CISO"],
                region_source_map={"US-CISO": "eia"},
                eia_api_key="fixture-only-not-a-key",  # pragma: allowlist secret
                eia_max_unattributed_share=0.0,
            )
        )
        registry = build_source_registry(config, client)
        # A single unattributable MWh now exceeds the limit.
        respx.get(EIA_URL).mock(httpx.Response(200, json=_eia_hour(NG=500, OTH=1)))

        series = await registry.for_region("US-CISO").fetch_range(
            "US-CISO", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 1, tzinfo=UTC)
        )

        assert series == []


class TestWeatherSource:
    def test_a_region_without_a_centroid_fails_at_startup(self, client: httpx.AsyncClient):
        # Weather needs no key, so a missing centroid is the only thing that can
        # be absent — and it would otherwise surface at the first poll.
        config = settings(
            **sources_settings(
                regions=["ZZ"],
                region_source_map={"ZZ": "uk_nationalgrid"},
                region_centroids={"UK": (54.0, -2.0)},
            )
        )

        with pytest.raises(ConfigError, match="REGION_CENTROIDS"):
            build_weather_source(config, client)

    def test_configured_centroids_are_passed_through(self, client: httpx.AsyncClient):
        config = settings(
            **sources_settings(
                regions=["UK"],
                region_source_map={"UK": "uk_nationalgrid"},
                region_centroids={"UK": (51.5, -0.1)},
            )
        )

        source = build_weather_source(config, client)

        assert source.supports_region("UK") is True
        assert source.supports_region("IN") is False


class TestHttpClient:
    async def test_the_configured_timeout_is_applied(self):
        """A source without a timeout waits forever on a hung socket.

        It would take the collector's loop with it, and a stalled collector looks
        identical to a grid that stopped changing.
        """
        config = settings(**sources_settings(http_timeout_s=7))

        async with make_http_client(config) as http:
            assert http.timeout.read == 7.0
