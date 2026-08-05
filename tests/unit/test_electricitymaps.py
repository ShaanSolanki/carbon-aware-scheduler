"""Electricity Maps adapter (T1.3).

Hand-authored fixtures, no key (B9) — see `tests/fixtures/electricitymaps/README.md`
and D-016.

What is actually worth pinning here is the **licence boundary**, because it is a
capability difference the thesis depends on: history is paid, and a free-tier key
must never be able to produce a short series that a results table would treat as
history.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from freezegun import freeze_time
from pydantic import SecretStr
from tenacity import wait_none

from cas.core.errors import ConfigError, SourceUnavailableError
from cas.data.sources.base import CarbonSource
from cas.data.sources.electricitymaps import (
    BASE_URL,
    FORECAST_PATH,
    HISTORY_PATH,
    LATEST_PATH,
    PAST_RANGE_PATH,
    ElectricityMapsSource,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "electricitymaps"

#: Not a credential — respx never forwards the request.
TOKEN = SecretStr("fixture-only-not-a-token")

NOW = "2026-07-01T00:30:00Z"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def url(path: str) -> str:
    return f"{BASE_URL}{path}"


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def make_source(client: httpx.AsyncClient, **kwargs: Any) -> ElectricityMapsSource:
    return ElectricityMapsSource(client, TOKEN, retry_wait=wait_none(), **kwargs)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d/h


class TestContract:
    def test_satisfies_the_carbon_source_protocol(self, client: httpx.AsyncClient):
        assert isinstance(make_source(client), CarbonSource)

    def test_a_missing_key_is_a_config_error(self, client: httpx.AsyncClient):
        with pytest.raises(ConfigError, match="ELECTRICITYMAPS_API_KEY"):
            ElectricityMapsSource(client, SecretStr(""))

    @pytest.mark.parametrize(
        ("region", "supported"), [("UK", True), ("IN", True), ("GB", False), ("ZZ", False)]
    )
    def test_region_support_follows_the_zone_table(
        self, client: httpx.AsyncClient, region: str, supported: bool
    ):
        # The zone codes are theirs: the UK's national grid is `GB`, and our
        # region key is `UK`. A mapping makes that visible instead of hiding it
        # in string manipulation.
        assert make_source(client).supports_region(region) is supported

    def test_zones_can_be_overridden(self, client: httpx.AsyncClient):
        source = make_source(client, zones={"ZZ": "XX"})
        assert source.supports_region("ZZ") is True
        assert source.supports_region("UK") is False

    @respx.mock
    async def test_an_unmapped_region_fails_permanently(self, client: httpx.AsyncClient):
        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range("ZZ", utc(2026, 7, 1), utc(2026, 7, 2))
        assert exc.value.transient is False
        assert respx.calls.call_count == 0

    @respx.mock
    async def test_naive_datetimes_are_rejected(self, client: httpx.AsyncClient):
        # Naive datetimes are the thing under test, hence the suppressions.
        naive_start = datetime(2026, 7, 1)  # noqa: DTZ001
        naive_end = datetime(2026, 7, 2)  # noqa: DTZ001

        with pytest.raises(ValueError, match="timezone-naive"):
            await make_source(client).fetch_range("UK", naive_start, naive_end)

    @respx.mock
    async def test_an_empty_range_makes_no_request(self, client: httpx.AsyncClient):
        assert await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1)) == []
        assert respx.calls.call_count == 0


class TestTierDetection:
    """History is a paid feature, and that changes what the source may be used for.

    `supports_history` gates backfill, training and evaluation. Defaulting it to
    False means an unprobed or free-tier key can never be picked up by the paths
    whose numbers reach the thesis.
    """

    def test_history_is_unsupported_until_probed(self, client: httpx.AsyncClient):
        # Not "we asked and the answer was no" — "we have not asked". The safe
        # direction is the same either way.
        assert make_source(client).supports_history is False

    @respx.mock
    async def test_a_403_downgrades_capability_instead_of_raising(self, client: httpx.AsyncClient):
        route = respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(403, text="forbidden"))
        source = make_source(client)

        assert await source.detect_history_support() is False
        assert source.supports_history is False
        # A licence boundary is not an outage: it must not consume a retry budget.
        assert route.call_count == 1

    @respx.mock
    async def test_a_successful_probe_enables_history(self, client: httpx.AsyncClient):
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=load("past_range.json")))
        source = make_source(client)

        assert await source.detect_history_support() is True
        assert source.supports_history is True

    @respx.mock
    async def test_the_probe_result_is_cached(self, client: httpx.AsyncClient):
        route = respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(403))
        source = make_source(client)

        await source.detect_history_support()
        await source.detect_history_support()

        # Detection costs a request, so it happens once and where a caller can see
        # it — never behind an attribute access.
        assert route.call_count == 1

    @respx.mock
    async def test_a_real_outage_during_detection_still_raises(self, client: httpx.AsyncClient):
        # A 503 says nothing about the tier. Swallowing it would permanently
        # mark a paid key as free because of one bad minute.
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(503))

        with pytest.raises(SourceUnavailableError):
            await make_source(client, max_retries=1).detect_history_support()


class TestHistory:
    @respx.mock
    async def test_a_free_tier_key_refuses_rather_than_serving_a_partial_series(
        self, client: httpx.AsyncClient
    ):
        """The failure this prevents is the dangerous one.

        Falling back to the 24-hour `/history` window here would return real,
        correct, recent data for a request that asked for a year — and every
        number computed from it would be wrong in a way that looks plausible
        (CONVENTIONS §10.5).
        """
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(403))
        source = make_source(client)

        with pytest.raises(SourceUnavailableError, match="paid tier") as exc:
            await source.fetch_range("UK", utc(2026, 1, 1), utc(2026, 7, 1))

        assert exc.value.transient is False
        assert source.supports_history is False

    @respx.mock
    async def test_a_paid_tier_serves_the_half_open_range(self, client: httpx.AsyncClient):
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=load("past_range.json")))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))

        # The fixture holds 00:00 to 03:00; 03:00 is outside `[start, end)`.
        assert [observation.ts for observation in series] == [
            utc(2026, 7, 1),
            utc(2026, 7, 1, 1),
            utc(2026, 7, 1, 2),
        ]
        assert [observation.intensity_gco2_kwh for observation in series] == [240.0, 235.0, 228.0]
        assert all(observation.region == "UK" for observation in series)

    @respx.mock
    async def test_a_successful_range_confirms_the_paid_tier(self, client: httpx.AsyncClient):
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=load("past_range.json")))
        source = make_source(client)

        await source.fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert source.supports_history is True

    @respx.mock
    async def test_recent_uses_the_free_tier_history_window(self, client: httpx.AsyncClient):
        route = respx.get(url(HISTORY_PATH)).mock(httpx.Response(200, json=load("history.json")))

        series = await make_source(client).fetch_recent("UK")

        assert [observation.ts for observation in series] == [
            utc(2026, 6, 30, 22),
            utc(2026, 6, 30, 23),
            utc(2026, 7, 1),
        ]
        assert route.calls[0].request.url.params["zone"] == "GB"

    @respx.mock
    async def test_estimated_flags_come_from_the_upstream(self, client: httpx.AsyncClient):
        # Better than the UK adapter's situation, where estimated-ness has to be
        # inferred from a null field.
        respx.get(url(HISTORY_PATH)).mock(httpx.Response(200, json=load("history.json")))

        series = await make_source(client).fetch_recent("UK")

        assert [observation.is_estimated for observation in series] == [False, True, False]

    @respx.mock
    async def test_latest_returns_a_single_observation(self, client: httpx.AsyncClient):
        respx.get(url(LATEST_PATH)).mock(httpx.Response(200, json=load("latest.json")))

        observation = await make_source(client).fetch_latest("UK")

        assert observation is not None
        assert observation.intensity_gco2_kwh == 218.0
        assert observation.ts == utc(2026, 7, 1)


class TestForecast:
    @respx.mock
    @freeze_time(NOW)
    async def test_forecast_targets_are_stamped_with_the_issue_time(
        self, client: httpx.AsyncClient
    ):
        # Without `ts_issued` the T2.2 baseline comparison leaks and the results
        # chapter is invalid (RESULTS-CONTRACT §2).
        respx.get(url(FORECAST_PATH)).mock(httpx.Response(200, json=load("forecast.json")))

        forecasts = await make_source(client).fetch_forecast("UK")

        assert forecasts is not None
        assert len(forecasts) == 3
        assert all(f.ts_issued == utc(2026, 7, 1, 0, 30) for f in forecasts)
        assert [f.ts_target for f in forecasts] == [
            utc(2026, 7, 1, 1),
            utc(2026, 7, 1, 2),
            utc(2026, 7, 1, 3),
        ]

    @respx.mock
    @freeze_time("2026-07-01T02:30:00Z")
    async def test_targets_already_in_the_past_are_dropped(self, client: httpx.AsyncClient):
        respx.get(url(FORECAST_PATH)).mock(httpx.Response(200, json=load("forecast.json")))

        forecasts = await make_source(client).fetch_forecast("UK")

        assert forecasts is not None
        assert [f.ts_target for f in forecasts] == [utc(2026, 7, 1, 3)]

    @respx.mock
    async def test_a_tier_without_forecasts_returns_none_rather_than_failing(
        self, client: httpx.AsyncClient
    ):
        """A missing baseline degrades the evaluation chapter; it does not break
        the scheduler. `fetch_forecast` is documented as optional for every source,
        so None is the honest answer here."""
        respx.get(url(FORECAST_PATH)).mock(httpx.Response(402, text="payment required"))

        assert await make_source(client).fetch_forecast("UK") is None


class TestEmissionFactorBasis:
    @respx.mock
    async def test_a_different_factor_basis_is_refused(self, client: httpx.AsyncClient):
        """Our UK and EIA intensities are both lifecycle figures.

        A zone answering with direct-only (combustion) factors would roughly halve
        its numbers, and a cross-region results table would compare two different
        quantities while every value still looked reasonable.
        """
        payload = load("past_range.json")
        payload["data"][0]["emissionFactorType"] = "direct"
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=payload))

        with pytest.raises(SourceUnavailableError, match="lifecycle") as exc:
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))
        assert exc.value.transient is False

    @respx.mock
    async def test_the_basis_check_can_be_disabled_deliberately(self, client: httpx.AsyncClient):
        payload = load("past_range.json")
        payload["data"][0]["emissionFactorType"] = "direct"
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=payload))

        series = await make_source(client, required_factor_type=None).fetch_range(
            "UK", utc(2026, 7, 1), utc(2026, 7, 1, 3)
        )

        assert len(series) == 3


class TestMalformedRecords:
    """A record we cannot read is skipped, never guessed at."""

    @respx.mock
    async def test_a_record_without_a_timestamp_is_skipped(self, client: httpx.AsyncClient):
        payload = load("past_range.json")
        del payload["data"][0]["datetime"]
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert [observation.ts for observation in series] == [
            utc(2026, 7, 1, 1),
            utc(2026, 7, 1, 2),
        ]

    @respx.mock
    async def test_a_timestamp_without_an_offset_is_skipped(self, client: httpx.AsyncClient):
        # A naive timestamp is ambiguous, and guessing UTC would silently shift a
        # value by hours (ARCHITECTURE §4 — every datetime is aware).
        payload = load("past_range.json")
        payload["data"][0]["datetime"] = "2026-07-01T00:00:00"
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert len(series) == 2

    @respx.mock
    async def test_a_null_intensity_is_skipped(self, client: httpx.AsyncClient):
        payload = load("past_range.json")
        payload["data"][1]["carbonIntensity"] = None
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert [observation.ts for observation in series] == [utc(2026, 7, 1), utc(2026, 7, 1, 2)]

    @respx.mock
    async def test_an_unreadable_latest_payload_yields_none(self, client: httpx.AsyncClient):
        respx.get(url(LATEST_PATH)).mock(httpx.Response(200, json={"zone": "GB"}))

        assert await make_source(client).fetch_latest("UK") is None

    @respx.mock
    async def test_a_response_with_no_series_key_yields_an_empty_series(
        self, client: httpx.AsyncClient
    ):
        respx.get(url(PAST_RANGE_PATH)).mock(httpx.Response(200, json={"zone": "GB"}))

        assert (
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1, 3)) == []
        )

    @respx.mock
    async def test_forecast_records_without_a_target_are_skipped(self, client: httpx.AsyncClient):
        payload = load("forecast.json")
        payload["forecast"][0]["carbonIntensity"] = None
        del payload["forecast"][1]["datetime"]
        respx.get(url(FORECAST_PATH)).mock(httpx.Response(200, json=payload))

        with freeze_time(NOW):
            forecasts = await make_source(client).fetch_forecast("UK")

        assert forecasts is not None
        assert [f.ts_target for f in forecasts] == [utc(2026, 7, 1, 3)]

    async def test_detection_with_no_zones_configured_asks_nothing(self, client: httpx.AsyncClient):
        # Nothing to probe with. Answering False without a request is the honest
        # result, and it keeps the source out of every history-capable path.
        with respx.mock:
            source = make_source(client, zones={})
            assert await source.detect_history_support() is False
            assert respx.calls.call_count == 0


class TestSecrets:
    @respx.mock
    async def test_the_token_travels_in_a_header_not_the_query_string(
        self, client: httpx.AsyncClient
    ):
        # A URL ends up in logs, error messages and proxy access logs
        # (CONVENTIONS §4).
        route = respx.get(url(LATEST_PATH)).mock(httpx.Response(200, json=load("latest.json")))

        await make_source(client).fetch_latest("UK")

        request = route.calls[0].request
        assert request.headers["auth-token"] == TOKEN.get_secret_value()
        assert TOKEN.get_secret_value() not in str(request.url)

    @respx.mock
    async def test_the_token_never_reaches_an_error_message(self, client: httpx.AsyncClient):
        respx.get(url(LATEST_PATH)).mock(httpx.Response(500, text="boom"))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client, max_retries=0).fetch_latest("UK")

        secret = TOKEN.get_secret_value()
        assert secret not in str(exc.value)
        assert all(secret not in str(value) for value in exc.value.context.values())
