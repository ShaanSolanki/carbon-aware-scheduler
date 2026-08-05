"""EIA fuel-mix adapter (T1.3).

The fixtures here are **hand-authored from the API documentation**, not recorded —
no key existed (B8). See `tests/fixtures/eia/README.md` and D-016. So these tests
deliberately pin the part that is ours: the derivation arithmetic, the exclusion
rules, pagination, and the inclusive-`end` filter. They make no claim about the
upstream's real response shape.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr
from tenacity import wait_none

from cas.core.errors import ConfigError, SourceUnavailableError
from cas.data.sources.base import CarbonSource
from cas.data.sources.eia import (
    BASE_URL,
    EMISSION_FACTORS_G_PER_KWH,
    MAX_PAGE_SIZE,
    EIASource,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "eia"

#: Not a credential — the adapter only needs a non-empty string, and respx never
#: forwards the request.
KEY = SecretStr("fixture-only-not-a-key")

REGION = "US-CISO"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = payload["response"]["data"]
    return data


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def make_source(client: httpx.AsyncClient, **kwargs: Any) -> EIASource:
    return EIASource(client, KEY, retry_wait=wait_none(), **kwargs)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d/h


class TestContract:
    def test_satisfies_the_carbon_source_protocol(self, client: httpx.AsyncClient):
        assert isinstance(make_source(client), CarbonSource)

    def test_history_is_supported(self, client: httpx.AsyncClient):
        # Hourly fuel mix reaches back to 2018, so this source may back a
        # backfill and an evaluation window.
        assert make_source(client).supports_history is True

    @pytest.mark.parametrize(
        ("region", "supported"),
        [("US-CISO", True), ("US-PJM", True), ("UK", False), ("US-", False), ("", False)],
    )
    def test_region_support_requires_the_us_prefix(
        self, client: httpx.AsyncClient, region: str, supported: bool
    ):
        assert make_source(client).supports_region(region) is supported

    def test_a_missing_key_is_a_config_error_not_a_runtime_one(self, client: httpx.AsyncClient):
        # Failing at construction keeps the failure at startup. Deferring it to
        # the first poll means discovering it in production (CONVENTIONS §4).
        with pytest.raises(ConfigError, match="EIA_API_KEY"):
            EIASource(client, SecretStr("   "))

    def test_page_size_above_the_api_limit_is_refused(self, client: httpx.AsyncClient):
        with pytest.raises(ValueError, match=f"{MAX_PAGE_SIZE}-row"):
            make_source(client, page_size=MAX_PAGE_SIZE + 1)

    @respx.mock
    async def test_an_unsupported_region_fails_permanently_without_a_request(
        self, client: httpx.AsyncClient
    ):
        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))
        assert exc.value.transient is False
        assert respx.calls.call_count == 0

    @respx.mock
    async def test_naive_datetimes_are_rejected(self, client: httpx.AsyncClient):
        # Naive datetimes are the thing under test, hence the suppressions.
        naive_start = datetime(2026, 7, 1)  # noqa: DTZ001
        naive_end = datetime(2026, 7, 2)  # noqa: DTZ001

        with pytest.raises(ValueError, match="timezone-naive"):
            await make_source(client).fetch_range(REGION, naive_start, naive_end)

    @respx.mock
    async def test_no_forward_forecast_is_published(self, client: httpx.AsyncClient):
        # None, not a persistence rule dressed up as an operator baseline
        # (RESULTS-CONTRACT §5).
        assert await make_source(client).fetch_forecast(REGION) is None
        assert respx.calls.call_count == 0


class TestDerivation:
    """The weighted mean, and what is left out of it.

    Values are hand-computed in the assertions so a change in the emission factors
    cannot silently agree with itself.
    """

    @respx.mock
    async def test_intensity_is_the_generation_weighted_mean(self, client: httpx.AsyncClient):
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        # COL 100*820 + NG 400*490 + WND 300*11 + SUN 200*48 = 290_900 over
        # 1000 MWh of attributable generation.
        assert len(series) == 1
        assert series[0].intensity_gco2_kwh == pytest.approx(290.9)
        assert series[0].ts == utc(2026, 7, 1)
        assert series[0].region == REGION

    @respx.mock
    async def test_every_value_is_flagged_estimated(self, client: httpx.AsyncClient):
        # This number is our arithmetic over published factors, not an operator's
        # settled figure. Reporting it as measured would put an assumption into
        # the thesis dressed as an observation (CONVENTIONS §10.4).
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert all(observation.is_estimated for observation in series)

    @respx.mock
    async def test_unattributable_fuel_is_excluded_rather_than_assigned_a_factor(
        self, client: httpx.AsyncClient
    ):
        """`OTH` must not shift the mean.

        The fixture carries 50 MWh of `OTH`. If it were quietly given a gas-like
        factor the answer would be 300.4 instead of 290.9 — a 3% error that no
        test would notice and that would be indistinguishable from a real change
        in the grid mix.
        """
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series[0].intensity_gco2_kwh == pytest.approx(290.9)

    @respx.mock
    async def test_storage_is_excluded_even_when_charging(self, client: httpx.AsyncClient):
        """The fixture's `BAT` row is -20 MWh.

        Storage is not generation, and a negative value in the denominator would
        inflate the intensity. Dropping the row to prove it: the answer must not
        move.
        """
        with_battery = load("fuel_mix_hour.json")
        without_battery = load("fuel_mix_hour.json")
        without_battery["response"]["data"] = [
            row for row in rows(without_battery) if row["fueltype"] != "BAT"
        ]
        # `total` has to follow the row count, or the adapter correctly keeps
        # paginating for the row we just deleted.
        without_battery["response"]["total"] = str(len(rows(without_battery)))
        respx.get(BASE_URL).mock(
            side_effect=[
                httpx.Response(200, json=with_battery),
                httpx.Response(200, json=without_battery),
            ]
        )
        source = make_source(client)

        charging = await source.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))
        absent = await source.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert charging[0].intensity_gco2_kwh == pytest.approx(290.9)
        assert absent[0].intensity_gco2_kwh == charging[0].intensity_gco2_kwh

    @respx.mock
    async def test_negative_output_from_a_generating_fuel_is_dropped_not_clamped(
        self, client: httpx.AsyncClient
    ):
        """A negative coal or wind figure is a data error, not charging.

        Clamping it to zero would keep it in the denominator and pull the mean
        toward the remaining fuels; dropping it says "we do not know what wind did
        this hour", which is true.
        """
        payload = load("fuel_mix_hour.json")
        for row in rows(payload):
            if row["fueltype"] == "WND":
                row["value"] = "-300"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        # COL 100*820 + NG 400*490 + SUN 200*48 = 287_600 over 700 MWh.
        assert series[0].intensity_gco2_kwh == pytest.approx(287_600 / 700)

    @respx.mock
    async def test_a_mostly_unattributable_hour_is_dropped_not_reported(
        self, client: httpx.AsyncClient
    ):
        """When most of the mix is unlabelled, the number stops meaning anything.

        With `OTH` at 800 MWh against 1000 attributable, the derived figure would
        describe only the fuels that happened to be labelled. Reporting it would be
        a claim the data cannot support, so the hour is dropped and logged.
        """
        payload = load("fuel_mix_hour.json")
        for row in rows(payload):
            if row["fueltype"] == "OTH":
                row["value"] = "800"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series == []

    @respx.mock
    async def test_an_hour_with_no_attributable_fuel_yields_nothing(
        self, client: httpx.AsyncClient
    ):
        payload = load("fuel_mix_hour.json")
        payload["response"]["data"] = [
            row for row in rows(payload) if row["fueltype"] in {"OTH", "BAT"}
        ]
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series == []

    @respx.mock
    async def test_an_unknown_fuel_code_is_excluded_not_guessed(self, client: httpx.AsyncClient):
        """A fuel code the EIA adds later must not be silently priced.

        It is excluded and warned about, which is why the share limit exists — if
        enough of the mix becomes unknown, the hour drops out instead of quietly
        describing a shrinking subset of the grid.
        """
        payload = load("fuel_mix_hour.json")
        for row in rows(payload):
            if row["fueltype"] == "OTH":
                row["fueltype"] = "GEO"  # geothermal: real EIA code, no factor here
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series[0].intensity_gco2_kwh == pytest.approx(290.9)

    def test_the_factor_table_is_the_documented_assumption_set(self):
        # Guards RESULTS-CONTRACT §4: a factor changed in code without the
        # document being updated is exactly the drift the honesty rules exist to
        # prevent, and the thesis quotes these numbers.
        assert EMISSION_FACTORS_G_PER_KWH == {
            "COL": 820.0,
            "NG": 490.0,
            "OIL": 650.0,
            "NUC": 12.0,
            "WAT": 24.0,
            "SUN": 48.0,
            "WND": 11.0,
        }


class TestRangeSemantics:
    @respx.mock
    async def test_the_inclusive_upstream_end_does_not_leak_an_extra_hour(
        self, client: httpx.AsyncClient
    ):
        """The upstream's `end` is inclusive; this codebase is half-open.

        The fixture holds hours 00, 01 and 02. A request for `[00, 02)` must yield
        two observations. One extra hour per request is how a backfill of 90
        windows acquires 90 duplicate-looking rows and a skewed mean.
        """
        route = respx.get(BASE_URL).mock(httpx.Response(200, json=load("three_hours.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 2))

        assert [observation.ts for observation in series] == [utc(2026, 7, 1), utc(2026, 7, 1, 1)]
        # And the request itself asked for one hour less than the exclusive end.
        assert route.calls[0].request.url.params["end"] == "2026-07-01T01"
        assert route.calls[0].request.url.params["start"] == "2026-07-01T00"

    @respx.mock
    async def test_hourly_frequency_and_ascending_sort_are_requested(
        self, client: httpx.AsyncClient
    ):
        route = respx.get(BASE_URL).mock(httpx.Response(200, json=load("three_hours.json")))

        await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        params = route.calls[0].request.url.params
        assert params["frequency"] == "hourly"
        assert params["facets[respondent][]"] == "CISO"
        assert params["sort[0][direction]"] == "asc"

    async def test_an_empty_range_makes_no_request(self, client: httpx.AsyncClient):
        with respx.mock:
            series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1))
            assert series == []
            assert respx.calls.call_count == 0

    @respx.mock
    async def test_the_series_is_sorted_and_free_of_duplicates(self, client: httpx.AsyncClient):
        payload = load("three_hours.json")
        # Duplicate the first hour's rows, as a page boundary would.
        payload["response"]["data"] = rows(payload) + rows(payload)[:2]
        payload["response"]["total"] = str(len(payload["response"]["data"]))
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        timestamps = [observation.ts for observation in series]
        assert timestamps == sorted(timestamps)
        assert len(set(timestamps)) == len(timestamps) == 3


class TestPagination:
    """The 5000-row cap.

    Hourly data with ~8 fuel types is ~8 rows per hour, so one page covers ~26
    days. A three-month backfill that ignores `total` returns a truncated series
    that looks exactly like real data.
    """

    @respx.mock
    async def test_all_pages_are_fetched_until_total_is_reached(self, client: httpx.AsyncClient):
        route = respx.get(BASE_URL).mock(
            side_effect=[
                httpx.Response(200, json=load("page1.json")),
                httpx.Response(200, json=load("page2.json")),
            ]
        )

        series = await make_source(client, page_size=4).fetch_range(
            REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3)
        )

        assert [observation.ts for observation in series] == [
            utc(2026, 7, 1),
            utc(2026, 7, 1, 1),
            utc(2026, 7, 1, 2),
        ]
        assert route.call_count == 2
        # The second request must move the offset, or it re-reads page one forever.
        assert route.calls[0].request.url.params["offset"] == "0"
        assert route.calls[1].request.url.params["offset"] == "4"
        assert route.calls[0].request.url.params["length"] == "4"

    @respx.mock
    async def test_a_single_page_that_covers_total_stops_after_one_request(
        self, client: httpx.AsyncClient
    ):
        route = respx.get(BASE_URL).mock(httpx.Response(200, json=load("three_hours.json")))

        await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert route.call_count == 1

    @respx.mock
    async def test_stopping_short_of_total_is_a_failure_not_a_short_series(
        self, client: httpx.AsyncClient
    ):
        """An empty page before `total` must raise.

        Accepting it would turn a partial upstream response into a gap that looks
        like a flat spell on the grid — and a flat spell is something the
        scheduler will happily optimise against.
        """
        truncated = load("page1.json")
        truncated["response"]["total"] = "20"
        empty = load("page2.json")
        empty["response"]["total"] = "20"
        empty["response"]["data"] = []
        respx.get(BASE_URL).mock(
            side_effect=[httpx.Response(200, json=truncated), httpx.Response(200, json=empty)]
        )

        with pytest.raises(SourceUnavailableError, match="stopped paginating") as exc:
            await make_source(client, page_size=4).fetch_range(
                REGION, utc(2026, 7, 1), utc(2026, 7, 1, 5)
            )
        assert exc.value.transient is True


class TestUpstreamContract:
    @respx.mock
    async def test_a_non_hourly_frequency_is_refused(self, client: httpx.AsyncClient):
        """Daily rows parsed as hourly would put a day's generation on one hour.

        The remaining 23 hours would simply be missing, and the scheduler would
        optimise over the hole.
        """
        payload = load("three_hours.json")
        payload["response"]["frequency"] = "daily"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        with pytest.raises(SourceUnavailableError, match="expected hourly data") as exc:
            await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))
        assert exc.value.transient is False

    @respx.mock
    async def test_a_missing_response_object_is_a_shape_error(self, client: httpx.AsyncClient):
        respx.get(BASE_URL).mock(httpx.Response(200, json={"apiVersion": "2.1.8"}))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape"):
            await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

    @respx.mock
    async def test_a_json_boolean_is_not_read_as_a_number(self, client: httpx.AsyncClient):
        # `True` would otherwise become 1.0 MWh of generation. Python says
        # isinstance(True, int) is True, so this needs an explicit guard.
        payload = load("fuel_mix_hour.json")
        for row in rows(payload):
            if row["fueltype"] == "NG":
                row["value"] = True
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        # NG dropped entirely: COL 100*820 + WND 300*11 + SUN 200*48 = 94_900 / 600.
        assert series[0].intensity_gco2_kwh == pytest.approx(94_900 / 600)

    @respx.mock
    async def test_a_non_list_data_field_is_a_permanent_shape_error(
        self, client: httpx.AsyncClient
    ):
        """Not a short page.

        Both look like "fewer rows than `total`", but only one is worth retrying.
        Treating a changed contract as a transient stall would retry it until the
        budget ran out and then report an outage that never happened.
        """
        payload = load("fuel_mix_hour.json")
        payload["response"]["data"] = {"unexpected": "object"}
        route = respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        with pytest.raises(SourceUnavailableError, match="not a list") as exc:
            await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert exc.value.transient is False
        assert route.call_count == 1

    @respx.mock
    async def test_a_missing_total_stops_after_one_page(self, client: httpx.AsyncClient):
        # Without `total` there is no way to know whether more pages exist.
        # Stopping is the only safe option; looping forever is not.
        payload = load("fuel_mix_hour.json")
        del payload["response"]["total"]
        route = respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert len(series) == 1
        assert route.call_count == 1

    @respx.mock
    async def test_unparseable_rows_are_skipped_not_fatal(self, client: httpx.AsyncClient):
        payload = load("three_hours.json")
        payload["response"]["data"] = [
            {"period": "not-a-date", "fueltype": "NG", "value": "500"},
            {"period": "2026-07-01T00", "fueltype": "NG", "value": "not-a-number"},
            *rows(payload)[:2],
        ]
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert len(series) == 1


class TestFailureHandling:
    @respx.mock
    async def test_repeated_5xx_exhausts_a_finite_budget(self, client: httpx.AsyncClient):
        route = respx.get(BASE_URL).mock(httpx.Response(503))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client, max_retries=2).fetch_range(
                REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3)
            )

        assert exc.value.transient is True
        assert route.call_count == 3  # the initial attempt plus two retries

    @respx.mock
    async def test_a_404_is_not_retried(self, client: httpx.AsyncClient):
        route = respx.get(BASE_URL).mock(httpx.Response(404, text="no such route"))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        assert exc.value.transient is False
        assert route.call_count == 1

    @respx.mock
    async def test_the_api_key_never_reaches_an_error_message(self, client: httpx.AsyncClient):
        """The key travels as a query parameter, so the URL is a secret.

        Error messages and log lines are the wrong place for it, which is why the
        adapter passes an explicit `label` instead of letting the fetcher name the
        request by its URL (CONVENTIONS §4).
        """
        respx.get(BASE_URL).mock(httpx.Response(500, text="upstream boom"))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client, max_retries=0).fetch_range(
                REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3)
            )

        secret = KEY.get_secret_value()
        assert secret not in str(exc.value)
        assert secret not in repr(exc.value)
        assert all(secret not in str(v) for v in exc.value.context.values())
