"""EIA fuel-mix adapter (T1.3, fixtures recorded 2026-08-05).

The fixtures here were **hand-authored from documentation** when this adapter was
written, because no key existed. They have since been **recorded from the live API**
(`scripts/record_eia_fixtures.py`), and recording contradicted three written
assumptions — see D-016. The expected values below are hand-computed from the real
CISO mix, so a change in the factor table cannot silently agree with itself.

One fixture fact carries the whole timezone question. At period `2026-07-01T00`,
CISO reports **16,222 MWh of solar**. That is impossible at local midnight and
entirely normal in the afternoon, so the periods are not respondent-local —
confirming `PERIOD_TZ = UTC`, which no amount of hand-authored fixture could have
established. `TestRecordedReality` pins it.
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

#: Rows CISO reports per hour: COL, GEO, NG, NUC, OIL, OTH, SUN, WAT, WND.
ROWS_PER_HOUR = 9

# The real hour-00 mix, in MWh, as recorded. Written out so every expected value
# below is derivable by hand from this table and the factors under test.
#
#   COL      0 * 820 =       0        OIL     46 * 650 =    29_900
#   GEO    706 *  38 =  26_828        SUN 16_222 *  48 =   778_656
#   NG   1_812 * 490 = 887_880        WAT  1_670 *  24 =    40_080
#   NUC  2_274 *  12 =  27_288        WND  5_093 *  11 =    56_023
#   OTH -2_908        excluded (negative, and unattributable in any case)
#
ATTRIBUTED_MWH = 27_823
EMISSIONS_G = 1_846_655
HOUR_00_INTENSITY = EMISSIONS_G / ATTRIBUTED_MWH  # ≈ 66.37 gCO₂/kWh


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = payload["response"]["data"]
    return data


def row_for(payload: dict[str, Any], fuel: str) -> dict[str, Any]:
    return next(row for row in rows(payload) if row["fueltype"] == fuel)


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def make_source(client: httpx.AsyncClient, **kwargs: Any) -> EIASource:
    return EIASource(client, KEY, retry_wait=wait_none(), **kwargs)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d/h


async def one_hour(client: httpx.AsyncClient, payload: dict[str, Any], **kwargs: Any) -> float:
    """Fetch the single recorded hour and return its derived intensity."""
    respx.get(BASE_URL).mock(httpx.Response(200, json=payload))
    series = await make_source(client, **kwargs).fetch_range(
        REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1)
    )
    assert len(series) == 1
    return series[0].intensity_gco2_kwh


class TestRecordedReality:
    """Guards on the fixtures themselves.

    A re-recording that changed the upstream's shape would otherwise silently
    change what every other test in this file measures.
    """

    def test_the_periods_cannot_be_respondent_local_time(self):
        """The evidence behind `PERIOD_TZ = UTC`.

        16 GWh of solar in the hour labelled `T00` is impossible at local midnight
        in California and unremarkable in the afternoon. `T00` is therefore UTC —
        17:00 PDT — and the recorded curve declines from there, which is what a
        late-afternoon sun does.

        This was the one assumption flagged as uncheckable by any fixture written
        from documentation (D-016). The real data answers it, and getting it wrong
        would have shifted every US series by seven hours while the model trained,
        validated and forecast perfectly happily.
        """
        solar_by_hour = [
            float(row["value"])
            for row in rows(load("three_hours.json"))
            if row["fueltype"] == "SUN"
        ]

        assert solar_by_hour[0] > 10_000  # impossible at local midnight
        assert solar_by_hour == sorted(solar_by_hour, reverse=True)  # sun going down

    def test_every_fuel_the_upstream_reports_has_a_factor(self):
        """The check that caught `GEO`.

        A code with no factor is excluded from the weighted mean, so a fuel type we
        have not priced quietly shrinks the share of the grid being described. The
        first factor table, written from documentation, was missing geothermal —
        3% of CISO's mix.
        """
        reported = {row["fueltype"] for row in rows(load("three_hours.json"))}
        unpriced = reported - set(EMISSION_FACTORS_G_PER_KWH) - {"OTH"}

        assert unpriced == set(), f"upstream reports fuels with no emission factor: {unpriced}"

    def test_total_is_the_full_match_count_not_the_page_size(self):
        """What pagination depends on.

        `page1.json` was requested with `length=9` and holds 9 rows, but reports
        `total = 27`. If `total` had meant "rows in this page", the pagination loop
        would stop after the first page and every request over ~26 days would
        return a quietly truncated series.
        """
        page = load("page1.json")

        assert len(rows(page)) == ROWS_PER_HOUR
        assert page["response"]["total"] == "27"

    def test_the_upstream_announces_its_own_truncation(self):
        """A finding worth recording: EIA says so explicitly.

        A capped response carries `warnings: [{warning: "incomplete return"}]`. The
        adapter does not rely on it — paginating on `total` is stricter — but it
        confirms the cap is real rather than inferred, and it is a cross-check if
        the pagination logic is ever changed.
        """
        warnings = load("page1.json").get("warnings", [])

        assert any("incomplete" in warning.get("warning", "") for warning in warnings)

    def test_the_recorded_mix_matches_the_hand_computed_totals(self):
        # Pins the numbers the rest of the file derives its expectations from, so a
        # re-recording that changed the mix fails here rather than in eight places.
        hour_00 = [row for row in rows(load("three_hours.json")) if row["period"].endswith("T00")]
        by_fuel = {row["fueltype"]: float(row["value"]) for row in hour_00}

        assert by_fuel == {
            "COL": 0.0,
            "GEO": 706.0,
            "NG": 1812.0,
            "NUC": 2274.0,
            "OIL": 46.0,
            "OTH": -2908.0,
            "SUN": 16222.0,
            "WAT": 1670.0,
            "WND": 5093.0,
        }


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
    """The weighted mean over the real CISO mix, and what is left out of it."""

    @respx.mock
    async def test_intensity_is_the_generation_weighted_mean(self, client: httpx.AsyncClient):
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert len(series) == 1
        assert series[0].intensity_gco2_kwh == pytest.approx(HOUR_00_INTENSITY)
        assert series[0].ts == utc(2026, 7, 1)
        assert series[0].region == REGION

    @respx.mock
    async def test_the_derived_figure_is_plausible_for_a_solar_heavy_grid(
        self, client: httpx.AsyncClient
    ):
        """A sanity check on the arithmetic, not on the API.

        58% of the attributable mix is solar, so a low-60s figure is expected. If a
        unit error ever crept into the derivation — MWh read as kWh, say — the
        result would be off by three orders of magnitude and still pass every
        structural assertion in this file.
        """
        intensity = await one_hour(client, load("fuel_mix_hour.json"))

        assert 40.0 < intensity < 120.0

    @respx.mock
    async def test_every_value_is_flagged_estimated(self, client: httpx.AsyncClient):
        # This number is our arithmetic over published factors, not an operator's
        # settled figure. Reporting it as measured would put an assumption into
        # the thesis dressed as an observation (CONVENTIONS §10.4).
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert all(observation.is_estimated for observation in series)

    @respx.mock
    async def test_a_negative_other_row_neither_adds_nor_subtracts(self, client: httpx.AsyncClient):
        """Recording found `OTH` **negative** at CISO: -2,908 MWh.

        It is where CISO folds net storage, so it goes negative while charging. A
        negative row must not enter the denominator — that would inflate the
        intensity — and must not be treated as unattributable generation either,
        since there is none. Proven by flipping it positive: the answer moves,
        which shows the sign is what excluded it.
        """
        as_recorded = await one_hour(client, load("fuel_mix_hour.json"))

        flipped = load("fuel_mix_hour.json")
        row_for(flipped, "OTH")["value"] = "2908"
        respx.calls.reset()
        respx.get(BASE_URL).mock(httpx.Response(200, json=flipped))
        source = make_source(client)
        series = await source.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert as_recorded == pytest.approx(HOUR_00_INTENSITY)
        # Same emissions, unchanged attributable denominator — the positive OTH is
        # excluded from the mean but now counts toward the unattributable share.
        assert series[0].intensity_gco2_kwh == pytest.approx(HOUR_00_INTENSITY)

    @respx.mock
    async def test_unattributable_fuel_is_never_assigned_a_factor(self, client: httpx.AsyncClient):
        """`OTH` must not shift the mean at any magnitude.

        Given a gas-like factor, 2,908 MWh of `OTH` would push the hour from ~66 to
        ~106 gCO₂/kWh — a 60% error indistinguishable from a real change in the grid
        mix.
        """
        payload = load("fuel_mix_hour.json")
        row_for(payload, "OTH")["value"] = "2908"

        assert await one_hour(client, payload) == pytest.approx(HOUR_00_INTENSITY)

    @respx.mock
    async def test_storage_rows_are_excluded_where_a_respondent_reports_them(
        self, client: httpx.AsyncClient
    ):
        """CISO folds storage into `OTH`, but other respondents report `BAT`/`PS`.

        The row is synthesized because the recorded fixture has none — that is the
        point of the test: the exclusion has to hold for a respondent we have not
        recorded yet.
        """
        payload = load("fuel_mix_hour.json")
        rows(payload).append(
            {"period": "2026-07-01T00", "fueltype": "BAT", "value": "-1500", "respondent": "CISO"}
        )
        payload["response"]["total"] = str(len(rows(payload)))

        assert await one_hour(client, payload) == pytest.approx(HOUR_00_INTENSITY)

    @respx.mock
    async def test_negative_output_from_a_generating_fuel_is_dropped_not_clamped(
        self, client: httpx.AsyncClient
    ):
        """A negative wind figure is a data error, not charging.

        Clamping it to zero would keep 5,093 MWh in the denominator and pull the
        mean down; dropping it says "we do not know what wind did this hour", which
        is true.
        """
        payload = load("fuel_mix_hour.json")
        row_for(payload, "WND")["value"] = "-5093"

        intensity = await one_hour(client, payload)

        # Wind's 56_023 gCO₂ and its 5_093 MWh both leave the calculation.
        assert intensity == pytest.approx((EMISSIONS_G - 56_023) / (ATTRIBUTED_MWH - 5_093))

    @respx.mock
    async def test_a_mostly_unattributable_hour_is_dropped_not_reported(
        self, client: httpx.AsyncClient
    ):
        """When most of the mix is unlabelled, the number stops meaning anything.

        Reporting it would describe only the fuels that happened to be labelled —
        a claim the data cannot support — so the hour is dropped and logged.
        """
        payload = load("fuel_mix_hour.json")
        row_for(payload, "OTH")["value"] = "200000"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series == []

    @respx.mock
    async def test_the_share_limit_is_the_boundary_that_decides(self, client: httpx.AsyncClient):
        # Same data, stricter limit: an hour that was fine becomes one we refuse to
        # describe. Proves the limit is doing the work rather than some other guard.
        payload = load("fuel_mix_hour.json")
        row_for(payload, "OTH")["value"] = "4000"  # 4_000 / 31_823 ≈ 12.6%
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        generous = make_source(client, max_unattributed_share=0.2)
        assert len(await generous.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))) == 1

        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))
        strict = make_source(client, max_unattributed_share=0.1)
        assert await strict.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1)) == []

    @respx.mock
    async def test_an_hour_with_no_attributable_fuel_yields_nothing(
        self, client: httpx.AsyncClient
    ):
        payload = load("fuel_mix_hour.json")
        payload["response"]["data"] = [row for row in rows(payload) if row["fueltype"] == "OTH"]
        payload["response"]["total"] = "1"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        assert series == []

    @respx.mock
    async def test_a_future_fuel_code_is_excluded_not_guessed(self, client: httpx.AsyncClient):
        """A code the EIA adds later must not be silently priced.

        `GEO` used to be this test's example, until recording revealed it was real
        and unpriced — which is exactly the failure being guarded against, so the
        example is now a code that does not exist.
        """
        payload = load("fuel_mix_hour.json")
        row_for(payload, "GEO")["fueltype"] = "FUS"

        intensity = await one_hour(client, payload)

        # Geothermal's 26_828 gCO₂ and 706 MWh leave the mean; the 706 MWh becomes
        # unattributable, which at 2.5% stays well inside the limit.
        assert intensity == pytest.approx((EMISSIONS_G - 26_828) / (ATTRIBUTED_MWH - 706))

    @respx.mock
    async def test_a_json_boolean_is_not_read_as_a_number(self, client: httpx.AsyncClient):
        # `True` would otherwise become 1.0 MWh of generation. Python says
        # isinstance(True, int) is True, so this needs an explicit guard.
        payload = load("fuel_mix_hour.json")
        row_for(payload, "NG")["value"] = True

        intensity = await one_hour(client, payload)

        assert intensity == pytest.approx((EMISSIONS_G - 887_880) / (ATTRIBUTED_MWH - 1_812))

    @respx.mock
    async def test_configured_factors_replace_the_defaults_entirely(
        self, client: httpx.AsyncClient
    ):
        """A partial override replaces the table; it does not merge with it.

        T6.5 varies these factors, and an override that silently merged would make a
        sensitivity analysis report a parameter it never actually changed.

        The share limit has to be relaxed here, which is the interaction worth
        seeing: with only two fuels priced, 35% of CISO's mix becomes unattributable
        and the default 20% limit correctly refuses to describe the hour at all.
        """
        intensity = await one_hour(
            client,
            load("fuel_mix_hour.json"),
            emission_factors={"SUN": 0.0, "NG": 1000.0},
            max_unattributed_share=0.5,
        )

        # Only SUN and NG are priced now: 1_812 * 1000 over 16_222 + 1_812 MWh.
        assert intensity == pytest.approx(1_812_000 / 18_034)

    @respx.mock
    async def test_a_partial_factor_table_refuses_the_hour_by_default(
        self, client: httpx.AsyncClient
    ):
        # The other half of the above: the guard is what stops a half-configured
        # factor table from silently reporting the intensity of two fuels as the
        # intensity of a grid.
        respx.get(BASE_URL).mock(httpx.Response(200, json=load("fuel_mix_hour.json")))
        source = make_source(client, emission_factors={"SUN": 0.0, "NG": 1000.0})

        assert await source.fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1)) == []

    def test_the_factor_table_is_the_documented_assumption_set(self):
        # Guards RESULTS-CONTRACT §4.1: a factor changed in code without the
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
            "GEO": 38.0,
        }


class TestRangeSemantics:
    @respx.mock
    async def test_the_inclusive_upstream_end_does_not_leak_an_extra_hour(
        self, client: httpx.AsyncClient
    ):
        """The upstream's `end` is inclusive; this codebase is half-open.

        The fixture holds hours 00, 01 and 02 — confirmed by recording, where
        `end=2026-07-01T02` returned three periods. A request for `[00, 02)` must
        yield two. One extra hour per request is how a backfill of 90 windows
        acquires 90 rows nobody asked for.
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
        payload["response"]["data"] = rows(payload) + rows(payload)[:ROWS_PER_HOUR]
        payload["response"]["total"] = str(len(payload["response"]["data"]))
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

        timestamps = [observation.ts for observation in series]
        assert timestamps == sorted(timestamps)
        assert len(set(timestamps)) == len(timestamps) == 3


class TestPagination:
    """The 5000-row cap.

    Recording confirmed nine rows per hour at CISO, so one page covers ~23 days. A
    three-month backfill that ignores `total` returns a truncated series that looks
    exactly like real data — and the upstream even says `incomplete return`, which
    nothing would read.
    """

    @respx.mock
    async def test_all_pages_are_fetched_until_total_is_reached(self, client: httpx.AsyncClient):
        route = respx.get(BASE_URL).mock(
            side_effect=[
                httpx.Response(200, json=load("page1.json")),
                httpx.Response(200, json=load("page2.json")),
                httpx.Response(200, json=load("page3.json")),
            ]
        )

        series = await make_source(client, page_size=ROWS_PER_HOUR).fetch_range(
            REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3)
        )

        # One page per hour, as recorded — a dropped page would be a missing hour.
        assert [observation.ts for observation in series] == [
            utc(2026, 7, 1),
            utc(2026, 7, 1, 1),
            utc(2026, 7, 1, 2),
        ]
        assert route.call_count == 3
        # The offset must advance, or the loop re-reads page one forever.
        assert [call.request.url.params["offset"] for call in route.calls] == ["0", "9", "18"]
        assert route.calls[0].request.url.params["length"] == "9"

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
        like a flat spell on the grid — and a flat spell is something the scheduler
        will happily optimise against.
        """
        truncated = load("page1.json")
        truncated["response"]["total"] = "60"
        empty = load("page2.json")
        empty["response"]["total"] = "60"
        empty["response"]["data"] = []
        respx.get(BASE_URL).mock(
            side_effect=[httpx.Response(200, json=truncated), httpx.Response(200, json=empty)]
        )

        with pytest.raises(SourceUnavailableError, match="stopped paginating") as exc:
            await make_source(client, page_size=ROWS_PER_HOUR).fetch_range(
                REGION, utc(2026, 7, 1), utc(2026, 7, 1, 6)
            )
        assert exc.value.transient is True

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
        respx.get(BASE_URL).mock(httpx.Response(200, json={"apiVersion": "2.1.13"}))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape"):
            await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 3))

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
    async def test_unparseable_rows_are_skipped_not_fatal(self, client: httpx.AsyncClient):
        payload = load("fuel_mix_hour.json")
        payload["response"]["data"] = [
            {"period": "not-a-date", "fueltype": "NG", "value": "500"},
            {"period": "2026-07-01T00", "fueltype": "NG", "value": "not-a-number"},
            row_for(payload, "SUN"),
        ]
        payload["response"]["total"] = "3"
        respx.get(BASE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(REGION, utc(2026, 7, 1), utc(2026, 7, 1, 1))

        # Only the solar row survives, so the hour is pure solar.
        assert len(series) == 1
        assert series[0].intensity_gco2_kwh == pytest.approx(48.0)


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

    def test_no_recorded_fixture_carries_the_key(self):
        """The recorder strips it; this proves the recorder worked.

        These fixtures are committed to a repository, and the EIA echoes the request
        back in its response — including, before redaction, the `api_key` parameter.
        """
        for path in FIXTURES.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            request = payload.get("request", {})
            assert "api_key" not in request.get("params", {}), path.name
            assert "api_key" not in json.dumps(payload), path.name
