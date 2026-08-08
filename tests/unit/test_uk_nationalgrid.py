"""UK National Grid adapter (T1.1).

Every response is replayed from a committed fixture via respx — no test touches
the network (CONVENTIONS §5), so the suite does not break when the UK API has an
outage.

The fixtures were captured by `scripts/record_uk_fixtures.py` and encode real API
behaviour, including the off-by-one at chunk boundaries that is this adapter's
main correctness trap.
"""

import json
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from freezegun import freeze_time
from tenacity import wait_none

from cas.core.errors import SourceUnavailableError
from cas.data.sources.base import CarbonSource
from cas.data.sources.uk_nationalgrid import (
    API_MAX_RANGE_DAYS,
    BASE_URL,
    UKNationalGridSource,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "uk"

# The 40-day span the fixtures cover, and the chunk boundaries a 14-day chunk
# width produces over it.
SPAN_START = datetime(2026, 6, 1, tzinfo=UTC)
SPAN_END = datetime(2026, 7, 11, tzinfo=UTC)
SPAN_DAYS = 40
PERIODS_PER_DAY = 48

CHUNK_URLS = [
    (f"{BASE_URL}/intensity/2026-06-01T00:00Z/2026-06-15T00:00Z", "intensity_chunk_1.json"),
    (f"{BASE_URL}/intensity/2026-06-15T00:00Z/2026-06-29T00:00Z", "intensity_chunk_2.json"),
    (f"{BASE_URL}/intensity/2026-06-29T00:00Z/2026-07-11T00:00Z", "intensity_chunk_3.json"),
]


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def make_source(client: httpx.AsyncClient, **kwargs: Any) -> UKNationalGridSource:
    # wait_none: retry behaviour is exercised without any real sleeping.
    return UKNationalGridSource(client, retry_wait=wait_none(), **kwargs)


class TestContract:
    def test_satisfies_the_carbon_source_protocol(self, client: httpx.AsyncClient):
        assert isinstance(make_source(client), CarbonSource)

    def test_supports_history(self, client: httpx.AsyncClient):
        # Why this source is primary at all (D-001) — backfill and evaluation
        # both refuse a source for which this is False.
        assert make_source(client).supports_history is True

    @pytest.mark.parametrize(
        ("region", "supported"),
        [("UK", True), ("UK-Scotland", True), ("UK-London", True), ("IN", False), ("", False)],
    )
    def test_region_support(self, client: httpx.AsyncClient, region: str, supported: bool):
        assert make_source(client).supports_region(region) is supported

    def test_chunk_width_cannot_exceed_the_api_limit(self, client: httpx.AsyncClient):
        # The API returns 400 beyond 31 days; refusing at construction beats
        # discovering it mid-backfill.
        with pytest.raises(ValueError, match=f"{API_MAX_RANGE_DAYS}-day"):
            make_source(client, chunk_days=API_MAX_RANGE_DAYS + 1)

    def test_zero_chunk_width_is_rejected(self, client: httpx.AsyncClient):
        with pytest.raises(ValueError, match="between 1"):
            make_source(client, chunk_days=0)


class TestChunkingAndStitching:
    """The adapter's central correctness property.

    The API returns the settlement period *containing* `from`, so the three
    fixtures hold 673 + 673 + 577 = 1923 records for a span whose true length is
    40 x 48 = 1920. Stitching without filtering would keep all 1923 and inject a
    duplicate at every chunk boundary.
    """

    def test_the_fixtures_really_do_overlap(self):
        # Guards the premise of every test below: if a re-recording ever produced
        # non-overlapping chunks, the de-duplication tests would pass vacuously.
        total = sum(len(load(name)["data"]) for _, name in CHUNK_URLS)
        assert total == 1923
        assert total == SPAN_DAYS * PERIODS_PER_DAY + len(CHUNK_URLS)

    @respx.mock
    async def test_forty_day_range_is_chunked_into_three_requests(self, client: httpx.AsyncClient):
        routes = [
            respx.get(url).mock(httpx.Response(200, json=load(name))) for url, name in CHUNK_URLS
        ]

        await make_source(client).fetch_range("UK", SPAN_START, SPAN_END)

        assert all(route.called for route in routes), "expected one request per 14-day chunk"
        assert respx.calls.call_count == 3

    @respx.mock
    async def test_series_has_exactly_the_right_number_of_periods(self, client: httpx.AsyncClient):
        for url, name in CHUNK_URLS:
            respx.get(url).mock(httpx.Response(200, json=load(name)))

        series = await make_source(client).fetch_range("UK", SPAN_START, SPAN_END)

        # 1920, not the 1923 the upstream returned.
        assert len(series) == SPAN_DAYS * PERIODS_PER_DAY

    @respx.mock
    async def test_series_is_contiguous_gap_free_and_duplicate_free(
        self, client: httpx.AsyncClient
    ):
        for url, name in CHUNK_URLS:
            respx.get(url).mock(httpx.Response(200, json=load(name)))

        series = await make_source(client).fetch_range("UK", SPAN_START, SPAN_END)
        timestamps = [obs.ts for obs in series]

        assert timestamps == sorted(timestamps), "series is not sorted"
        assert len(set(timestamps)) == len(timestamps), "series contains duplicates"
        # Every consecutive pair is exactly one settlement period apart.
        gaps = {later - earlier for earlier, later in pairwise(timestamps)}
        assert gaps == {timedelta(minutes=30)}, f"unexpected gaps: {sorted(gaps)}"

    @respx.mock
    async def test_nothing_outside_the_requested_half_open_range(self, client: httpx.AsyncClient):
        for url, name in CHUNK_URLS:
            respx.get(url).mock(httpx.Response(200, json=load(name)))

        series = await make_source(client).fetch_range("UK", SPAN_START, SPAN_END)

        assert series[0].ts == SPAN_START
        # Half-open: the final period STARTS before `end`, it does not start at it.
        assert series[-1].ts == SPAN_END - timedelta(minutes=30)
        assert all(SPAN_START <= obs.ts < SPAN_END for obs in series)

    @respx.mock
    async def test_a_single_chunk_range_makes_one_request(self, client: httpx.AsyncClient):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url).mock(httpx.Response(200, json=load("intensity_short.json")))

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )

        assert route.call_count == 1
        # The fixture holds 5 records; one starts at 23:30Z the previous day.
        assert len(series) == 4

    @respx.mock
    async def test_narrower_chunks_produce_the_same_series(self, client: httpx.AsyncClient):
        """Chunk width must be an implementation detail, not a data-shaping one."""
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("intensity_short.json")))
        start, end = datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        wide = await make_source(client, chunk_days=14).fetch_range("UK", start, end)

        respx.get(url).mock(httpx.Response(200, json=load("intensity_short.json")))
        narrow = await make_source(client, chunk_days=1).fetch_range("UK", start, end)

        assert [o.ts for o in wide] == [o.ts for o in narrow]


class TestEmptyAndInvalidRanges:
    @respx.mock
    async def test_equal_bounds_return_nothing_without_calling_the_api(
        self, client: httpx.AsyncClient
    ):
        series = await make_source(client).fetch_range("UK", SPAN_START, SPAN_START)
        assert series == []
        assert respx.calls.call_count == 0

    @respx.mock
    async def test_reversed_bounds_return_nothing(self, client: httpx.AsyncClient):
        series = await make_source(client).fetch_range("UK", SPAN_END, SPAN_START)
        assert series == []
        assert respx.calls.call_count == 0

    async def test_naive_bounds_are_rejected(self, client: httpx.AsyncClient):
        with pytest.raises(ValueError, match="timezone-naive"):
            await make_source(client).fetch_range(
                "UK",
                datetime(2026, 6, 1),  # noqa: DTZ001 — the thing being rejected
                SPAN_END,
            )

    @respx.mock
    async def test_unsupported_region_fails_permanently(self, client: httpx.AsyncClient):
        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range("IN", SPAN_START, SPAN_END)
        # Not transient: no amount of retrying makes this source serve India.
        assert exc.value.transient is False
        assert respx.calls.call_count == 0


class TestValueParsing:
    @respx.mock
    async def test_settled_periods_use_actual_and_are_not_estimated(
        self, client: httpx.AsyncClient
    ):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("intensity_short.json")))

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )

        # Fixture actuals for 00:00, 00:30, 01:00, 01:30 are 237, 236, 240, 240 —
        # deliberately NOT the forecast values (237, 247, 246, 251), so a
        # regression that read the wrong field would fail here.
        assert [obs.intensity_gco2_kwh for obs in series] == [237.0, 236.0, 240.0, 240.0]
        assert all(obs.is_estimated is False for obs in series)
        assert all(obs.source == "uk_nationalgrid" for obs in series)

    @respx.mock
    async def test_unsettled_periods_fall_back_to_forecast_and_are_flagged(
        self, client: httpx.AsyncClient
    ):
        """`actual` is null for periods the operator has not settled.

        The forecast is substituted so the scheduler has a value for every slot,
        and the row is flagged so training and evaluation can exclude it. Both
        halves matter: without the substitution the live series has holes,
        without the flag an estimate could reach a reported number.
        """
        payload = {
            "data": [
                {
                    "from": "2026-07-01T00:00Z",
                    "to": "2026-07-01T00:30Z",
                    "intensity": {"forecast": 190, "actual": 175, "index": "moderate"},
                },
                {
                    "from": "2026-07-01T00:30Z",
                    "to": "2026-07-01T01:00Z",
                    "intensity": {"forecast": 205, "actual": None, "index": "moderate"},
                },
            ]
        }
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T01:00Z"
        respx.get(url).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 1, tzinfo=UTC)
        )

        assert [(o.intensity_gco2_kwh, o.is_estimated) for o in series] == [
            (175.0, False),
            (205.0, True),
        ]

    @respx.mock
    async def test_a_period_with_neither_value_is_dropped(self, client: httpx.AsyncClient):
        payload = {
            "data": [
                {
                    "from": "2026-07-01T00:00Z",
                    "to": "2026-07-01T00:30Z",
                    "intensity": {"forecast": None, "actual": None, "index": None},
                },
            ]
        }
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T01:00Z"
        respx.get(url).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 1, tzinfo=UTC)
        )
        assert series == []

    @respx.mock
    async def test_every_timestamp_is_aware_and_utc(self, client: httpx.AsyncClient):
        # ARCHITECTURE §4 must hold at the ingestion boundary, where the API
        # speaks in "Z"-suffixed strings.
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("intensity_short.json")))

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )

        assert all(obs.ts.tzinfo is not None for obs in series)
        assert all(obs.ts.utcoffset() == timedelta(0) for obs in series)


class TestRegional:
    @respx.mock
    async def test_regional_values_are_always_estimated(self, client: httpx.AsyncClient):
        """D-013 — the regional endpoint publishes no `actual`, ever.

        Every regional value is the operator's forecast, so a regional series can
        never back a counterfactual. The flag and the distinct source string are
        what stop it being mistaken for settled data downstream.
        """
        url = f"{BASE_URL}/regional/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("regional_short.json")))

        series = await make_source(client).fetch_range(
            "UK-Scotland", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )

        assert series, "expected a regional series"
        assert all(obs.is_estimated is True for obs in series)
        assert all(obs.source == "uk_nationalgrid:regional" for obs in series)
        assert all(obs.region == "UK-Scotland" for obs in series)

    @respx.mock
    async def test_region_names_are_matched_case_insensitively(self, client: httpx.AsyncClient):
        url = f"{BASE_URL}/regional/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("regional_short.json")))

        series = await make_source(client).fetch_range(
            "UK-nOrTh sCoTlAnD",
            datetime(2026, 7, 1, tzinfo=UTC),
            datetime(2026, 7, 1, 2, tzinfo=UTC),
        )
        assert series

    @respx.mock
    async def test_an_unknown_region_name_yields_an_empty_series(self, client: httpx.AsyncClient):
        # Reaches the API (the prefix is valid) but matches no region in the
        # payload. Empty is right; inventing a value would be worse.
        url = f"{BASE_URL}/regional/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        respx.get(url).mock(httpx.Response(200, json=load("regional_short.json")))

        series = await make_source(client).fetch_range(
            "UK-Atlantis", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )
        assert series == []


#: A moment inside `forecast_fw48h.json`'s window, which runs 2026-08-05 02:30Z to
#: 2026-08-07 02:30Z.
#:
#: **The clock has to be frozen here, and the reason is a bug this suite already had.**
#: `fetch_forecast` drops periods whose start is already behind `now` — deliberately, and
#: `test_periods_already_in_the_past_are_excluded` is what pins that behaviour. But the
#: fixture holds fixed dates, so once the real calendar passed 2026-08-07 *every* period
#: became past, the adapter correctly returned nothing, and the test failed on a clean
#: checkout with no code change at all. A test that decays with the date is worse than no
#: test: it fails for a reason unrelated to the change in front of you, and it teaches
#: people to ignore red.
#:
#: 03:00 is chosen so the 02:30 period is genuinely behind us — the exclusion test needs
#: something to exclude — while the remaining 95 are genuinely ahead.
FORECAST_NOW = datetime(2026, 8, 5, 3, 0, tzinfo=UTC)


@freeze_time(FORECAST_NOW)
class TestForecast:
    @respx.mock
    async def test_forward_forecast_is_stamped_with_when_it_was_issued(
        self, client: httpx.AsyncClient
    ):
        """Without `ts_issued` the T2.2 baseline comparison leaks and is invalid."""
        respx.get(url__regex=rf"{BASE_URL}/intensity/.+/fw48h").mock(
            httpx.Response(200, json=load("forecast_fw48h.json"))
        )

        forecasts = await make_source(client).fetch_forecast("UK")

        assert forecasts
        issued = {f.ts_issued for f in forecasts}
        assert len(issued) == 1, "all periods of one call share a single issue time"
        assert all(f.ts_target >= f.ts_issued for f in forecasts)
        assert all(f.source == "uk_nationalgrid" for f in forecasts)
        assert all(f.region == "UK" for f in forecasts)

    @respx.mock
    async def test_periods_already_in_the_past_are_excluded(self, client: httpx.AsyncClient):
        # The API returns the period containing `now`, whose start is behind us.
        # Storing it as a forecast would misrepresent the horizon.
        respx.get(url__regex=rf"{BASE_URL}/intensity/.+/fw48h").mock(
            httpx.Response(200, json=load("forecast_fw48h.json"))
        )

        forecasts = await make_source(client).fetch_forecast("UK")

        assert forecasts is not None
        assert all(f.horizon >= timedelta(0) for f in forecasts)
        # The fixture's first period (02:30) starts before the frozen `now`, so something
        # really was dropped. Without this the assertion above passes vacuously on an
        # empty list — which is exactly how the decay went unnoticed.
        assert len(forecasts) == 96
        assert min(f.ts_target for f in forecasts) == datetime(2026, 8, 5, 3, 0, tzinfo=UTC)

    @respx.mock
    async def test_no_forward_forecast_for_regions(self, client: httpx.AsyncClient):
        # The regional endpoint has no forward series. None is honest; a fabricated
        # one would corrupt a baseline.
        assert await make_source(client).fetch_forecast("UK-Scotland") is None
        assert respx.calls.call_count == 0


class TestRetry:
    @respx.mock
    async def test_a_429_is_retried_and_then_succeeds(self, client: httpx.AsyncClient):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url)
        route.side_effect = [
            httpx.Response(429),
            httpx.Response(200, json=load("intensity_short.json")),
        ]

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )

        assert route.call_count == 2
        assert len(series) == 4

    @respx.mock
    async def test_repeated_5xx_eventually_raises_a_transient_error(
        self, client: httpx.AsyncClient
    ):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url).mock(httpx.Response(503))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client, max_retries=2).fetch_range(
                "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
            )

        assert exc.value.transient is True
        # Circuit-breaker logic in T1.4 depends on the retry budget being finite.
        assert route.call_count == 3  # 1 attempt + 2 retries

    @respx.mock
    async def test_a_404_is_not_retried(self, client: httpx.AsyncClient):
        # CONVENTIONS §3: retrying a non-429 4xx only burns rate limit.
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url).mock(httpx.Response(404, text="no such range"))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range(
                "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
            )

        assert exc.value.transient is False
        assert route.call_count == 1

    @respx.mock
    async def test_a_400_over_the_range_limit_is_not_retried(self, client: httpx.AsyncClient):
        # This is what the API returns for a range over 31 days; it is a request
        # bug and must surface immediately.
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url).mock(
            httpx.Response(400, json={"error": {"message": "greater than 31 days"}})
        )

        with pytest.raises(SourceUnavailableError, match="31 days"):
            await make_source(client).fetch_range(
                "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
            )
        assert route.call_count == 1

    @respx.mock
    async def test_a_transport_failure_is_retried(self, client: httpx.AsyncClient):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url)
        route.side_effect = [
            httpx.ConnectError("connection refused"),
            httpx.Response(200, json=load("intensity_short.json")),
        ]

        series = await make_source(client).fetch_range(
            "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
        )
        assert route.call_count == 2
        assert len(series) == 4

    @respx.mock
    async def test_a_malformed_body_is_not_retried(self, client: httpx.AsyncClient):
        url = f"{BASE_URL}/intensity/2026-07-01T00:00Z/2026-07-01T02:00Z"
        route = respx.get(url).mock(httpx.Response(200, json={"unexpected": "shape"}))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape"):
            await make_source(client).fetch_range(
                "UK", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 2, tzinfo=UTC)
            )
        assert route.call_count == 1
