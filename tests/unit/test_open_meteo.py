"""Open-Meteo weather adapter (T1.2).

Fixtures only, replayed with respx. Time is frozen so the archive/forecast seam —
which is the current UTC date, not a fixed offset — falls in a deterministic place
(D-014).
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
from cas.data.sources.base import WeatherSource
from cas.data.sources.open_meteo import (
    ARCHIVE_URL,
    FORECAST_URL,
    OpenMeteoSource,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "openmeteo"

#: The instant the fixtures were recorded against. The seam is this UTC *date*, so
#: the archive covers days up to 2026-08-05 and the forecast covers later ones.
NOW = "2026-08-05T04:30:00Z"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def make_source(client: httpx.AsyncClient, **kwargs: Any) -> OpenMeteoSource:
    return OpenMeteoSource(client, retry_wait=wait_none(), **kwargs)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d/h


class TestContract:
    def test_satisfies_the_weather_source_protocol(self, client: httpx.AsyncClient):
        assert isinstance(make_source(client), WeatherSource)

    @pytest.mark.parametrize(("region", "supported"), [("UK", True), ("IN", True), ("ZZ", False)])
    def test_region_support_follows_the_centroid_table(
        self, client: httpx.AsyncClient, region: str, supported: bool
    ):
        assert make_source(client).supports_region(region) is supported

    def test_centroids_can_be_overridden(self, client: httpx.AsyncClient):
        # Centroids are a reported thesis parameter, so they come from config.
        source = make_source(client, centroids={"ZZ": (1.0, 2.0)})
        assert source.supports_region("ZZ") is True
        assert source.supports_region("UK") is False

    @respx.mock
    async def test_an_unconfigured_region_fails_permanently(self, client: httpx.AsyncClient):
        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client).fetch_range("ZZ", utc(2026, 7, 1), utc(2026, 7, 2))
        assert exc.value.transient is False
        assert respx.calls.call_count == 0


class TestUnits:
    """The km/h vs m/s trap.

    Open-Meteo defaults to km/h. The domain field is `wind_mps`. A 3.6x error in a
    model feature would train, validate, and be wrong.
    """

    @respx.mock
    @freeze_time(NOW)
    async def test_wind_speed_unit_is_always_requested(self, client: httpx.AsyncClient):
        route = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))

        await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert route.calls[0].request.url.params["wind_speed_unit"] == "ms"
        # Also pin the rest of the request contract.
        params = route.calls[0].request.url.params
        assert params["timezone"] == "UTC"
        assert params["latitude"] == "54.0"
        assert "wind_speed_10m" in params["hourly"]
        assert "shortwave_radiation" in params["hourly"]

    @respx.mock
    @freeze_time(NOW)
    async def test_ingestion_is_refused_if_upstream_returns_the_wrong_unit(
        self, client: httpx.AsyncClient
    ):
        payload = load("archive_range.json")
        payload["hourly_units"]["wind_speed_10m"] = "km/h"
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=payload))

        with pytest.raises(SourceUnavailableError, match="refusing to ingest"):
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

    @respx.mock
    @freeze_time(NOW)
    async def test_recorded_fixtures_are_in_metres_per_second(self, client: httpx.AsyncClient):
        # Guards the fixtures themselves: a re-recording that dropped the unit
        # parameter would otherwise silently change what every test asserts.
        for name in ("archive_range", "seam_archive", "seam_forecast", "forecast_range"):
            assert load(f"{name}.json")["hourly_units"]["wind_speed_10m"] == "m/s"


class TestHistoricalRange:
    @respx.mock
    @freeze_time(NOW)
    async def test_a_past_range_uses_only_the_archive(self, client: httpx.AsyncClient):
        archive = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))
        forecast = respx.get(FORECAST_URL).mock(httpx.Response(200, json={"hourly": {}}))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 4))

        assert archive.called
        assert not forecast.called, "a wholly historical range must not call the forecast API"
        assert len(series) == 72

    @respx.mock
    @freeze_time(NOW)
    async def test_values_are_parsed_onto_the_right_fields(self, client: httpx.AsyncClient):
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))
        fixture = load("archive_range.json")["hourly"]

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 4))

        assert series[0].wind_mps == pytest.approx(fixture["wind_speed_10m"][0])
        assert series[0].solar_irradiance_wm2 == pytest.approx(fixture["shortwave_radiation"][0])
        assert series[0].temp_c == pytest.approx(fixture["temperature_2m"][0])
        assert series[0].region == "UK"
        assert series[0].source == "open-meteo"

    @respx.mock
    @freeze_time(NOW)
    async def test_timestamps_are_aware_utc_and_hourly(self, client: httpx.AsyncClient):
        # Open-Meteo emits naive local strings; `timezone=UTC` is requested, so
        # they are labelled UTC rather than assumed later (ARCHITECTURE §4).
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 4))

        assert all(obs.ts.tzinfo is not None for obs in series)
        assert all(obs.ts.utcoffset() == timedelta(0) for obs in series)
        gaps = {b.ts - a.ts for a, b in pairwise(series)}
        assert gaps == {timedelta(hours=1)}

    @respx.mock
    @freeze_time(NOW)
    async def test_range_is_half_open(self, client: httpx.AsyncClient):
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert series[0].ts == utc(2026, 7, 1)
        # 00:00 on the 2nd belongs to the next range, not this one.
        assert series[-1].ts == utc(2026, 7, 1, 23)
        assert len(series) == 24

    @respx.mock
    @freeze_time(NOW)
    async def test_a_midnight_end_does_not_request_the_following_day(
        self, client: httpx.AsyncClient
    ):
        # end_date is inclusive upstream, so a naive implementation would fetch a
        # whole extra day for every range ending at midnight.
        route = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("archive_range.json")))

        await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert route.calls[0].request.url.params["end_date"] == "2026-07-01"


class TestArchiveForecastSeam:
    """The DoD case: a range spanning the seam, with no gap and no duplicate hour.

    The two seam fixtures deliberately overlap by 24 hours (archive covers
    2026-08-04..05, forecast covers 2026-08-05..07), so de-duplication is really
    exercised rather than assumed.
    """

    def test_the_seam_fixtures_really_do_overlap(self):
        archive_hours = set(load("seam_archive.json")["hourly"]["time"])
        forecast_hours = set(load("seam_forecast.json")["hourly"]["time"])
        overlap = archive_hours & forecast_hours
        assert len(overlap) == 24, "seam fixtures must overlap or the dedup test is vacuous"

    @respx.mock
    @freeze_time(NOW)
    async def test_both_endpoints_are_called_for_a_straddling_range(
        self, client: httpx.AsyncClient
    ):
        archive = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("seam_archive.json")))
        forecast = respx.get(FORECAST_URL).mock(
            httpx.Response(200, json=load("seam_forecast.json"))
        )

        await make_source(client).fetch_range("UK", utc(2026, 8, 4), utc(2026, 8, 7))

        assert archive.called and forecast.called
        assert archive.calls[0].request.url.params["end_date"] == "2026-08-05"
        assert forecast.calls[0].request.url.params["start_date"] == "2026-08-05"

    @respx.mock
    @freeze_time(NOW)
    async def test_the_stitched_series_has_no_gap_and_no_duplicate_hour(
        self, client: httpx.AsyncClient
    ):
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("seam_archive.json")))
        respx.get(FORECAST_URL).mock(httpx.Response(200, json=load("seam_forecast.json")))

        series = await make_source(client).fetch_range("UK", utc(2026, 8, 4), utc(2026, 8, 7))
        timestamps = [obs.ts for obs in series]

        assert len(timestamps) == 72, "3 days of hourly data"
        assert len(set(timestamps)) == len(timestamps), "duplicate hour at the seam"
        assert timestamps == sorted(timestamps)
        assert {b - a for a, b in pairwise(timestamps)} == {timedelta(hours=1)}
        assert timestamps[0] == utc(2026, 8, 4)
        assert timestamps[-1] == utc(2026, 8, 6, 23)

    @respx.mock
    @freeze_time(NOW)
    async def test_a_wholly_future_range_uses_only_the_forecast(self, client: httpx.AsyncClient):
        archive = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json={"hourly": {}}))
        forecast = respx.get(FORECAST_URL).mock(
            httpx.Response(200, json=load("forecast_range.json"))
        )

        series = await make_source(client).fetch_range("UK", utc(2026, 8, 6), utc(2026, 8, 8))

        assert forecast.called
        assert not archive.called
        assert len(series) == 48

    @respx.mock
    @freeze_time(NOW)
    async def test_a_range_ending_today_stays_on_the_archive(self, client: httpx.AsyncClient):
        # The seam is inclusive of today: the archive serves it, so no forecast
        # call is needed. Getting this wrong the other way would leave a hole in
        # the most recent data — the data the live scheduler runs on.
        archive = respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=load("seam_archive.json")))
        forecast = respx.get(FORECAST_URL).mock(httpx.Response(200, json={"hourly": {}}))

        await make_source(client).fetch_range("UK", utc(2026, 8, 4), utc(2026, 8, 6))

        assert archive.called
        assert not forecast.called


class TestPartialAndMalformedData:
    @respx.mock
    @freeze_time(NOW)
    async def test_a_missing_variable_yields_none_not_zero(self, client: httpx.AsyncClient):
        # Zero irradiance is a real physical value (night). Substituting it for
        # "unknown" would teach the model something false.
        payload = load("archive_range.json")
        del payload["hourly"]["shortwave_radiation"]
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert series
        assert all(obs.solar_irradiance_wm2 is None for obs in series)
        assert all(obs.wind_mps is not None for obs in series)

    @respx.mock
    @freeze_time(NOW)
    async def test_null_values_within_a_column_become_none(self, client: httpx.AsyncClient):
        payload = load("archive_range.json")
        payload["hourly"]["temperature_2m"][0] = None
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert series[0].temp_c is None
        assert series[1].temp_c is not None

    @respx.mock
    @freeze_time(NOW)
    async def test_a_short_column_does_not_raise(self, client: httpx.AsyncClient):
        # Defensive: a truncated column must degrade to None, not IndexError
        # halfway through a backfill chunk.
        payload = load("archive_range.json")
        payload["hourly"]["wind_speed_10m"] = payload["hourly"]["wind_speed_10m"][:5]
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json=payload))

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert len(series) == 24
        assert series[0].wind_mps is not None
        assert series[10].wind_mps is None

    @respx.mock
    @freeze_time(NOW)
    async def test_a_malformed_body_fails_permanently(self, client: httpx.AsyncClient):
        respx.get(ARCHIVE_URL).mock(httpx.Response(200, json={"unexpected": "shape"}))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape"):
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))


class TestEmptyRanges:
    @respx.mock
    @freeze_time(NOW)
    async def test_equal_bounds_make_no_request(self, client: httpx.AsyncClient):
        assert await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 1)) == []
        assert respx.calls.call_count == 0

    @respx.mock
    @freeze_time(NOW)
    async def test_reversed_bounds_make_no_request(self, client: httpx.AsyncClient):
        assert await make_source(client).fetch_range("UK", utc(2026, 7, 4), utc(2026, 7, 1)) == []
        assert respx.calls.call_count == 0

    async def test_naive_bounds_are_rejected(self, client: httpx.AsyncClient):
        with pytest.raises(ValueError, match="timezone-naive"):
            await make_source(client).fetch_range(
                "UK",
                datetime(2026, 7, 1),  # noqa: DTZ001 — the thing being rejected
                utc(2026, 7, 2),
            )


class TestRetry:
    @respx.mock
    @freeze_time(NOW)
    async def test_a_429_is_retried(self, client: httpx.AsyncClient):
        route = respx.get(ARCHIVE_URL)
        route.side_effect = [
            httpx.Response(429),
            httpx.Response(200, json=load("archive_range.json")),
        ]

        series = await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert route.call_count == 2
        assert len(series) == 24

    @respx.mock
    @freeze_time(NOW)
    async def test_repeated_5xx_raises_transient(self, client: httpx.AsyncClient):
        route = respx.get(ARCHIVE_URL).mock(httpx.Response(502))

        with pytest.raises(SourceUnavailableError) as exc:
            await make_source(client, max_retries=1).fetch_range(
                "UK", utc(2026, 7, 1), utc(2026, 7, 2)
            )

        assert exc.value.transient is True
        assert route.call_count == 2

    @respx.mock
    @freeze_time(NOW)
    async def test_the_out_of_range_400_is_not_retried(self, client: httpx.AsyncClient):
        # What the archive returns when asked past its upper bound. A request bug,
        # so it must surface immediately rather than burn the retry budget.
        route = respx.get(ARCHIVE_URL).mock(
            httpx.Response(
                400,
                json={"error": True, "reason": "Parameter 'start_date' is out of allowed range"},
            )
        )

        with pytest.raises(SourceUnavailableError, match="out of allowed range") as exc:
            await make_source(client).fetch_range("UK", utc(2026, 7, 1), utc(2026, 7, 2))

        assert exc.value.transient is False
        assert route.call_count == 1
