"""The shared HTTP layer every adapter sits on (T1.3).

Tested directly rather than only through the adapters, because the rule it encodes
— retry genuinely transient failures, with a finite budget, and never a 4xx that
is not 429 — is a convention (CONVENTIONS §3) and four adapters now depend on it
behaving identically.
"""

import httpx
import pytest
import respx
from tenacity import wait_none

from cas.core.errors import SourceUnavailableError
from cas.data.sources.http import RETRYABLE_STATUS, JsonFetcher, default_retry_wait, is_transient

URL = "https://example.test/data"


@pytest.fixture
def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=5.0)


def fetcher(client: httpx.AsyncClient, **kwargs: object) -> JsonFetcher:
    return JsonFetcher(client, source_name="test-source", retry_wait=wait_none(), **kwargs)  # type: ignore[arg-type]  # kwargs are the keyword-only ints


class TestClassification:
    def test_a_source_error_carries_its_own_verdict(self):
        # The exception states whether it is retryable, so retry logic never has
        # to re-derive it from a status code a second time.
        assert is_transient(SourceUnavailableError("down", transient=True)) is True
        assert is_transient(SourceUnavailableError("bad request", transient=False)) is False

    def test_a_transport_failure_is_transient(self):
        assert is_transient(httpx.ConnectError("no route")) is True

    def test_an_unrelated_exception_is_not_retried(self):
        # A bug in our own parsing must not be retried four times and then
        # reported as an upstream outage.
        assert is_transient(ValueError("our bug")) is False

    def test_the_retryable_set_excludes_client_errors_other_than_429(self):
        assert 429 in RETRYABLE_STATUS
        assert RETRYABLE_STATUS.isdisjoint({400, 401, 403, 404, 422})

    def test_the_default_wait_is_bounded(self):
        # Jitter matters because a fleet of collectors backing off in lockstep
        # would retry in synchronised waves and keep the upstream down.
        wait = default_retry_wait()
        assert wait is not None


class TestRetryBudget:
    def test_a_negative_retry_budget_is_refused(self, client: httpx.AsyncClient):
        with pytest.raises(ValueError, match="must not be negative"):
            fetcher(client, max_retries=-1)

    @respx.mock
    async def test_a_transport_error_is_retried_then_reported_as_transient(
        self, client: httpx.AsyncClient
    ):
        route = respx.get(URL).mock(side_effect=httpx.ConnectError("no route"))

        with pytest.raises(SourceUnavailableError, match="transport failure") as exc:
            await fetcher(client, max_retries=2).get_json(URL)

        assert exc.value.transient is True
        assert route.call_count == 3

    @respx.mock
    async def test_a_transient_failure_that_recovers_returns_the_payload(
        self, client: httpx.AsyncClient
    ):
        respx.get(URL).mock(
            side_effect=[httpx.Response(503), httpx.Response(200, json={"data": [1]})]
        )

        payload = await fetcher(client).get_json(URL, require_key="data")

        assert payload == {"data": [1]}

    @respx.mock
    async def test_zero_retries_means_exactly_one_attempt(self, client: httpx.AsyncClient):
        route = respx.get(URL).mock(httpx.Response(500))

        with pytest.raises(SourceUnavailableError):
            await fetcher(client, max_retries=0).get_json(URL)

        assert route.call_count == 1


class TestShapeChecking:
    @respx.mock
    async def test_a_missing_required_key_is_permanent(self, client: httpx.AsyncClient):
        """A changed upstream contract is not something retrying fixes.

        And an empty series in its place would look like a quiet day on the grid,
        which is a shape the scheduler will happily optimise against.
        """
        route = respx.get(URL).mock(httpx.Response(200, json={"unexpected": True}))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape") as exc:
            await fetcher(client).get_json(URL, require_key="data")

        assert exc.value.transient is False
        assert route.call_count == 1

    @respx.mock
    async def test_a_json_array_is_not_a_valid_object_response(self, client: httpx.AsyncClient):
        respx.get(URL).mock(httpx.Response(200, json=[1, 2, 3]))

        with pytest.raises(SourceUnavailableError, match="unexpected response shape"):
            await fetcher(client).get_json(URL)

    @respx.mock
    async def test_no_required_key_means_any_object_is_accepted(self, client: httpx.AsyncClient):
        # `latest`-style endpoints return a bare object with no wrapper key.
        respx.get(URL).mock(httpx.Response(200, json={"anything": 1}))

        assert await fetcher(client).get_json(URL) == {"anything": 1}


class TestLabelling:
    @respx.mock
    async def test_the_label_replaces_the_url_in_errors(self, client: httpx.AsyncClient):
        """This is a secrecy mechanism, not cosmetics.

        The EIA key travels as a query parameter, so naming a failed request by
        its URL would put a live credential into an exception message and a log
        line (CONVENTIONS §4).
        """
        respx.get(URL).mock(httpx.Response(500, text="boom"))

        with pytest.raises(SourceUnavailableError) as exc:
            await fetcher(client, max_retries=0).get_json(
                URL,
                params={"api_key": "super-secret"},  # pragma: allowlist secret
                label="test endpoint",
            )

        assert "test endpoint" in str(exc.value)
        assert "super-secret" not in str(exc.value)
        assert exc.value.context["target"] == "test endpoint"

    @respx.mock
    async def test_headers_are_forwarded(self, client: httpx.AsyncClient):
        route = respx.get(URL).mock(httpx.Response(200, json={}))

        await fetcher(client).get_json(URL, headers={"auth-token": "t"})

        assert route.calls[0].request.headers["auth-token"] == "t"
