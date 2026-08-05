"""Shared HTTP plumbing for source adapters (T1.3).

Extracted at T1.3 because the retry-and-classify block was about to exist in
four adapters. The behaviour it encodes is a convention, not an implementation
detail: retries happen **only** on genuinely transient failures, with exponential
backoff and jitter and a finite budget (CONVENTIONS §3). Four copies means four
places for that rule to drift, and a copy that quietly retries a 400 burns rate
limit against a request that can never succeed.

Jitter is not decoration either — a fleet of collectors backing off in lockstep
would retry in synchronised waves and keep the upstream down.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import WaitBaseT

from cas.core.errors import SourceUnavailableError

#: Statuses worth retrying. Anything else in the 4xx range is a request bug —
#: retrying it only burns rate limit against a request that cannot succeed.
RETRYABLE_STATUS: Final = frozenset({429, 500, 502, 503, 504})

#: How much of an error body is kept in the exception message. Enough to
#: identify the upstream complaint, short enough not to dump a page of HTML into
#: a log line.
_ERROR_BODY_CHARS: Final = 200


def is_transient(exc: BaseException) -> bool:
    """Whether `exc` is worth a retry.

    `SourceUnavailableError` carries the answer explicitly so that retry logic
    never has to infer it from a status code twice.
    """
    if isinstance(exc, SourceUnavailableError):
        return exc.transient
    return isinstance(exc, httpx.TransportError)


def default_retry_wait() -> WaitBaseT:
    """Exponential backoff with jitter, capped."""
    return wait_exponential_jitter(initial=0.5, max=10.0)


class JsonFetcher:
    """GETs JSON for one source, retrying transient failures only.

    `retry_wait` is injectable so retry behaviour is testable without a real
    sleep — CONVENTIONS §5 forbids `sleep()` in tests, and a test that actually
    waits out four exponential backoffs is a test nobody runs.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        source_name: str,
        max_retries: int = 4,
        retry_wait: WaitBaseT | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must not be negative, got {max_retries}")
        self._client = client
        self._source_name = source_name
        self._max_retries = max_retries
        self._retry_wait: WaitBaseT = retry_wait if retry_wait is not None else default_retry_wait()

    async def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        label: str | None = None,
        require_key: str | None = None,
    ) -> dict[str, Any]:
        """Fetch and decode a JSON object, retrying transient failures.

        `label` names the request in error messages and logs. It exists so a
        caller can keep a secret out of them: a URL carrying an `api_key` query
        parameter must never be the thing that identifies a failed request
        (CONVENTIONS §4).

        `require_key` asserts a top-level key is present, turning a changed
        upstream contract into a loud permanent failure rather than an empty
        series that looks like a quiet day on the grid.
        """
        target = label if label is not None else url
        attempts = self._max_retries + 1
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=self._retry_wait,
            retry=retry_if_exception(is_transient),
            reraise=True,
        ):
            with attempt:
                return await self._request(url, params, headers, target, require_key)
        raise AssertionError("unreachable: AsyncRetrying either returns or raises")

    async def _request(
        self,
        url: str,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        target: str,
        require_key: str | None,
    ) -> dict[str, Any]:
        try:
            response = await self._client.get(url, params=params, headers=headers)
        except httpx.TransportError as exc:
            raise SourceUnavailableError(
                f"transport failure calling {target}: {exc}", transient=True, target=target
            ) from exc

        if response.status_code in RETRYABLE_STATUS:
            raise SourceUnavailableError(
                f"{self._source_name} returned {response.status_code} for {target}",
                transient=True,
                status=response.status_code,
                target=target,
            )
        if response.status_code >= 400:
            raise SourceUnavailableError(
                f"{self._source_name} returned {response.status_code} for {target}: "
                f"{response.text[:_ERROR_BODY_CHARS]}",
                transient=False,
                status=response.status_code,
                target=target,
            )

        payload: Any = response.json()
        if not isinstance(payload, dict):
            raise _shape_error(target)
        if require_key is not None and require_key not in payload:
            raise _shape_error(target)
        return payload


def _shape_error(target: str) -> SourceUnavailableError:
    """A changed upstream contract is permanent, not transient.

    Retrying it four times delays the only useful outcome — a loud failure — and
    an empty series in its place would look like a quiet day on the grid.
    """
    return SourceUnavailableError(
        f"unexpected response shape from {target}", transient=False, target=target
    )
