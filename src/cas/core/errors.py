"""Domain error taxonomy (CONVENTIONS §3).

Every error this system raises deliberately inherits `CASError` and carries a
stable `problem_type` URI, so that an error reaching the API boundary can be
rendered as RFC7807 `problem+json` without the boundary needing to know about
each individual failure mode (ARCHITECTURE §10).

Two rules that go with this module:

* **No bare `except:` and no silent `except Exception: pass`.** If a failure is
  genuinely ignorable, it is logged at `WARNING` with the reason.
* Retry only on transient failures. `SourceUnavailableError` carries
  `transient` precisely so that retry logic does not have to guess.
"""

from __future__ import annotations

_PROBLEM_BASE = "https://cas.io/problems"


class CASError(Exception):
    """Base for every error the scheduler raises on purpose.

    `context` holds structured detail for logs and for the RFC7807 body. Keep
    it free of secrets — it is serialised to clients (CONVENTIONS §4).
    """

    problem_type: str = f"{_PROBLEM_BASE}/internal-error"
    http_status: int = 500
    title: str = "Internal error"

    def __init__(self, detail: str, **context: object) -> None:
        super().__init__(detail)
        self.detail = detail
        self.context: dict[str, object] = context

    def as_problem(self) -> dict[str, object]:
        """Render as an RFC7807 problem document body."""
        body: dict[str, object] = {
            "type": self.problem_type,
            "title": self.title,
            "status": self.http_status,
            "detail": self.detail,
        }
        # Namespaced so an extension key can never shadow a reserved RFC7807 one.
        if self.context:
            body["context"] = dict(self.context)
        return body

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.detail!r}, {self.context!r})"


class ConfigError(CASError):
    """Configuration is invalid or incomplete.

    Raised at startup, never mid-request: a misconfigured service must fail to
    boot rather than run half-working (CONVENTIONS §4).
    """

    problem_type = f"{_PROBLEM_BASE}/config-error"
    http_status = 500
    title = "Configuration error"


class SourceUnavailableError(CASError):
    """An upstream carbon or weather source could not be reached or refused.

    `transient` decides whether the caller may retry. A 429 or 5xx is
    transient; a 400 or 404 is not, and retrying it only burns rate limit
    (CONVENTIONS §3).
    """

    problem_type = f"{_PROBLEM_BASE}/source-unavailable"
    http_status = 503
    title = "Upstream data source unavailable"

    def __init__(self, detail: str, *, transient: bool = True, **context: object) -> None:
        super().__init__(detail, transient=transient, **context)
        self.transient = transient


class DataQualityError(CASError):
    """Stored data failed a quality invariant — gaps, duplicates, or outliers.

    Used as a gate before training so that a model is never fitted on a series
    with holes in it (T1.7).
    """

    problem_type = f"{_PROBLEM_BASE}/data-quality"
    http_status = 422
    title = "Data quality check failed"


class InfeasibleJobError(CASError):
    """The job can never meet its deadline, so it is rejected at admission.

    Rejecting up front is deliberate: queueing something that cannot succeed
    would make the zero-violation metric meaningless (ARCHITECTURE §5).
    """

    problem_type = f"{_PROBLEM_BASE}/infeasible-job"
    http_status = 422
    title = "Job cannot meet its deadline"


class IllegalTransitionError(CASError):
    """An attempt to move a job between two states with no legal edge.

    The state machine is enforced in code, not by convention, because
    `job_events` is the audit trail behind the zero-violation claim and it must
    not contain impossible histories (ARCHITECTURE §5).
    """

    problem_type = f"{_PROBLEM_BASE}/illegal-transition"
    http_status = 409
    title = "Illegal job state transition"


class SolverError(CASError):
    """The optimiser failed, crashed, or returned nothing usable.

    Explicitly **not** fatal to the deadline guarantee: the Safety Guard runs
    outside the solver and still governs dispatch (ARCHITECTURE §7, §11).
    """

    problem_type = f"{_PROBLEM_BASE}/solver-error"
    http_status = 500
    title = "Scheduling solver failure"


class DispatchError(CASError):
    """A job could not be released to its executor."""

    problem_type = f"{_PROBLEM_BASE}/dispatch-error"
    http_status = 502
    title = "Job dispatch failed"


#: Every concrete error, for the taxonomy test and for OpenAPI problem docs.
ALL_ERRORS: tuple[type[CASError], ...] = (
    ConfigError,
    SourceUnavailableError,
    DataQualityError,
    InfeasibleJobError,
    IllegalTransitionError,
    SolverError,
    DispatchError,
)
