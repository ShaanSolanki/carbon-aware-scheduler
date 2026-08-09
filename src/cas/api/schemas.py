"""Response models for every public endpoint (T5.5).

**These exist so the OpenAPI document has actual schemas in it.** Every route in this API
returns a `JSONResponse` — deliberately, because the error paths need `problem+json` and a
hand-built body — and FastAPI cannot infer a shape from that. The result was an OpenAPI
document where every 200 response was `{}`, which `openapi-typescript` faithfully rendered
as `unknown`. The dashboard's "typed client" was typed against nothing: `Stats`,
`Forecast` and `Health` were all `unknown`, every view hand-wrote its own interface, and
the one guarantee T5.4 was built to provide — that a backend shape change breaks the
frontend build — did not hold. It compiled, so nobody noticed.

The models are attached with `response_model=` in the route decorators. Because the
handlers return `Response` objects, FastAPI uses them for documentation only and skips
runtime serialisation, so no existing response body changes by so much as a key order.
The obvious risk of that is a model that documents a shape the handler does not produce —
a schema that lies is worse than no schema at all — so `tests/unit/test_api_schemas.py`
drives every endpoint and validates the real body against the model declared for it.

Field types are deliberately concrete (`float`, not `Any`). A model whose fields are all
`Any` would generate valid OpenAPI and catch nothing, which is the situation this module
was written to end.

**Nullable is not the same as optional, and the difference matters here.** A field the
handler always emits — sometimes carrying `null` — is declared required with a nullable
type (`str | None`, no default), not given a default. Adding a default marks it
`not required` in the schema, and `openapi-typescript` renders that as `field?: T | null`,
which forces every consumer to handle an `undefined` that can never occur. Defaults appear
below only where a response genuinely omits the key.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    """Forbids unknown keys.

    A handler that starts emitting a field the model does not declare should fail the
    schema test loudly, rather than quietly shipping a field the dashboard's generated
    types will never know exists.
    """

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- meta


class HealthResponse(_Strict):
    status: str
    version: str
    region: str


class ForecastHealthResponse(_Strict):
    region: str
    ready: bool
    cache: str
    ttl_s: int
    #: Keyed by model variant, and the value shape differs between an available model and
    #: an unavailable one. Left loose on purpose: this is a diagnostic endpoint the
    #: dashboard does not render, and pinning it would mean changing this file every time
    #: a new field helps somebody debug a model load.
    models: dict[str, object]


# ----------------------------------------------------------------------- forecast


class ForecastPoint(_Strict):
    ts: str
    q50: float
    #: Null for an uncalibrated model, which returns a median with no interval. Null
    #: rather than a collapsed band, so a chart leaves a gap instead of drawing zero
    #: uncertainty.
    q10: float | None
    q90: float | None


class ForecastResponse(_Strict):
    region: str
    issued_at: str
    horizon_h: int
    model_variant: str
    model_version: str
    calibrated: bool
    degraded: bool
    caveats: list[str]
    points: list[ForecastPoint]


# ---------------------------------------------------------------------- intensity


class IntensityPoint(_Strict):
    ts: str
    intensity: float
    #: True where the value is derived from a reported fuel mix rather than measured
    #: directly (EIA, D-017). Carried per point because it can vary within one series.
    is_estimated: bool
    source: str


class IntensityResponse(_Strict):
    region: str
    hours: int
    #: The newest reading, named rather than left as `points[-1]`. Null for an empty
    #: window, which is a real state — a freshly configured region, or a collector that
    #: has not run.
    current: IntensityPoint | None
    points: list[IntensityPoint]


# --------------------------------------------------------------------------- jobs


class JobSummary(_Strict):
    job_id: str
    state: str
    external_ref: str | None
    submitted_at: str
    deadline: str
    duration_est_s: int
    cpu_cores: float
    mem_gb: float
    region: str | None
    assigned_slot: str | None
    latest_safe_start: str | None
    #: Negative when the guard's bound has already passed. Signed on purpose — see
    #: `jobs_router._serialise_job`.
    seconds_until_forced: int | None
    dispatched_at: str | None
    completed_at: str | None
    rejection_reason: str | None


class JobListResponse(_Strict):
    state: str | None
    count: int
    jobs: list[JobSummary]
    #: The one genuinely optional field in this module: present only when the `state`
    #: filter did not name a real job state. The list comes back empty and this says why,
    #: which beats a 422 the dashboard would have to render as an error for what is only
    #: ever a typo in a query string.
    unknown_state: bool | None = None


class SubmitJobResponse(_Strict):
    job_id: str
    state: str
    latest_safe_start: str | None
    margin_s: int | None


# -------------------------------------------------------------------------- stats


class RegionStatsResponse(_Strict):
    region: str
    jobs: int
    avoided_gco2: float
    actual_gco2: float
    counterfactual_gco2: float
    saving_share: float
    mean_slack_h: float
    negative_jobs: int


class StatsResponse(_Strict):
    jobs: int
    avoided_gco2: float
    actual_gco2: float
    counterfactual_gco2: float
    saving_share: float
    mean_slack_h: float
    slack_consumed_h: float
    #: The three honesty fields, non-optional here exactly as they are non-optional in
    #: `stats_router` — a consumer cannot generate types that omit them.
    deadline_violations: int
    negative_jobs: int
    rejected_jobs: int
    healthy: bool
    by_region: list[RegionStatsResponse]


# ------------------------------------------------------------------------- errors


class ProblemResponse(_Strict):
    """RFC7807, as CONVENTIONS §3 specifies.

    Declared so the generated client knows an error body has a stable `type` URI to branch
    on, rather than discovering it by reading the Python.
    """

    type: str
    title: str
    status: int
    detail: str | None = None
    job_id: str | None = None
    reason: str | None = None
