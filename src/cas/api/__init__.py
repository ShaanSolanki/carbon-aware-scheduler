"""FastAPI surface over the scheduler (ARCHITECTURE §10).

Job submission and status, observed intensity series, forecasts with q10-q90
bands, cumulative statistics, an SSE stream for the dashboard, and the
`/healthz` `/readyz` `/metrics` triple.

Errors that reach this boundary become RFC7807 `problem+json` with a stable
`type` URI. OpenAPI is generated from the route models, and the dashboard's
typed client is generated from that schema.
"""
