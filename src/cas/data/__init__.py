"""M1 — Carbon Data Collector.

Acquires grid carbon intensity and weather, stores it as TimescaleDB
hypertables, and keeps serving when upstream sources fail.

Responsibilities: source adapters behind one `CarbonSource` protocol, a polling
collector with idempotent upsert and a per-source circuit breaker, a resumable
checkpointed backfill, data-quality reporting, and the seasonal-average profile
that backs the offline degradation path (ARCHITECTURE §11).

Adding a region or a source must never require touching scheduler code.
"""
