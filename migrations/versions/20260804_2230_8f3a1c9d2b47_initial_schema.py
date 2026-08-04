"""initial schema — hypertables, jobs, audit trail, attribution

Implements ARCHITECTURE §5 in one migration (T0.4).

Three design points worth stating here, because they are load-bearing for the
thesis rather than incidental:

* **Natural-key primary keys on the time-series tables.** Ingestion is idempotent
  via `ON CONFLICT DO UPDATE` on those keys (CONVENTIONS §7). Re-polling a window
  or re-running a backfill chunk must never duplicate or corrupt a row, and the
  resumable-backfill test in T1.5 depends on exactly this.
* **`job_events` is append-only, enforced by a trigger, not by convention.** It
  is the audit trail behind the zero-violation claim, so making it
  *unmodifiable* rather than merely *not modified* is the difference between
  evidence and an assertion. See D-011.
* **`jobs(state, latest_safe_start)` is indexed** because the Deadline Safety
  Guard runs that query every 60 seconds and must never table-scan
  (ARCHITECTURE §7).

Revision ID: 8f3a1c9d2b47
Revises:
Create Date: 2026-08-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# An alembic revision identifier, not a credential — detect-secrets reads any
# hex string of this length as a possible key.
revision: str = "8f3a1c9d2b47"  # pragma: allowlist secret
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JOB_STATES = (
    "SUBMITTED",
    "QUEUED",
    "SCHEDULED",
    "DISPATCHED",
    "RUNNING",
    "COMPLETED",
    "REJECTED",
    "FAILED",
)

# Tables that become hypertables, with the time column they partition on and the
# columns to segment compressed chunks by.
HYPERTABLES = (
    ("carbon_intensity", "ts", "region, source"),
    ("weather", "ts", "region, source"),
    # Partitioned on ts_issued, not ts_target: leakage-free evaluation always
    # filters "what was known at time t", which is a ts_issued predicate (T2.2).
    ("official_forecast", "ts_issued", "region"),
)

COMPRESSION_AFTER = "30 days"


def _job_state_column_type() -> postgresql.ENUM:
    """Reference the existing `job_state` type without trying to create it.

    `create_type=False` matters: the type is created once, explicitly, in
    `upgrade()`. Without this flag SQLAlchemy emits `CREATE TYPE` again on the
    first `create_table` that uses it and the migration fails on a duplicate
    object — and it would fail a second time on the next table.
    """
    return postgresql.ENUM(*JOB_STATES, name="job_state", create_type=False)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")

    postgresql.ENUM(*JOB_STATES, name="job_state").create(op.get_bind(), checkfirst=True)
    job_state = _job_state_column_type()

    _create_carbon_intensity()
    _create_weather()
    _create_official_forecast()
    _create_jobs(job_state)
    _create_job_events(job_state)
    _create_attribution()
    _create_forecast_runs()

    for table, time_column, segment_by in HYPERTABLES:
        op.execute(f"SELECT create_hypertable('{table}', by_range('{time_column}'))")
        op.execute(
            f"ALTER TABLE {table} SET ("
            "  timescaledb.compress,"
            f"  timescaledb.compress_segmentby = '{segment_by}',"
            f"  timescaledb.compress_orderby = '{time_column} DESC'"
            ")"
        )
        op.execute(f"SELECT add_compression_policy('{table}', INTERVAL '{COMPRESSION_AFTER}')")

    _create_append_only_guard()


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS job_events_append_only ON job_events")
    op.execute("DROP FUNCTION IF EXISTS cas_reject_mutation()")

    # Reverse dependency order.
    op.drop_table("forecast_runs")
    op.drop_table("attribution")
    op.drop_table("job_events")
    op.drop_table("jobs")
    op.drop_table("official_forecast")
    op.drop_table("weather")
    op.drop_table("carbon_intensity")

    postgresql.ENUM(name="job_state").drop(op.get_bind(), checkfirst=True)
    # The timescaledb extension is deliberately left installed: it is part of the
    # environment, not of this schema, and other databases may rely on it.


# ---------------------------------------------------------------------------
# M1 — time series
# ---------------------------------------------------------------------------


def _create_carbon_intensity() -> None:
    op.create_table(
        "carbon_intensity",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("intensity_gco2_kwh", sa.Double(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        # True when the value is modelled rather than reported — a seasonal
        # fallback, or a settlement period the operator has not finalised
        # (ARCHITECTURE §11). Training and evaluation filter on this.
        sa.Column("is_estimated", sa.Boolean(), nullable=False, server_default=sa.false()),
        # Corrections arrive as new rows with a later ingested_at; raw
        # observations are never deleted (CONVENTIONS §7).
        sa.Column(
            "ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("intensity_gco2_kwh >= 0", name="ck_carbon_intensity_non_negative"),
        sa.PrimaryKeyConstraint("region", "ts", "source", name="pk_carbon_intensity"),
    )
    op.create_index("ix_carbon_intensity_region_ts", "carbon_intensity", ["region", "ts"])


def _create_weather() -> None:
    op.create_table(
        "weather",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("wind_mps", sa.Double(), nullable=True),
        sa.Column("solar_irradiance_wm2", sa.Double(), nullable=True),
        sa.Column("temp_c", sa.Double(), nullable=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column(
            "ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        # Nullable measures on purpose: a partial weather record is more useful
        # than none, and the model has a calendar-only fallback variant
        # (ARCHITECTURE §11).
        sa.CheckConstraint(
            "wind_mps IS NULL OR wind_mps >= 0", name="ck_weather_wind_non_negative"
        ),
        sa.PrimaryKeyConstraint("region", "ts", "source", name="pk_weather"),
    )
    op.create_index("ix_weather_region_ts", "weather", ["region", "ts"])


def _create_official_forecast() -> None:
    op.create_table(
        "official_forecast",
        sa.Column("region", sa.Text(), nullable=False),
        # When the operator published this forecast. Without it the baseline
        # comparison leaks future information and the whole T2.4 result is
        # invalid (RESULTS-CONTRACT §2).
        sa.Column("ts_issued", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ts_target", sa.DateTime(timezone=True), nullable=False),
        sa.Column("intensity_gco2_kwh", sa.Double(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False, server_default="uk_nationalgrid"),
        sa.CheckConstraint("ts_target >= ts_issued", name="ck_official_forecast_not_backwards"),
        sa.PrimaryKeyConstraint("region", "ts_issued", "ts_target", name="pk_official_forecast"),
    )
    op.create_index(
        "ix_official_forecast_target", "official_forecast", ["region", "ts_target", "ts_issued"]
    )


# ---------------------------------------------------------------------------
# M3/M4/M5 — jobs, scheduling, audit
# ---------------------------------------------------------------------------


def _create_jobs(job_state: postgresql.ENUM) -> None:
    op.create_table(
        "jobs",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_est_s", sa.Integer(), nullable=False),
        # Fractional cores are legal in Kubernetes resource requests.
        sa.Column("cpu_cores", sa.Double(), nullable=False),
        sa.Column("mem_gb", sa.Double(), nullable=False),
        sa.Column("region_pref", sa.Text(), nullable=True),
        sa.Column("region_flexible", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("state", job_state, nullable=False),
        # Written by the Safety Guard: deadline - duration - margin. Nullable
        # only between INSERT and the guard's first pass over the job.
        sa.Column("latest_safe_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("assigned_slot", sa.DateTime(timezone=True), nullable=True),
        sa.Column("assigned_region", sa.Text(), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        # Caller-supplied estimate when available; otherwise derived from
        # resources and measured runtime (ARCHITECTURE §8).
        sa.Column("energy_estimate_kwh", sa.Double(), nullable=True),
        # Identifies the upstream object, e.g. a Kubernetes namespace/name (M6).
        sa.Column("external_ref", sa.Text(), nullable=True),
        sa.Column("rejection_reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        # Admission rejects an impossible job rather than queueing it, but the
        # database refuses to store one either way (ARCHITECTURE §5).
        sa.CheckConstraint("deadline > submitted_at", name="ck_jobs_deadline_after_submit"),
        sa.CheckConstraint("duration_est_s > 0", name="ck_jobs_duration_positive"),
        sa.CheckConstraint("cpu_cores > 0", name="ck_jobs_cores_positive"),
        sa.CheckConstraint("mem_gb > 0", name="ck_jobs_mem_positive"),
    )
    # The Deadline Safety Guard's hot query, every 60 seconds: "which QUEUED or
    # SCHEDULED job has passed its latest safe start?" This must never be a
    # sequential scan (ARCHITECTURE §7).
    op.create_index("ix_jobs_state_latest_safe_start", "jobs", ["state", "latest_safe_start"])
    op.create_index("ix_jobs_assigned_slot", "jobs", ["assigned_slot"])
    op.create_index("ix_jobs_external_ref", "jobs", ["external_ref"], unique=False)


def _create_job_events(job_state: postgresql.ENUM) -> None:
    op.create_table(
        "job_events",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("event", sa.Text(), nullable=False),
        # from_state/to_state are recorded explicitly rather than being buried in
        # the JSON payload: the zero-violation argument is read off this table,
        # and a transition history should not require JSON extraction to audit.
        sa.Column("from_state", job_state, nullable=True),
        sa.Column("to_state", job_state, nullable=True),
        # Carries the decision's reason — chosen slot, predicted intensity,
        # alternatives, margin applied (CONVENTIONS §6).
        sa.Column("detail", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.ForeignKeyConstraint(
            ["job_id"], ["jobs.id"], name="fk_job_events_job", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_job_events_job_ts", "job_events", ["job_id", "ts"])
    op.create_index("ix_job_events_event", "job_events", ["event"])


def _create_attribution() -> None:
    op.create_table(
        "attribution",
        sa.Column("job_id", sa.Uuid(), primary_key=True),
        sa.Column("region", sa.Text(), nullable=False),
        # Estimated from allocated resources and measured runtime — never
        # measured at the wall (ARCHITECTURE §8). Stated in the thesis.
        sa.Column("energy_kwh", sa.Double(), nullable=False),
        sa.Column("actual_gco2", sa.Double(), nullable=False),
        # Integrated with OBSERVED intensity over the interval the job would have
        # occupied had it run immediately. Using forecast intensity here would
        # make the reported saving unfalsifiable.
        sa.Column("counterfactual_gco2", sa.Double(), nullable=False),
        sa.Column("avoided_gco2", sa.Double(), nullable=False),
        sa.Column("slack_consumed_h", sa.Double(), nullable=False),
        sa.Column("actual_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("baseline_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("runtime_s", sa.Integer(), nullable=False),
        sa.Column(
            "computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("energy_kwh >= 0", name="ck_attribution_energy_non_negative"),
        sa.CheckConstraint("slack_consumed_h >= 0", name="ck_attribution_slack_non_negative"),
        sa.ForeignKeyConstraint(
            ["job_id"], ["jobs.id"], name="fk_attribution_job", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_attribution_region_computed", "attribution", ["region", "computed_at"])


def _create_forecast_runs() -> None:
    op.create_table(
        "forecast_runs",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("horizon_h", sa.Integer(), nullable=False),
        # ARCHITECTURE §12: a result with no seed behind it cannot go in the
        # thesis, so the seed is stored with the run, not left in a shell history.
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("horizon_h > 0", name="ck_forecast_runs_horizon_positive"),
    )
    op.create_index("ix_forecast_runs_region_issued", "forecast_runs", ["region", "issued_at"])


# ---------------------------------------------------------------------------
# Append-only audit trail (D-011)
# ---------------------------------------------------------------------------


def _create_append_only_guard() -> None:
    """Make `job_events` physically append-only.

    The task prompt allows enforcing this at the application layer. It is done in
    the database instead because this table *is* the evidence for the project's
    headline claim: an examiner should not have to trust that the application
    never rewrote its own audit log. `TRUNCATE` is not blocked, so test fixtures
    can still reset the table.
    """
    op.execute(
        """
        CREATE OR REPLACE FUNCTION cas_reject_mutation() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION
                'job_events is append-only: % is not permitted (audit trail, ARCHITECTURE §5)',
                TG_OP
                USING ERRCODE = 'restrict_violation';
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER job_events_append_only
        BEFORE UPDATE OR DELETE ON job_events
        FOR EACH ROW EXECUTE FUNCTION cas_reject_mutation();
        """
    )
