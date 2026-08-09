"""SQLAlchemy 2.0 ORM rows (T0.5).

These mirror the migration in `migrations/versions/` exactly. They are a
**separate** set of classes from the pydantic domain models in `core.models`,
converted explicitly in `core.mappers` — no dual-purpose class serves as both a
validation boundary and a persistence row. That costs a little duplication and
buys the ability to change the storage layout without changing the API contract,
or vice versa.

This metadata is deliberately **not** wired into alembic autogenerate. The schema
contains hypertables, compression policies and the append-only trigger, none of
which autogenerate can see; pointed at these classes it would propose dropping
them. Migrations are written by hand (see `migrations/env.py`).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ENUM, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from cas.core.states import JobState

#: `create_type=False`: the type is owned by the migration, not by the ORM.
JOB_STATE = ENUM(
    JobState,
    name="job_state",
    create_type=False,
    values_callable=lambda enum: [member.value for member in enum],
)

#: Every timestamp column in this schema. Timezone-aware without exception.
Timestamp = DateTime(timezone=True)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# M1 — hypertables
# ---------------------------------------------------------------------------


class CarbonIntensityRow(Base):
    __tablename__ = "carbon_intensity"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(Timestamp, primary_key=True)
    source: Mapped[str] = mapped_column(Text, primary_key=True)
    intensity_gco2_kwh: Mapped[float] = mapped_column(Double, nullable=False)
    is_estimated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ingested_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        CheckConstraint("intensity_gco2_kwh >= 0", name="ck_carbon_intensity_non_negative"),
        Index("ix_carbon_intensity_region_ts", "region", "ts"),
    )


class WeatherRow(Base):
    __tablename__ = "weather"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    ts: Mapped[datetime] = mapped_column(Timestamp, primary_key=True)
    source: Mapped[str] = mapped_column(Text, primary_key=True)
    wind_mps: Mapped[float | None] = mapped_column(Double)
    solar_irradiance_wm2: Mapped[float | None] = mapped_column(Double)
    temp_c: Mapped[float | None] = mapped_column(Double)
    ingested_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        CheckConstraint("wind_mps IS NULL OR wind_mps >= 0", name="ck_weather_wind_non_negative"),
        Index("ix_weather_region_ts", "region", "ts"),
    )


class OfficialForecastRow(Base):
    __tablename__ = "official_forecast"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    ts_issued: Mapped[datetime] = mapped_column(Timestamp, primary_key=True)
    ts_target: Mapped[datetime] = mapped_column(Timestamp, primary_key=True)
    intensity_gco2_kwh: Mapped[float] = mapped_column(Double, nullable=False)
    source: Mapped[str] = mapped_column(Text, server_default="uk_nationalgrid")

    __table_args__ = (
        CheckConstraint("ts_target >= ts_issued", name="ck_official_forecast_not_backwards"),
        Index("ix_official_forecast_target", "region", "ts_target", "ts_issued"),
    )


class SeasonalProfileRow(Base):
    """`(region, month, day_type, hour)` mean intensity — ARCHITECTURE §11's last tier.

    The bottom of the degradation ladder. Its purpose is that a source outage costs
    *accuracy* rather than *availability*: with no intensity at all the solver has
    nothing to optimise and every job reverts to first-come-first-served, which is
    the baseline the thesis argues against.
    """

    __tablename__ = "seasonal_profile"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    month: Mapped[int] = mapped_column(Integer, primary_key=True)
    day_type: Mapped[str] = mapped_column(Text, primary_key=True)
    hour: Mapped[int] = mapped_column(Integer, primary_key=True)
    mean_gco2_kwh: Mapped[float] = mapped_column(Double, nullable=False)
    #: A bucket of 4 samples and one of 400 are both "the profile"; only one is
    #: worth trusting, so the count travels with the mean.
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    #: True when no settled observations existed and the profile had to be built
    #: from derived values (e.g. an EIA-only region, D-017). Recorded because a
    #: profile of estimates would otherwise be indistinguishable from one of
    #: measurements.
    built_from_estimated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    computed_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        CheckConstraint("month BETWEEN 1 AND 12", name="ck_seasonal_profile_month"),
        CheckConstraint("hour BETWEEN 0 AND 23", name="ck_seasonal_profile_hour"),
        CheckConstraint("mean_gco2_kwh >= 0", name="ck_seasonal_profile_non_negative"),
        CheckConstraint("sample_count > 0", name="ck_seasonal_profile_has_samples"),
        CheckConstraint("day_type IN ('weekday', 'weekend')", name="ck_seasonal_profile_day_type"),
    )


class BackfillChunkStatus(StrEnum):
    """Lifecycle of one backfill chunk.

    `PENDING` is written *before* the fetch, so an interrupted chunk is
    distinguishable from one never attempted. Without that distinction a resumed
    run cannot tell "we crashed inside this chunk" from "we never got here", and
    the honest answer to both — redo it — would look like the same thing as
    silently skipping it.
    """

    PENDING = "PENDING"
    DONE = "DONE"
    FAILED = "FAILED"


BACKFILL_CHUNK_STATUS = ENUM(
    BackfillChunkStatus,
    name="backfill_chunk_status",
    create_type=False,
    values_callable=lambda enum: [member.value for member in enum],
)


class BackfillProgressRow(Base):
    """One row per (region, source, kind, chunk) — the resume checkpoint (T1.5)."""

    __tablename__ = "backfill_progress"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(Text, primary_key=True)
    #: `carbon` or `weather`. In the key because one command backfills both over
    #: the same range, and without it one would mark the other complete.
    kind: Mapped[str] = mapped_column(Text, primary_key=True)
    chunk_start: Mapped[datetime] = mapped_column(Timestamp, primary_key=True)
    chunk_end: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    status: Mapped[BackfillChunkStatus] = mapped_column(BACKFILL_CHUNK_STATUS, nullable=False)
    rows_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(Timestamp)

    __table_args__ = (
        CheckConstraint("chunk_end > chunk_start", name="ck_backfill_progress_ordered"),
        CheckConstraint("rows_written >= 0", name="ck_backfill_progress_rows_non_negative"),
        Index("ix_backfill_progress_resume", "region", "source", "kind", "status"),
    )


# ---------------------------------------------------------------------------
# M3/M4/M5 — jobs
# ---------------------------------------------------------------------------


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=func.gen_random_uuid())
    submitted_at: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    deadline: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    duration_est_s: Mapped[int] = mapped_column(Integer, nullable=False)
    cpu_cores: Mapped[float] = mapped_column(Double, nullable=False)
    mem_gb: Mapped[float] = mapped_column(Double, nullable=False)
    region_pref: Mapped[str | None] = mapped_column(Text)
    region_flexible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    state: Mapped[JobState] = mapped_column(JOB_STATE, nullable=False)
    latest_safe_start: Mapped[datetime | None] = mapped_column(Timestamp)
    assigned_slot: Mapped[datetime | None] = mapped_column(Timestamp)
    assigned_region: Mapped[str | None] = mapped_column(Text)
    dispatched_at: Mapped[datetime | None] = mapped_column(Timestamp)
    completed_at: Mapped[datetime | None] = mapped_column(Timestamp)
    energy_estimate_kwh: Mapped[float | None] = mapped_column(Double)
    external_ref: Mapped[str | None] = mapped_column(Text)
    rejection_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        # REJECTED is exempt: admission's first check is "deadline in the future, else
        # REJECTED", so the row recording that rejection necessarily has a past deadline.
        # Every state the guard or the solver can see is still bound (migration
        # d5a9c31e8f42).
        CheckConstraint(
            "state = 'REJECTED' OR deadline > submitted_at",
            name="ck_jobs_deadline_after_submit",
        ),
        CheckConstraint("duration_est_s > 0", name="ck_jobs_duration_positive"),
        CheckConstraint("cpu_cores > 0", name="ck_jobs_cores_positive"),
        CheckConstraint("mem_gb > 0", name="ck_jobs_mem_positive"),
        # The Safety Guard's hot query, every 60 seconds (ARCHITECTURE §7).
        Index("ix_jobs_state_latest_safe_start", "state", "latest_safe_start"),
        Index("ix_jobs_assigned_slot", "assigned_slot"),
        Index("ix_jobs_external_ref", "external_ref"),
    )


class JobEventRow(Base):
    """Append-only. UPDATE and DELETE are refused by a database trigger (D-011)."""

    __tablename__ = "job_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("jobs.id", ondelete="CASCADE", name="fk_job_events_job"), nullable=False
    )
    ts: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())
    event: Mapped[str] = mapped_column(Text, nullable=False)
    from_state: Mapped[JobState | None] = mapped_column(JOB_STATE)
    to_state: Mapped[JobState | None] = mapped_column(JOB_STATE)
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)

    __table_args__ = (
        Index("ix_job_events_job_ts", "job_id", "ts"),
        Index("ix_job_events_event", "event"),
    )


# ---------------------------------------------------------------------------
# M8 — attribution
# ---------------------------------------------------------------------------


class StatsRollupRow(Base):
    """Running totals per region, folded forward as each job is attributed (T5.3).

    A maintained summary rather than an aggregate over `attribution` on every request, so
    the dashboard's cost does not grow with the number of jobs the system has ever run.

    It is a **cache of a derivable fact**, and the derivation is kept: `stats.verify`
    recomputes the same numbers from `attribution` and hands both back so a test can
    compare them. A rollup that has silently drifted is worse than no rollup, because the
    figure it feeds is the headline number of the results chapter.
    """

    __tablename__ = "stats_rollup"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    jobs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: May be negative in total, not just per job — a period in which the forecast was
    #: mostly wrong is a legitimate, reportable outcome.
    avoided_gco2: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    actual_gco2: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    counterfactual_gco2: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    slack_consumed_h: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    negative_jobs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())


class AttributionRow(Base):
    __tablename__ = "attribution"

    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("jobs.id", ondelete="CASCADE", name="fk_attribution_job"), primary_key=True
    )
    region: Mapped[str] = mapped_column(Text, nullable=False)
    energy_kwh: Mapped[float] = mapped_column(Double, nullable=False)
    actual_gco2: Mapped[float] = mapped_column(Double, nullable=False)
    counterfactual_gco2: Mapped[float] = mapped_column(Double, nullable=False)
    avoided_gco2: Mapped[float] = mapped_column(Double, nullable=False)
    slack_consumed_h: Mapped[float] = mapped_column(Double, nullable=False)
    actual_start: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    baseline_start: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    runtime_s: Mapped[int] = mapped_column(Integer, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        CheckConstraint("energy_kwh >= 0", name="ck_attribution_energy_non_negative"),
        CheckConstraint("slack_consumed_h >= 0", name="ck_attribution_slack_non_negative"),
        Index("ix_attribution_region_computed", "region", "computed_at"),
    )


class ForecastRunRow(Base):
    __tablename__ = "forecast_runs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=func.gen_random_uuid())
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    region: Mapped[str] = mapped_column(Text, nullable=False)
    issued_at: Mapped[datetime] = mapped_column(Timestamp, nullable=False)
    horizon_h: Mapped[int] = mapped_column(Integer, nullable=False)
    #: ARCHITECTURE §12 — a reported number with no seed behind it is not usable.
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(Timestamp, server_default=func.now())

    __table_args__ = (
        CheckConstraint("horizon_h > 0", name="ck_forecast_runs_horizon_positive"),
        Index("ix_forecast_runs_region_issued", "region", "issued_at"),
    )
