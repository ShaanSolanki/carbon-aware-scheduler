"""Explicit converters between domain models and ORM rows (T0.5).

One function per direction per type, by design. The alternative — a single class
serving as both the validation boundary and the persistence row — couples the API
contract to the storage layout, so a column rename becomes a breaking API change.

Every converter is total: it maps all fields or fails. `Job` is the one asymmetric
case, because a `JobRow` stores the spec flattened while the domain model nests it,
and because `Job.events` are persisted as separate rows rather than being part of
the job row.
"""

from __future__ import annotations

from datetime import datetime

from cas.core.models import (
    AttributionRecord,
    IntensityForecast,
    IntensityObservation,
    Job,
    JobEvent,
    JobSpec,
    ResourceEstimate,
    WeatherObservation,
)
from cas.core.tables import (
    AttributionRow,
    CarbonIntensityRow,
    JobEventRow,
    JobRow,
    OfficialForecastRow,
    WeatherRow,
)
from cas.core.timeutil import ensure_utc

# ---------------------------------------------------------------------------
# M1 — observations
# ---------------------------------------------------------------------------


def intensity_to_row(obs: IntensityObservation) -> CarbonIntensityRow:
    return CarbonIntensityRow(
        region=obs.region,
        ts=obs.ts,
        source=obs.source,
        intensity_gco2_kwh=obs.intensity_gco2_kwh,
        is_estimated=obs.is_estimated,
    )


def row_to_intensity(row: CarbonIntensityRow) -> IntensityObservation:
    return IntensityObservation(
        region=row.region,
        # Postgres returns an aware datetime, but the session's timezone setting
        # decides the offset. Normalising here keeps ARCHITECTURE §4 true for
        # values that came *out* of the database, not only for ones going in.
        ts=ensure_utc(row.ts, name="carbon_intensity.ts"),
        source=row.source,
        intensity_gco2_kwh=row.intensity_gco2_kwh,
        is_estimated=row.is_estimated,
    )


def weather_to_row(obs: WeatherObservation) -> WeatherRow:
    return WeatherRow(
        region=obs.region,
        ts=obs.ts,
        source=obs.source,
        wind_mps=obs.wind_mps,
        solar_irradiance_wm2=obs.solar_irradiance_wm2,
        temp_c=obs.temp_c,
    )


def row_to_weather(row: WeatherRow) -> WeatherObservation:
    return WeatherObservation(
        region=row.region,
        ts=ensure_utc(row.ts, name="weather.ts"),
        source=row.source,
        wind_mps=row.wind_mps,
        solar_irradiance_wm2=row.solar_irradiance_wm2,
        temp_c=row.temp_c,
    )


def official_forecast_to_row(forecast: IntensityForecast) -> OfficialForecastRow:
    """Only the point forecast is stored: the operator publishes no band."""
    return OfficialForecastRow(
        region=forecast.region,
        ts_issued=forecast.ts_issued,
        ts_target=forecast.ts_target,
        intensity_gco2_kwh=forecast.intensity_gco2_kwh,
        source=forecast.source,
    )


def row_to_official_forecast(row: OfficialForecastRow) -> IntensityForecast:
    return IntensityForecast(
        region=row.region,
        ts_issued=ensure_utc(row.ts_issued, name="official_forecast.ts_issued"),
        ts_target=ensure_utc(row.ts_target, name="official_forecast.ts_target"),
        intensity_gco2_kwh=row.intensity_gco2_kwh,
        source=row.source,
    )


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def job_to_row(job: Job) -> JobRow:
    """Flatten a job into its row. `job.events` are persisted separately."""
    return JobRow(
        id=job.id,
        submitted_at=job.submitted_at,
        deadline=job.spec.deadline,
        duration_est_s=job.spec.duration_est_s,
        cpu_cores=job.spec.resources.cpu_cores,
        mem_gb=job.spec.resources.mem_gb,
        region_pref=job.spec.region_pref,
        region_flexible=job.spec.region_flexible,
        state=job.state,
        latest_safe_start=job.latest_safe_start,
        assigned_slot=job.assigned_slot,
        assigned_region=job.assigned_region,
        dispatched_at=job.dispatched_at,
        completed_at=job.completed_at,
        energy_estimate_kwh=job.spec.energy_estimate_kwh,
        external_ref=job.spec.external_ref,
        rejection_reason=job.rejection_reason,
    )


def row_to_job(row: JobRow) -> Job:
    """Rebuild the domain model. `events` come back empty — they live in their own table."""
    return Job(
        id=row.id,
        spec=JobSpec(
            deadline=ensure_utc(row.deadline, name="jobs.deadline"),
            duration_est_s=row.duration_est_s,
            resources=ResourceEstimate(cpu_cores=row.cpu_cores, mem_gb=row.mem_gb),
            region_pref=row.region_pref,
            region_flexible=row.region_flexible,
            energy_estimate_kwh=row.energy_estimate_kwh,
            external_ref=row.external_ref,
        ),
        submitted_at=ensure_utc(row.submitted_at, name="jobs.submitted_at"),
        state=row.state,
        latest_safe_start=_opt_utc(row.latest_safe_start),
        assigned_slot=_opt_utc(row.assigned_slot),
        assigned_region=row.assigned_region,
        dispatched_at=_opt_utc(row.dispatched_at),
        completed_at=_opt_utc(row.completed_at),
        rejection_reason=row.rejection_reason,
    )


def event_to_row(event: JobEvent) -> JobEventRow:
    """Convert one audit event.

    **Ordering constraint for callers:** flush the `JobRow` before its events.
    There is no `relationship()` between `JobEventRow` and `JobRow` — only a raw
    foreign key column — so SQLAlchemy's unit of work has no dependency to order
    the inserts by, and will otherwise write events first and violate the FK.
    A repository must persist the job, flush, then persist its events, all inside
    one transaction so the state and its audit trail commit together.
    """
    return JobEventRow(
        job_id=event.job_id,
        ts=event.ts,
        event=event.event,
        from_state=event.from_state,
        to_state=event.to_state,
        detail=event.detail,
    )


def row_to_event(row: JobEventRow) -> JobEvent:
    return JobEvent(
        job_id=row.job_id,
        ts=ensure_utc(row.ts, name="job_events.ts"),
        event=row.event,
        from_state=row.from_state,
        to_state=row.to_state,
        detail=row.detail,
    )


# ---------------------------------------------------------------------------
# M8 — attribution
# ---------------------------------------------------------------------------


def attribution_to_row(record: AttributionRecord) -> AttributionRow:
    return AttributionRow(
        job_id=record.job_id,
        region=record.region,
        energy_kwh=record.energy_kwh,
        actual_gco2=record.actual_gco2,
        counterfactual_gco2=record.counterfactual_gco2,
        avoided_gco2=record.avoided_gco2,
        slack_consumed_h=record.slack_consumed_h,
        actual_start=record.actual_start,
        baseline_start=record.baseline_start,
        runtime_s=record.runtime_s,
        computed_at=record.computed_at,
    )


def row_to_attribution(row: AttributionRow) -> AttributionRecord:
    return AttributionRecord(
        job_id=row.job_id,
        region=row.region,
        energy_kwh=row.energy_kwh,
        actual_gco2=row.actual_gco2,
        counterfactual_gco2=row.counterfactual_gco2,
        avoided_gco2=row.avoided_gco2,
        slack_consumed_h=row.slack_consumed_h,
        actual_start=ensure_utc(row.actual_start, name="attribution.actual_start"),
        baseline_start=ensure_utc(row.baseline_start, name="attribution.baseline_start"),
        runtime_s=row.runtime_s,
        computed_at=ensure_utc(row.computed_at, name="attribution.computed_at"),
    )


def _opt_utc(value: datetime | None) -> datetime | None:
    """Normalise an optional timestamp read from the database."""
    return None if value is None else ensure_utc(value)
