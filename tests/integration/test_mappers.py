"""Domain model <-> ORM row round-trips against the real schema (T0.5).

These are integration tests on purpose. The ORM classes in `core.tables` are
hand-maintained to mirror a hand-written migration, and nothing checks that
correspondence statically — alembic autogenerate is deliberately not wired up
(it cannot see hypertables or the append-only trigger). So the correspondence is
verified by actually writing through the ORM and reading back, which is the only
thing that would catch a column renamed in one place and not the other.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cas.core.mappers import (
    attribution_to_row,
    event_to_row,
    intensity_to_row,
    job_to_row,
    official_forecast_to_row,
    row_to_attribution,
    row_to_event,
    row_to_intensity,
    row_to_job,
    row_to_official_forecast,
    row_to_weather,
    weather_to_row,
)
from cas.core.models import (
    AttributionRecord,
    IntensityForecast,
    IntensityObservation,
    Job,
    JobSpec,
    ResourceEstimate,
    WeatherObservation,
)
from cas.core.states import JobState
from cas.core.tables import (
    AttributionRow,
    CarbonIntensityRow,
    JobEventRow,
    JobRow,
    OfficialForecastRow,
    WeatherRow,
)

pytestmark = pytest.mark.integration

T0 = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)

#: A region no real collection produces.
#:
#: These tests originally used `"UK"` with an unfiltered `select(...).scalar_one()`,
#: which worked only while the database happened to hold nothing else. Once T1.5
#: loaded two years of real UK history the table stopped being empty and both
#: assumptions broke at once: `scalar_one()` found 35,040 rows, and the natural key
#: `(region, ts, source)` collided with a genuine settled period.
#:
#: The lesson generalises past these two tests — from now on the development
#: database permanently contains real data, so an integration test that assumes an
#: empty table is testing its own luck.
REGION = "TEST-MAPPER"


def make_job(**overrides) -> Job:
    return Job(
        **{
            "spec": JobSpec(
                deadline=T0 + timedelta(hours=9),
                duration_est_s=3600,
                resources=ResourceEstimate(cpu_cores=2.5, mem_gb=8.0),
                region_pref="UK",
                region_flexible=True,
                energy_estimate_kwh=1.25,
                external_ref="default/nightly-train",
            ),
            "submitted_at": T0,
            **overrides,
        }
    )


class TestObservationRoundTrip:
    async def test_carbon_intensity(self, session: AsyncSession):
        original = IntensityObservation(
            region=REGION,
            ts=T0,
            intensity_gco2_kwh=213.5,
            source="uk_nationalgrid",
            is_estimated=True,
        )
        session.add(intensity_to_row(original))
        await session.flush()
        session.expunge_all()

        stmt = select(CarbonIntensityRow).where(CarbonIntensityRow.region == REGION)
        row = (await session.execute(stmt)).scalar_one()
        assert row_to_intensity(row) == original

    async def test_weather_with_partial_measures(self, session: AsyncSession):
        # A partial record must survive the round trip as partial, not as zeros.
        original = WeatherObservation(
            region=REGION, ts=T0, source="open-meteo", wind_mps=8.2, temp_c=-3.5
        )
        session.add(weather_to_row(original))
        await session.flush()
        session.expunge_all()

        stmt = select(WeatherRow).where(WeatherRow.region == REGION)
        restored = row_to_weather((await session.execute(stmt)).scalar_one())
        assert restored == original
        assert restored.solar_irradiance_wm2 is None

    async def test_official_forecast_preserves_ts_issued(self, session: AsyncSession):
        # Without ts_issued the T2.2 baseline comparison leaks future information.
        original = IntensityForecast(
            region=REGION,
            ts_issued=T0,
            ts_target=T0 + timedelta(hours=24),
            intensity_gco2_kwh=145.0,
            source="uk_nationalgrid",
        )
        session.add(official_forecast_to_row(original))
        await session.flush()
        session.expunge_all()

        stmt = select(OfficialForecastRow).where(OfficialForecastRow.region == REGION)
        row = (await session.execute(stmt)).scalar_one()
        restored = row_to_official_forecast(row)
        assert restored.ts_issued == T0
        assert restored.horizon == timedelta(hours=24)


class TestJobRoundTrip:
    async def test_every_spec_field_survives(self, session: AsyncSession):
        original = make_job()
        session.add(job_to_row(original))
        await session.flush()
        session.expunge_all()

        restored = row_to_job((await session.execute(select(JobRow))).scalar_one())
        # `events` are stored in their own table, so they come back empty; the
        # rest must match exactly.
        assert restored.model_dump(exclude={"events"}) == original.model_dump(exclude={"events"})

    async def test_scheduling_fields_survive(self, session: AsyncSession):
        original = make_job()
        original.transition_to(JobState.QUEUED)
        original.latest_safe_start = T0 + timedelta(hours=7)
        original.transition_to(JobState.SCHEDULED)
        original.assigned_slot = T0 + timedelta(hours=4)
        original.assigned_region = "UK"

        session.add(job_to_row(original))
        await session.flush()
        session.expunge_all()

        restored = row_to_job((await session.execute(select(JobRow))).scalar_one())
        assert restored.state is JobState.SCHEDULED
        assert restored.latest_safe_start == T0 + timedelta(hours=7)
        assert restored.assigned_slot == T0 + timedelta(hours=4)
        assert restored.assigned_region == "UK"

    async def test_state_enum_maps_onto_the_database_type(self, session: AsyncSession):
        # core.states.JobState and the Postgres job_state labels must agree; a
        # mismatch would fail here rather than at first production write.
        for state in (JobState.QUEUED, JobState.RUNNING, JobState.FAILED):
            job = make_job()
            row = job_to_row(job)
            row.state = state
            session.add(row)
        await session.flush()
        session.expunge_all()

        stored = (await session.execute(select(JobRow.state))).scalars().all()
        assert set(stored) == {JobState.QUEUED, JobState.RUNNING, JobState.FAILED}

    async def test_timestamps_come_back_as_utc(self, session: AsyncSession):
        session.add(job_to_row(make_job()))
        await session.flush()
        session.expunge_all()

        restored = row_to_job((await session.execute(select(JobRow))).scalar_one())
        assert restored.submitted_at == T0
        assert restored.submitted_at.utcoffset() == timedelta(0)


class TestJobEventRoundTrip:
    async def test_transition_events_persist_with_their_reason(self, session: AsyncSession):
        job = make_job()
        job.transition_to(JobState.QUEUED, reason="admitted")
        job.transition_to(
            JobState.SCHEDULED,
            reason="cleanest feasible window",
            slot="2026-03-16T02:00:00Z",
            predicted_intensity_gco2_kwh=88,
        )

        # The job row must be flushed BEFORE its events. There is no
        # relationship() between JobEventRow and JobRow — only a raw FK column —
        # so SQLAlchemy's unit of work has no dependency to order the inserts by
        # and would otherwise write the events first, violating the FK. Any
        # repository persisting a transition has to do the same.
        session.add(job_to_row(job))
        await session.flush()
        for event in job.events:
            session.add(event_to_row(event))
        await session.flush()
        session.expunge_all()

        rows = (await session.execute(select(JobEventRow).order_by(JobEventRow.id))).scalars().all()
        restored = [row_to_event(row) for row in rows]

        assert [e.to_state for e in restored] == [JobState.QUEUED, JobState.SCHEDULED]
        assert [e.from_state for e in restored] == [JobState.SUBMITTED, JobState.QUEUED]
        # The decision's reason is thesis evidence and must survive storage.
        assert restored[1].detail == {
            "reason": "cleanest feasible window",
            "slot": "2026-03-16T02:00:00Z",
            "predicted_intensity_gco2_kwh": 88,
        }

    async def test_forced_dispatch_is_recorded_as_such(self, session: AsyncSession):
        # ARCHITECTURE §7: the guard logs FORCED_DISPATCH with its reason, and
        # this is the row an examiner would read to check the guarantee held.
        job = make_job()
        job.transition_to(JobState.QUEUED)
        event = job.transition_to(
            JobState.DISPATCHED,
            reason="FORCED_DISPATCH",
            margin_min=15,
            latest_safe_start="2026-03-15T17:45:00Z",
        )

        session.add(job_to_row(job))
        await session.flush()  # job before events — see the note above
        session.add(event_to_row(event))
        await session.flush()
        session.expunge_all()

        row = (await session.execute(select(JobEventRow))).scalar_one()
        restored = row_to_event(row)
        assert restored.from_state is JobState.QUEUED
        assert restored.to_state is JobState.DISPATCHED
        assert restored.detail["reason"] == "FORCED_DISPATCH"


class TestAttributionRoundTrip:
    async def test_round_trip(self, session: AsyncSession):
        job = make_job()
        session.add(job_to_row(job))
        await session.flush()

        original = AttributionRecord(
            job_id=job.id,
            region="UK",
            energy_kwh=1.25,
            actual_gco2=110.0,
            counterfactual_gco2=280.0,
            avoided_gco2=170.0,
            slack_consumed_h=4.5,
            actual_start=T0 + timedelta(hours=4, minutes=30),
            baseline_start=T0,
            runtime_s=3600,
            computed_at=T0 + timedelta(hours=6),
        )
        session.add(attribution_to_row(original))
        await session.flush()
        session.expunge_all()

        row = (await session.execute(select(AttributionRow))).scalar_one()
        restored = row_to_attribution(row)
        assert restored == original
        assert restored.saving_ratio == pytest.approx(170 / 280)
