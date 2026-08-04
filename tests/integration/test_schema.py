"""Schema invariants (T0.4).

These assert the properties the rest of the system *relies* on, not merely that
tables exist:

* the time-series tables are genuinely hypertables, not plain tables that
  silently accepted the DDL;
* the Safety Guard's hot query uses an index rather than scanning;
* ingestion is idempotent on the natural key;
* `job_events` cannot be modified or deleted, at all.
"""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = pytest.mark.integration

HYPERTABLES = ["carbon_intensity", "weather", "official_forecast"]
T0 = datetime(2026, 3, 15, 10, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
async def _clean(pg_engine: AsyncEngine):
    """Reset mutable tables around each test.

    TRUNCATE, not DELETE — `job_events` blocks DELETE by trigger, and TRUNCATE
    deliberately still works so that fixtures like this one remain possible.
    """
    yield
    async with pg_engine.begin() as conn:
        await conn.execute(
            text("TRUNCATE jobs, job_events, attribution, forecast_runs, carbon_intensity CASCADE")
        )


class TestHypertables:
    @pytest.mark.parametrize("table", HYPERTABLES)
    async def test_table_is_a_real_hypertable(self, pg_engine: AsyncEngine, table: str):
        # The DoD's actual check: TimescaleDB's own catalogue, not our DDL.
        async with pg_engine.connect() as conn:
            found = (
                await conn.execute(
                    text(
                        "SELECT hypertable_name FROM timescaledb_information.hypertables "
                        "WHERE hypertable_name = :t"
                    ),
                    {"t": table},
                )
            ).scalar_one_or_none()
        assert found == table, f"{table} is not a hypertable"

    @pytest.mark.parametrize(
        ("table", "expected_column"),
        [("carbon_intensity", "ts"), ("weather", "ts"), ("official_forecast", "ts_issued")],
    )
    async def test_partitions_on_the_intended_time_column(
        self, pg_engine: AsyncEngine, table: str, expected_column: str
    ):
        # official_forecast partitions on ts_issued, not ts_target: leakage-free
        # evaluation filters on "what was known at time t" (T2.2).
        async with pg_engine.connect() as conn:
            column = (
                await conn.execute(
                    text(
                        "SELECT column_name FROM timescaledb_information.dimensions "
                        "WHERE hypertable_name = :t AND dimension_number = 1"
                    ),
                    {"t": table},
                )
            ).scalar_one()
        assert column == expected_column

    @pytest.mark.parametrize("table", HYPERTABLES)
    async def test_compression_is_enabled(self, pg_engine: AsyncEngine, table: str):
        async with pg_engine.connect() as conn:
            enabled = (
                await conn.execute(
                    text(
                        "SELECT compression_enabled FROM timescaledb_information.hypertables "
                        "WHERE hypertable_name = :t"
                    ),
                    {"t": table},
                )
            ).scalar_one()
        assert enabled is True

    @pytest.mark.parametrize("table", HYPERTABLES)
    async def test_compression_policy_exists_at_thirty_days(
        self, pg_engine: AsyncEngine, table: str
    ):
        async with pg_engine.connect() as conn:
            config = (
                await conn.execute(
                    text(
                        "SELECT config FROM timescaledb_information.jobs "
                        "WHERE proc_name = 'policy_compression' AND hypertable_name = :t"
                    ),
                    {"t": table},
                )
            ).scalar_one()
        assert config["compress_after"] == "30 days"


class TestGuardHotPath:
    async def test_guard_query_uses_an_index_not_a_scan(self, pg_engine: AsyncEngine):
        """ARCHITECTURE §7: this query runs every 60 seconds and must not scan.

        Rows are inserted and ANALYZEd first, because on an empty table the
        planner will pick a sequential scan no matter what indexes exist — a
        test that asserted this against zero rows would prove nothing.
        """
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO jobs (submitted_at, deadline, duration_est_s, cpu_cores,"
                    " mem_gb, state, latest_safe_start)"
                    " SELECT :submitted, :deadline, 3600, 2, 4,"
                    "        (ARRAY['QUEUED','SCHEDULED','COMPLETED','RUNNING']"
                    "         ::job_state[])[1 + mod(i, 4)],"
                    "        CAST(:safe_base AS timestamptz)"
                    "        + mod(i, 600) * interval '1 minute'"
                    " FROM generate_series(1, 4000) AS s(i)"
                ),
                # One bind per placeholder, cast where used in arithmetic, and
                # mod() rather than the % operator. asyncpg infers parameter
                # types from context and refuses when the same placeholder is
                # used as both a timestamp and an interval operand; `%` inside a
                # text() construct reaches the server verbatim, where it is not
                # the modulo operator.
                {"submitted": T0, "deadline": T0 + timedelta(hours=12), "safe_base": T0},
            )
            await conn.execute(text("ANALYZE jobs"))
            plan = "\n".join(
                row[0]
                for row in (
                    await conn.execute(
                        text(
                            "EXPLAIN SELECT id FROM jobs"
                            " WHERE state IN ('QUEUED','SCHEDULED') AND latest_safe_start <= :now"
                        ),
                        {"now": T0 + timedelta(minutes=5)},
                    )
                ).fetchall()
            )

        assert "Seq Scan" not in plan, f"Safety Guard query is scanning:\n{plan}"
        assert "ix_jobs_state_latest_safe_start" in plan, f"expected index not used:\n{plan}"


class TestIdempotentIngestion:
    async def test_upsert_on_the_natural_key_does_not_duplicate(self, pg_engine: AsyncEngine):
        # CONVENTIONS §7 and the whole resumable-backfill guarantee in T1.5 rest
        # on this: re-polling a window must be a no-op, not a second row.
        insert = text(
            "INSERT INTO carbon_intensity (region, ts, intensity_gco2_kwh, source, is_estimated)"
            " VALUES (:region, :ts, :v, :source, false)"
            " ON CONFLICT (region, ts, source) DO UPDATE"
            " SET intensity_gco2_kwh = EXCLUDED.intensity_gco2_kwh,"
            "     ingested_at = now()"
        )
        args = {"region": "UK", "ts": T0, "source": "uk_nationalgrid"}
        async with pg_engine.begin() as conn:
            await conn.execute(insert, {**args, "v": 200.0})
            await conn.execute(insert, {**args, "v": 213.5})  # a correction
            count = (await conn.execute(text("SELECT count(*) FROM carbon_intensity"))).scalar_one()
            value = (
                await conn.execute(text("SELECT intensity_gco2_kwh FROM carbon_intensity"))
            ).scalar_one()

        assert count == 1
        assert value == pytest.approx(213.5)

    async def test_negative_intensity_is_rejected(self, pg_engine: AsyncEngine):
        with pytest.raises(IntegrityError):
            async with pg_engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO carbon_intensity (region, ts, intensity_gco2_kwh, source)"
                        " VALUES ('UK', :ts, -5, 'uk_nationalgrid')"
                    ),
                    {"ts": T0},
                )

    async def test_forecast_cannot_target_before_it_was_issued(self, pg_engine: AsyncEngine):
        with pytest.raises(IntegrityError):
            async with pg_engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO official_forecast"
                        " (region, ts_issued, ts_target, intensity_gco2_kwh)"
                        " VALUES ('UK', :issued, :target, 180)"
                    ),
                    {"issued": T0, "target": T0 - timedelta(hours=1)},
                )


class TestJobConstraints:
    async def test_deadline_must_follow_submission(self, pg_engine: AsyncEngine):
        with pytest.raises(IntegrityError):
            await self._insert_job(pg_engine, deadline=T0 - timedelta(hours=1))

    async def test_duration_must_be_positive(self, pg_engine: AsyncEngine):
        with pytest.raises(IntegrityError):
            await self._insert_job(pg_engine, duration_est_s=0)

    async def test_resources_must_be_positive(self, pg_engine: AsyncEngine):
        with pytest.raises(IntegrityError):
            await self._insert_job(pg_engine, cpu_cores=0)

    async def test_unknown_state_is_rejected_by_the_enum(self, pg_engine: AsyncEngine):
        with pytest.raises(DBAPIError):
            await self._insert_job(pg_engine, state="PONDERING")

    async def test_valid_job_is_accepted_and_keeps_utc(self, pg_engine: AsyncEngine):
        job_id = await self._insert_job(pg_engine)
        async with pg_engine.connect() as conn:
            deadline = (
                await conn.execute(text("SELECT deadline FROM jobs WHERE id = :id"), {"id": job_id})
            ).scalar_one()
        assert deadline.tzinfo is not None
        assert deadline.astimezone(UTC) == T0 + timedelta(hours=9)

    @staticmethod
    async def _insert_job(
        engine: AsyncEngine,
        *,
        deadline: datetime | None = None,
        duration_est_s: int = 3600,
        cpu_cores: float = 2.0,
        state: str = "SUBMITTED",
    ) -> uuid.UUID:
        async with engine.begin() as conn:
            return (
                await conn.execute(
                    text(
                        "INSERT INTO jobs (submitted_at, deadline, duration_est_s, cpu_cores,"
                        " mem_gb, state) VALUES (:submitted, :deadline, :dur, :cores, 4,"
                        " CAST(:state AS job_state)) RETURNING id"
                    ),
                    {
                        "submitted": T0,
                        "deadline": deadline or T0 + timedelta(hours=9),
                        "dur": duration_est_s,
                        "cores": cpu_cores,
                        "state": state,
                    },
                )
            ).scalar_one()


class TestAuditTrailIsAppendOnly:
    """`job_events` is the evidence behind the zero-violation claim (D-011).

    An examiner should not have to trust that the application never rewrote its
    own audit log, so the database refuses.
    """

    async def _job_with_event(self, engine: AsyncEngine) -> uuid.UUID:
        async with engine.begin() as conn:
            job_id = (
                await conn.execute(
                    text(
                        "INSERT INTO jobs (submitted_at, deadline, duration_est_s, cpu_cores,"
                        " mem_gb, state) VALUES (:submitted, :deadline, 3600, 2, 4,"
                        " 'SUBMITTED') RETURNING id"
                    ),
                    {"submitted": T0, "deadline": T0 + timedelta(hours=9)},
                )
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO job_events (job_id, event, from_state, to_state, detail)"
                    " VALUES (:id, 'QUEUED', 'SUBMITTED', 'QUEUED', '{\"reason\": \"admitted\"}')"
                ),
                {"id": job_id},
            )
        return job_id

    async def test_insert_is_allowed(self, pg_engine: AsyncEngine):
        job_id = await self._job_with_event(pg_engine)
        async with pg_engine.connect() as conn:
            count = (
                await conn.execute(
                    text("SELECT count(*) FROM job_events WHERE job_id = :id"), {"id": job_id}
                )
            ).scalar_one()
        assert count == 1

    async def test_update_is_refused(self, pg_engine: AsyncEngine):
        await self._job_with_event(pg_engine)
        with pytest.raises(DBAPIError, match="append-only"):
            async with pg_engine.begin() as conn:
                await conn.execute(text("UPDATE job_events SET event = 'REWRITTEN'"))

    async def test_delete_is_refused(self, pg_engine: AsyncEngine):
        await self._job_with_event(pg_engine)
        with pytest.raises(DBAPIError, match="append-only"):
            async with pg_engine.begin() as conn:
                await conn.execute(text("DELETE FROM job_events"))

    async def test_deleting_the_parent_job_cannot_erase_its_history(self, pg_engine: AsyncEngine):
        # The FK cascade fires the same trigger, so even removing the job cannot
        # take the audit trail with it.
        job_id = await self._job_with_event(pg_engine)
        with pytest.raises(DBAPIError, match="append-only"):
            async with pg_engine.begin() as conn:
                await conn.execute(text("DELETE FROM jobs WHERE id = :id"), {"id": job_id})

    async def test_detail_payload_round_trips_as_json(self, pg_engine: AsyncEngine):
        job_id = await self._job_with_event(pg_engine)
        async with pg_engine.connect() as conn:
            detail = (
                await conn.execute(
                    text("SELECT detail FROM job_events WHERE job_id = :id"), {"id": job_id}
                )
            ).scalar_one()
        assert detail == {"reason": "admitted"}
