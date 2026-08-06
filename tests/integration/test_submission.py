"""Submission end to end (T3.2).

The unit tests in `test_admission.py` cover the decision. These cover what happens to it:
that a queued job reaches the database with the bound the Safety Guard needs, that a
rejection is persisted with its reason rather than vanishing, that the audit trail records
both, and that the HTTP contract distinguishes the two by status code.

Every job here carries an `external_ref` starting with `TEST-SUBMISSION`, and the
autouse `_cleanup` fixture removes them by that prefix. See its docstring for why the
teardown has to lift the append-only trigger to do it.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.api import jobs_router
from cas.core.models import JobSpec, ResourceEstimate
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.tables import JobEventRow, JobRow
from cas.schedule.admission import RejectionReason
from cas.schedule.repository import JobRepository
from cas.schedule.submission import SubmissionService

pytestmark = pytest.mark.integration

REF = "TEST-SUBMISSION"
HOUR = timedelta(hours=1)


def spec(
    *,
    deadline: datetime,
    duration_est_s: int = 3600,
    cpu_cores: float = 4,
    mem_gb: float = 16,
    ref: str = REF,
) -> JobSpec:
    return JobSpec(
        deadline=deadline,
        duration_est_s=duration_est_s,
        resources=ResourceEstimate(cpu_cores=cpu_cores, mem_gb=mem_gb),
        external_ref=ref,
    )


@pytest.fixture
async def service(
    session_factory: async_sessionmaker[AsyncSession],
) -> SubmissionService:
    """A service with **no forecast**, so every margin is MAX_MARGIN.

    Deliberate: these tests are about persistence and the HTTP contract, and a real
    forecast would make the recorded `latest_safe_start` depend on whatever a model
    happened to predict that day. The margin computation has its own tests.
    """
    return SubmissionService(
        session_factory=session_factory,
        scheduler=SchedulerSettings(),
        guard=GuardSettings(),
        forecast=None,
    )


@pytest.fixture(autouse=True)
async def _cleanup(session_factory: async_sessionmaker[AsyncSession]):
    """Remove this test's jobs, briefly lifting the append-only guard to do it.

    `SubmissionService` owns its transaction — that is the thing under test — so it
    cannot be handed the rolling-back `session` fixture, and its rows really do commit.
    Deleting them cascades into `job_events`, where the `job_events_append_only` trigger
    refuses the DELETE (D-011). **That refusal is correct and worth keeping**: the table
    is the evidence behind the zero-violation claim, and a test suite is not a reason to
    weaken it in production.

    So the trigger is disabled for the length of one teardown statement and restored in
    a `finally`. Narrow and explicit beats the alternatives: leaving rows behind makes
    later runs see another run's jobs, and asserting only on ids sidesteps the queries
    whose whole job is to return *everything* live.
    """
    yield
    async with session_factory() as db, db.begin():
        await db.execute(text("ALTER TABLE job_events DISABLE TRIGGER job_events_append_only"))
        try:
            await db.execute(delete(JobRow).where(JobRow.external_ref.like(f"{REF}%")))
        finally:
            await db.execute(text("ALTER TABLE job_events ENABLE TRIGGER job_events_append_only"))


async def _fetch(session_factory: async_sessionmaker[AsyncSession], job_id: Any) -> JobRow | None:
    async with session_factory() as db:
        return await JobRepository(db).get(job_id)


async def _events(
    session_factory: async_sessionmaker[AsyncSession], job_id: Any
) -> list[JobEventRow]:
    async with session_factory() as db:
        return list(await JobRepository(db).events_for(job_id))


class TestAdmittedJobs:
    async def test_a_feasible_job_reaches_queued_with_a_bound(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The DoD's positive path.

        `latest_safe_start` must be set *at admission*, not left for the guard's first
        pass — a QUEUED row with a null bound does not match the guard's query, so the
        job would be invisible to the component that guarantees its deadline.
        """
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR), now=now)

        assert result.accepted
        row = await _fetch(session_factory, result.job_id)
        assert row is not None
        assert row.state is JobState.QUEUED
        assert row.latest_safe_start is not None
        assert row.rejection_reason is None

    async def test_the_bound_is_deadline_minus_duration_minus_margin(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        # No forecast, so the margin is MAX_MARGIN = 4h. A 1h job due in 10h therefore
        # has a bound at now + 10h - 1h - 4h = now + 5h.
        now = datetime(2026, 7, 1, 12, tzinfo=UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR, duration_est_s=3600), now=now)

        row = await _fetch(session_factory, result.job_id)
        assert row is not None
        assert row.latest_safe_start == now + 5 * HOUR

    async def test_the_audit_trail_records_the_margin_that_was_applied(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The margin is a reported thesis parameter, so it has to be recoverable later.

        A results table stating "a 4h margin was used" is checkable against these rows;
        without them it is an assertion about code that has since changed.
        """
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR), now=now)

        events = await _events(session_factory, result.job_id)
        assert [e.to_state for e in events] == [JobState.QUEUED]
        assert events[0].detail["margin_s"] == 4 * 3600
        assert events[0].from_state is JobState.SUBMITTED

    async def test_a_job_appears_in_the_live_queue(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR), now=now)

        async with session_factory() as db:
            live = await JobRepository(db).live_jobs()

        assert result.job_id in {row.id for row in live}

    async def test_an_admitted_job_is_not_overdue(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The invariant T3.6 and T3.9 assert on, checked at the moment it is created.

        Admission is the one place that can breach it without any component
        misbehaving — by admitting a job whose bound has already passed.
        """
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR), now=now)

        async with session_factory() as db:
            overdue = await JobRepository(db).overdue_live_jobs(now)

        # Scoped to this job rather than asserting the table is empty: a global assertion
        # would pass or fail on what other tests left behind, which is how a real bug
        # hides behind an unrelated one.
        assert result.job_id not in {row.id for row in overdue}


class TestRejectedJobs:
    @pytest.mark.parametrize(
        ("kwargs", "reason"),
        [
            pytest.param(
                {"deadline_offset": -HOUR, "duration_est_s": 600},
                RejectionReason.DEADLINE_IN_PAST,
                id="deadline-in-past",
            ),
            pytest.param(
                {"deadline_offset": HOUR, "duration_est_s": 7200},
                RejectionReason.CANNOT_FINISH_IN_TIME,
                id="cannot-finish",
            ),
            pytest.param(
                {"deadline_offset": 10 * HOUR, "duration_est_s": 600, "cpu_cores": 128},
                RejectionReason.EXCEEDS_CLUSTER_CAPACITY,
                id="too-large",
            ),
        ],
    )
    async def test_each_rejection_path_persists_its_reason(
        self,
        service: SubmissionService,
        session_factory: async_sessionmaker[AsyncSession],
        kwargs: dict[str, Any],
        reason: RejectionReason,
    ):
        """The DoD: every rejection path, with the reason surfaced.

        Persisted rather than only logged, because "zero deadline violations" is only
        meaningful beside the number of submissions refused — a system can always reach
        zero by rejecting everything, and the two figures have to come from one place.
        """
        now = datetime.now(UTC)
        offset = kwargs.pop("deadline_offset")
        result = await service.submit(spec(deadline=now + offset, **kwargs), now=now)

        assert not result.accepted
        assert result.decision.reason is reason

        row = await _fetch(session_factory, result.job_id)
        assert row is not None
        assert row.state is JobState.REJECTED
        assert row.rejection_reason == reason.value

    async def test_a_past_deadline_rejection_can_be_stored_at_all(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """Regression guard on migration `d5a9c31e8f42`.

        `ck_jobs_deadline_after_submit` originally required `deadline > submitted_at` for
        every row, which made the first admission check's own outcome unstorable. If the
        constraint is ever restored without the REJECTED exemption, this test fails with
        an IntegrityError rather than the rejection silently disappearing.
        """
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now - 5 * HOUR, duration_est_s=600), now=now)

        row = await _fetch(session_factory, result.job_id)
        assert row is not None
        assert row.deadline < row.submitted_at

    async def test_a_rejected_job_never_enters_the_live_queue(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The property the whole module exists for.

        A rejected job in LIVE_STATES would be counted by the guard, and when the clock
        passed its impossible deadline it would register as a violation caused by
        admission rather than by scheduling.
        """
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + HOUR, duration_est_s=7200), now=now)

        async with session_factory() as db:
            live = await JobRepository(db).live_jobs()
            overdue = await JobRepository(db).overdue_live_jobs(now + 100 * HOUR)

        assert result.job_id not in {row.id for row in live}
        assert result.job_id not in {row.id for row in overdue}

    async def test_the_rejection_is_in_the_audit_trail(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + HOUR, duration_est_s=7200), now=now)

        events = await _events(session_factory, result.job_id)
        assert [e.to_state for e in events] == [JobState.REJECTED]
        assert events[0].detail["detail_text"]

    async def test_a_rejected_job_has_no_latest_safe_start(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + HOUR, duration_est_s=7200), now=now)

        row = await _fetch(session_factory, result.job_id)
        assert row is not None
        assert row.latest_safe_start is None


class TestHttpContract:
    """Driven through an ASGI transport, for the reason `test_forecast_service` documents:
    Starlette's sync `TestClient` runs its own event loop and the asyncpg pool then
    reports connections "attached to a different loop"."""

    @staticmethod
    def _app(service: SubmissionService) -> FastAPI:
        app = FastAPI()
        app.include_router(jobs_router.router)
        jobs_router.set_service(service)
        return app

    async def _post(self, service: SubmissionService, body: dict[str, Any]) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app(service))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/v1/jobs", json=body)

    def _body(self, **overrides: Any) -> dict[str, Any]:
        base = {
            "deadline": (datetime.now(UTC) + 10 * HOUR).isoformat(),
            "duration_est_s": 3600,
            "cpu_cores": 4,
            "mem_gb": 16,
            "external_ref": REF,
        }
        return {**base, **overrides}

    async def test_a_feasible_job_returns_202_with_its_bound(self, service: SubmissionService):
        response = await self._post(service, self._body())

        assert response.status_code == 202
        payload = response.json()
        assert payload["state"] == "QUEUED"
        assert payload["latest_safe_start"] is not None
        assert payload["margin_s"] == 4 * 3600

    async def test_an_impossible_job_returns_422_problem_json(self, service: SubmissionService):
        """A rejection must be distinguishable by status code, not by reading a payload.

        A 200 carrying a sad message would be handled as success by every client that
        checks the status and by most that do not.
        """
        response = await self._post(
            service,
            self._body(duration_est_s=7200, deadline=(datetime.now(UTC) + HOUR).isoformat()),
        )

        assert response.status_code == 422
        assert response.headers["content-type"].startswith("application/problem+json")
        problem = response.json()
        assert problem["type"] == "https://cas.io/problems/infeasible-job"
        assert problem["context"]["reason"] == RejectionReason.CANNOT_FINISH_IN_TIME.value

    async def test_the_problem_body_names_the_job_id(self, service: SubmissionService):
        # So a caller can find the rejection in the audit trail without guessing.
        response = await self._post(service, self._body(cpu_cores=128, duration_est_s=600))

        assert response.status_code == 422
        assert response.json()["context"]["job_id"]

    async def test_a_naive_deadline_is_a_422_not_a_500(self, service: SubmissionService):
        """An offsetless timestamp is ambiguous by hours, which here is the difference
        between a met and a missed deadline. It is a client error, and must read as one."""
        response = await self._post(service, self._body(deadline="2026-07-01T12:00:00"))

        assert response.status_code == 422

    async def test_an_unknown_field_is_refused(self, service: SubmissionService):
        # `extra="forbid"`: a typo'd field name silently ignored is how a caller ends up
        # believing it set a deadline it never set.
        response = await self._post(service, self._body(deadlien="typo"))

        assert response.status_code == 422

    async def test_a_zero_duration_is_refused(self, service: SubmissionService):
        response = await self._post(service, self._body(duration_est_s=0))

        assert response.status_code == 422


class TestRepositoryQueries:
    async def test_overdue_live_jobs_finds_a_job_whose_bound_has_passed(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The P0 detector, checked positively so its silence elsewhere means something.

        A 1h job due in 90 minutes gets a 4h margin, so its bound is already ~3.5h in the
        past — legitimately admitted, and exactly what the guard must dispatch at once.
        """
        now = datetime.now(UTC)
        result = await service.submit(
            spec(deadline=now + timedelta(minutes=90), duration_est_s=3600), now=now
        )

        async with session_factory() as db:
            overdue = await JobRepository(db).overdue_live_jobs(now)

        assert result.job_id in {row.id for row in overdue}

    async def test_live_jobs_are_ordered_by_urgency(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        """The order the guard acts in, and the order its index supports."""
        now = datetime.now(UTC)
        later = await service.submit(spec(deadline=now + 20 * HOUR, ref=f"{REF}-later"), now=now)
        sooner = await service.submit(spec(deadline=now + 10 * HOUR, ref=f"{REF}-sooner"), now=now)

        async with session_factory() as db:
            live = await JobRepository(db).live_jobs()

        ordered = [row.id for row in live if row.id in {later.job_id, sooner.job_id}]
        assert ordered == [sooner.job_id, later.job_id]

    async def test_events_for_returns_the_trail_oldest_first(
        self, service: SubmissionService, session_factory: async_sessionmaker[AsyncSession]
    ):
        now = datetime.now(UTC)
        result = await service.submit(spec(deadline=now + 10 * HOUR), now=now)

        async with session_factory() as db:
            events = await JobRepository(db).events_for(result.job_id)
            stored = await db.execute(
                select(JobEventRow.id).where(JobEventRow.job_id == result.job_id)
            )

        assert [e.id for e in events] == sorted(stored.scalars().all())
