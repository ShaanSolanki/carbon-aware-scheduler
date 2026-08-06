"""Job submission (T3.2, ARCHITECTURE §5).

Ties together the three pieces admission needs and nothing else: the forecast lookup that
sizes the safety margin, the pure ordered checks in `cas.schedule.admission`, and the
single transaction that writes the job with its audit trail.

**Rejection is loud and early.** A rejected job is persisted as `REJECTED` with its
reason, counted, and logged at WARNING — it never reaches `QUEUED`, so it can never
appear in the violation metric. That ordering is the whole reason this module exists
before the solver does: the zero-violation claim is only worth anything if the queue
contains exclusively jobs the system could actually finish.

**A forecast failure widens the margin; it never blocks a submission.** The forecast is
an optimisation input, not a correctness input — the deadline guarantee belongs to the
Safety Guard, which does not consult a model at all (ARCHITECTURE §7). Refusing work
because a model would not load would convert a degraded forecast into an outage, and
admitting work with a *narrow* margin because we could not measure uncertainty would be
worse still. So an unreachable forecast yields `MAX_MARGIN` and the submission proceeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.logging import get_logger
from cas.core.metrics import JOB_ADMISSIONS, JOB_MARGIN
from cas.core.models import Job, JobSpec
from cas.core.settings import GuardSettings, SchedulerSettings
from cas.core.states import JobState
from cas.core.timeutil import ensure_utc, utcnow
from cas.forecast.service import ForecastService
from cas.schedule.admission import AdmissionDecision, evaluate_admission
from cas.schedule.margin import forecast_sigma, max_margin, safety_margin
from cas.schedule.repository import JobRepository

log = get_logger(__name__)

#: Horizon requested when sizing a margin. The margin depends on how uncertain the
#: forecast is around the job's deadline, and a job may be deadlined up to the model's
#: full range away.
MARGIN_HORIZON_H = 48


@dataclass(frozen=True)
class SubmissionResult:
    """What the caller gets back — the decision, made inspectable."""

    job_id: UUID
    state: JobState
    decision: AdmissionDecision

    @property
    def accepted(self) -> bool:
        return self.state is JobState.QUEUED


class SubmissionService:
    """Admits or rejects jobs, and persists either outcome with its audit trail."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        scheduler: SchedulerSettings,
        guard: GuardSettings,
        forecast: ForecastService | None = None,
        region: str = "UK",
    ) -> None:
        self._session_factory = session_factory
        self._scheduler = scheduler
        self._guard = guard
        self._forecast = forecast
        self._region = region

    async def submit(self, spec: JobSpec, *, now: datetime | None = None) -> SubmissionResult:
        """Run admission and persist the result. Never raises on a rejection.

        A rejection is an ordinary, expected outcome — the caller asked for something
        impossible — so it is returned as data. Raising would make the two paths
        asymmetric for no gain, and the router renders the rejection as RFC7807 either
        way.
        """
        moment = ensure_utc(now, name="now") if now is not None else utcnow()

        margin = await self._margin_for(spec, now=moment)
        decision = evaluate_admission(spec, now=moment, margin=margin, scheduler=self._scheduler)

        job = Job(spec=spec, submitted_at=moment)
        if decision.admitted:
            self._accept(job, decision, at=moment)
        else:
            self._reject(job, decision, at=moment)

        async with session_scope(self._session_factory) as session:
            await JobRepository(session).insert(job)

        return SubmissionResult(job_id=job.id, state=job.state, decision=decision)

    def _accept(self, job: Job, decision: AdmissionDecision, *, at: datetime) -> None:
        """SUBMITTED -> QUEUED, with the margin recorded in the audit row.

        `latest_safe_start` is set *before* the transition so that the job is never
        persisted in a live state without the bound the Safety Guard needs. A QUEUED job
        with a null bound is invisible to the guard's query, which is precisely the shape
        of a silently missed deadline.
        """
        job.latest_safe_start = decision.latest_safe_start
        margin = decision.margin or timedelta(0)
        job.transition_to(
            JobState.QUEUED,
            reason="admitted",
            at=at,
            margin_s=int(margin.total_seconds()),
            latest_safe_start=(
                None
                if decision.latest_safe_start is None
                else decision.latest_safe_start.isoformat()
            ),
            deadline=job.spec.deadline.isoformat(),
            duration_est_s=job.spec.duration_est_s,
            detail_text=decision.detail,
        )
        JOB_ADMISSIONS.labels(outcome="admitted", reason="none").inc()
        JOB_MARGIN.observe(margin.total_seconds())
        log.info(
            "submission.admitted",
            job_id=str(job.id),
            deadline=job.spec.deadline.isoformat(),
            margin_s=int(margin.total_seconds()),
            latest_safe_start=(
                None
                if decision.latest_safe_start is None
                else decision.latest_safe_start.isoformat()
            ),
        )

    def _reject(self, job: Job, decision: AdmissionDecision, *, at: datetime) -> None:
        """SUBMITTED -> REJECTED. Logged at WARNING, because it is not routine.

        The row is kept. A rejection is evidence — the thesis needs to be able to say how
        many submissions were refused and why, and a claim of zero violations reads very
        differently next to a large pile of silent rejections.
        """
        reason = decision.reason.value if decision.reason else "unknown"
        job.rejection_reason = reason
        job.transition_to(
            JobState.REJECTED,
            reason=reason,
            at=at,
            deadline=job.spec.deadline.isoformat(),
            duration_est_s=job.spec.duration_est_s,
            cpu_cores=job.spec.resources.cpu_cores,
            mem_gb=job.spec.resources.mem_gb,
            detail_text=decision.detail,
        )
        JOB_ADMISSIONS.labels(outcome="rejected", reason=reason).inc()
        log.warning(
            "submission.rejected",
            job_id=str(job.id),
            reason=reason,
            detail=decision.detail,
        )

    async def _margin_for(self, spec: JobSpec, *, now: datetime) -> timedelta:
        """The safety margin for this job, from forecast uncertainty near its deadline.

        Every failure path here returns `MAX_MARGIN`, deliberately: not knowing how
        uncertain the forecast is has to cost the job slack, never buy it any. The
        exception handling is broad for the same reason — whatever went wrong, the
        conservative answer is the same one, and a submission must not fail because a
        model file was missing.
        """
        if self._forecast is None:
            return max_margin(self._guard)

        region = spec.region_pref or self._region
        try:
            response = await self._forecast.forecast(region, horizon_h=MARGIN_HORIZON_H, now=now)
        except Exception as exc:
            log.warning(
                "submission.forecast_unavailable",
                region=region,
                error=str(exc),
                action="applying MAX_MARGIN",
            )
            return max_margin(self._guard)

        point = _point_near(response.points, spec.deadline)
        if point is None:
            log.warning(
                "submission.forecast_has_no_point_near_deadline",
                region=region,
                deadline=spec.deadline.isoformat(),
                action="applying MAX_MARGIN",
            )
            return max_margin(self._guard)

        q10, q50, q90 = point
        if q10 is None or q90 is None:
            # An uncalibrated model returns a point forecast with no interval. There is
            # no uncertainty measurement to scale, so the margin cannot be narrowed.
            log.warning(
                "submission.forecast_uncalibrated",
                region=region,
                action="applying MAX_MARGIN",
            )
            return max_margin(self._guard)

        if not _usable_interval(q10, q50, q90):
            # Non-finite, negative or inverted quantiles are a broken model, not a
            # forecast. Checked here rather than left to `forecast_sigma` to raise,
            # because that exception would reject a perfectly admissible job over a model
            # fault — and every failure on this path already has the same conservative
            # answer. Found by T3.9's corrupted-forecast case.
            log.warning(
                "submission.forecast_unusable",
                region=region,
                q10=q10,
                q50=q50,
                q90=q90,
                action="applying MAX_MARGIN",
            )
            return max_margin(self._guard)

        return safety_margin(sigma=forecast_sigma(q10=q10, q90=q90), level=q50, guard=self._guard)


def _usable_interval(q10: float, q50: float, q90: float) -> bool:
    """Whether a quantile triple can size a margin at all."""
    return (
        all(math.isfinite(value) for value in (q10, q50, q90))
        and all(value >= 0 for value in (q10, q50, q90))
        and q10 <= q90
    )


def _point_near(
    points: list[dict[str, object]], deadline: datetime
) -> tuple[float | None, float, float | None] | None:
    """The forecast point closest to `deadline`, as `(q10, q50, q90)`.

    Closest rather than "the one covering it": a deadline can sit beyond the model's
    horizon, and the nearest available uncertainty is a better estimate than none. It is
    still an approximation, and the log line above says so when there is nothing at all.
    """
    best: tuple[float, dict[str, object]] | None = None
    for point in points:
        raw_ts = point.get("ts")
        if not isinstance(raw_ts, str):
            continue
        try:
            ts = datetime.fromisoformat(raw_ts)
        except ValueError:
            continue
        distance = abs((ts - deadline).total_seconds())
        if best is None or distance < best[0]:
            best = (distance, point)

    if best is None:
        return None

    point = best[1]
    q50 = point.get("q50")
    if not isinstance(q50, int | float):
        return None
    q10 = point.get("q10")
    q90 = point.get("q90")
    return (
        float(q10) if isinstance(q10, int | float) else None,
        float(q50),
        float(q90) if isinstance(q90, int | float) else None,
    )
