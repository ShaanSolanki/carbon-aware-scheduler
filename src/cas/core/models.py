"""Domain models (T0.5).

Pydantic v2 at every boundary (CONVENTIONS §2). These are the objects the rest of
the system reasons about; the SQLAlchemy rows in `core.tables` are a separate set
of classes, converted explicitly in `core.mappers`. Nothing here knows about a
database.

`Job.transition_to` deliberately does **not** write to the database. It mutates
the job and *returns* the `JobEvent` that must be persisted, also recording it on
`Job.events`. Two reasons:

* the state machine stays testable with no database at all, which is what lets the
  T0.5 property test run thousands of random transition sequences in milliseconds;
* it makes "every accepted transition produced exactly one event" a checkable
  property of the object rather than a hope about call sites.

A repository flushes `Job.events` in the same transaction as the state change, so
the audit trail cannot drift from the state (CONVENTIONS §7).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated, Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cas.core.errors import IllegalTransitionError
from cas.core.states import ALLOWED_TRANSITIONS, JobState, is_allowed
from cas.core.timeutil import assert_aware, utcnow

# Timestamps are validated, not coerced: a naive datetime reaching a model is a
# bug in the caller, and silently assuming UTC is how an off-by-hours error ends
# up in an emissions figure (ARCHITECTURE §4).
UtcDatetime = Annotated[datetime, Field()]

Intensity = Annotated[float, Field(ge=0, description="gCO2eq per kWh")]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @field_validator("*", mode="after")
    @classmethod
    def _reject_naive_datetimes(cls, value: Any) -> Any:  # noqa: ANN401 — validates every field
        if isinstance(value, datetime):
            return assert_aware(value)
        return value


# ---------------------------------------------------------------------------
# M1 — observations
# ---------------------------------------------------------------------------


class IntensityObservation(_Base):
    """A measured (or modelled) grid carbon intensity for one settlement period."""

    region: str
    ts: UtcDatetime
    intensity_gco2_kwh: Intensity
    source: str
    #: True when the value is modelled rather than reported — a seasonal fallback,
    #: or a period the operator has not finalised (ARCHITECTURE §11).
    is_estimated: bool = False


class IntensityForecast(_Base):
    """A predicted intensity for a future period, with an uncertainty band.

    `ts_issued` is not decoration: the whole official-forecast baseline in T2.2 is
    only leakage-free because it is recorded and respected.
    """

    region: str
    ts_issued: UtcDatetime
    ts_target: UtcDatetime
    intensity_gco2_kwh: Intensity
    q10: Intensity | None = None
    q90: Intensity | None = None
    source: str

    @model_validator(mode="after")
    def _band_is_ordered_and_brackets_the_point(self) -> IntensityForecast:
        if self.ts_target < self.ts_issued:
            raise ValueError("ts_target precedes ts_issued: a forecast cannot look backwards")
        if self.q10 is not None and self.q90 is not None:
            if self.q10 > self.q90:
                raise ValueError(f"q10 ({self.q10}) exceeds q90 ({self.q90})")
            if not self.q10 <= self.intensity_gco2_kwh <= self.q90:
                # The Safety Guard sizes its margin from this band. A point
                # forecast outside its own interval would corrupt that margin.
                raise ValueError(
                    f"point forecast {self.intensity_gco2_kwh} lies outside its own "
                    f"band [{self.q10}, {self.q90}]"
                )
        return self

    @property
    def horizon(self) -> timedelta:
        return self.ts_target - self.ts_issued

    @property
    def sigma(self) -> float | None:
        """Normal-equivalent sigma from the quantile spread (ARCHITECTURE §7).

        `(q90 - q10) / 2.563` because the 10th and 90th percentiles of a normal
        distribution sit +/-1.2816 sigma from the mean. Returns None when no band
        is available, so the guard falls back to its minimum margin rather than
        silently treating an unknown spread as zero.
        """
        if self.q10 is None or self.q90 is None:
            return None
        return (self.q90 - self.q10) / 2.563


class WeatherObservation(_Base):
    """Weather drivers for the forecast model. Measures are individually optional."""

    region: str
    ts: UtcDatetime
    wind_mps: Annotated[float, Field(ge=0)] | None = None
    solar_irradiance_wm2: Annotated[float, Field(ge=0)] | None = None
    temp_c: float | None = None
    source: str


# ---------------------------------------------------------------------------
# M3 — submission
# ---------------------------------------------------------------------------


class ResourceEstimate(_Base):
    """Allocated resources, from which energy is estimated (ARCHITECTURE §8)."""

    cpu_cores: Annotated[float, Field(gt=0)]
    mem_gb: Annotated[float, Field(gt=0)]


class JobSpec(_Base):
    """What a caller submits. Immutable once accepted."""

    deadline: UtcDatetime
    duration_est_s: Annotated[int, Field(gt=0)]
    resources: ResourceEstimate
    region_pref: str | None = None
    region_flexible: bool = False
    #: Caller-supplied when known; otherwise derived from resources and runtime.
    energy_estimate_kwh: Annotated[float, Field(gt=0)] | None = None
    #: Upstream identifier, e.g. a Kubernetes namespace/name (M6).
    external_ref: str | None = None

    @property
    def duration(self) -> timedelta:
        return timedelta(seconds=self.duration_est_s)

    def is_feasible_at(self, now: datetime) -> bool:
        """Whether the job could still finish by its deadline if started now.

        Admission rejects a job for which this is false rather than queueing
        something that cannot succeed (ARCHITECTURE §5).
        """
        return assert_aware(now, name="now") + self.duration <= self.deadline


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


class JobEvent(_Base):
    """One entry in the append-only audit trail (D-011).

    `detail` carries the *reason* for a decision — chosen slot, predicted
    intensity, alternatives considered, margin applied (CONVENTIONS §6). This is
    thesis evidence, so it is a deliverable, not debug output.
    """

    job_id: UUID
    ts: UtcDatetime
    event: str
    from_state: JobState | None = None
    to_state: JobState | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# The job itself
# ---------------------------------------------------------------------------


class Job(_Base):
    """A job under the scheduler's control."""

    id: UUID = Field(default_factory=uuid4)
    spec: JobSpec
    submitted_at: UtcDatetime
    state: JobState = JobState.SUBMITTED

    #: deadline - duration - margin. Written by the Safety Guard; None only
    #: between submission and the guard's first pass.
    latest_safe_start: UtcDatetime | None = None
    assigned_slot: UtcDatetime | None = None
    assigned_region: str | None = None
    dispatched_at: UtcDatetime | None = None
    completed_at: UtcDatetime | None = None
    rejection_reason: str | None = None

    #: Events produced by transitions on this instance, awaiting persistence.
    events: list[JobEvent] = Field(default_factory=list)

    @property
    def deadline(self) -> datetime:
        return self.spec.deadline

    @property
    def duration(self) -> timedelta:
        return self.spec.duration

    @property
    def resources(self) -> ResourceEstimate:
        return self.spec.resources

    @property
    def is_live(self) -> bool:
        """Still the scheduler's — and therefore the Safety Guard's — responsibility."""
        return self.state in {JobState.QUEUED, JobState.SCHEDULED}

    def transition_to(
        self,
        new_state: JobState,
        *,
        reason: str | None = None,
        at: datetime | None = None,
        **detail: Any,  # noqa: ANN401 — arbitrary structured decision context
    ) -> JobEvent:
        """Move to `new_state`, recording exactly one event.

        Raises `IllegalTransitionError` for any edge not in `ALLOWED_TRANSITIONS`,
        leaving the job untouched — a rejected transition must not half-apply.
        """
        if not is_allowed(self.state, new_state):
            allowed = sorted(s.value for s in ALLOWED_TRANSITIONS[self.state])
            raise IllegalTransitionError(
                f"cannot move job from {self.state.value} to {new_state.value}",
                job_id=str(self.id),
                from_state=self.state.value,
                to_state=new_state.value,
                allowed=allowed,
            )

        ts = assert_aware(at, name="at") if at is not None else utcnow()
        payload: dict[str, Any] = dict(detail)
        if reason is not None:
            payload["reason"] = reason

        event = JobEvent(
            job_id=self.id,
            ts=ts,
            event=new_state.value,
            from_state=self.state,
            to_state=new_state,
            detail=payload,
        )

        previous = self.state
        self.state = new_state
        self._stamp(new_state, ts, reason)
        self.events.append(event)

        # Defensive, not decorative: validate_assignment could in principle be
        # disabled, and a silently-unapplied transition would corrupt the audit
        # trail rather than fail loudly.
        if self.state is previous and previous is not new_state:
            raise IllegalTransitionError(
                "state assignment did not take effect",
                job_id=str(self.id),
                from_state=previous.value,
                to_state=new_state.value,
            )
        return event

    def _stamp(self, new_state: JobState, ts: datetime, reason: str | None) -> None:
        """Keep the denormalised timestamps consistent with the state."""
        if new_state is JobState.DISPATCHED:
            self.dispatched_at = ts
        elif new_state is JobState.COMPLETED:
            self.completed_at = ts
        elif new_state is JobState.REJECTED and reason is not None:
            self.rejection_reason = reason
        elif new_state is JobState.QUEUED:
            # Returning to the queue invalidates any previous plan; leaving a
            # stale slot behind would make the next solve reason about a window
            # it no longer holds.
            self.assigned_slot = None
            self.assigned_region = None


# ---------------------------------------------------------------------------
# M4 — solver output
# ---------------------------------------------------------------------------


class ScheduleDecision(_Base):
    """One job's placement in a solver plan. Not persisted directly.

    Carries the alternatives considered so that the decision log can explain
    *why* a slot was chosen, which the thesis needs and a bare assignment cannot
    provide.
    """

    job_id: UUID
    slot_start: UtcDatetime
    region: str
    predicted_intensity_gco2_kwh: Intensity
    energy_kwh: Annotated[float, Field(ge=0)]
    #: Slot start -> predicted intensity for the feasible windows not chosen.
    alternatives: dict[datetime, float] = Field(default_factory=dict)
    forced: bool = False

    @property
    def predicted_gco2(self) -> float:
        return self.energy_kwh * self.predicted_intensity_gco2_kwh


# ---------------------------------------------------------------------------
# M8 — attribution
# ---------------------------------------------------------------------------


class AttributionRecord(_Base):
    """What deferring one job actually achieved (ARCHITECTURE §8).

    `counterfactual_gco2` is integrated with **observed** intensity over the
    interval the job would have occupied had it run immediately — never forecast
    intensity, which would make the saving unfalsifiable.
    """

    job_id: UUID
    region: str
    energy_kwh: Annotated[float, Field(ge=0)]
    actual_gco2: Annotated[float, Field(ge=0)]
    counterfactual_gco2: Annotated[float, Field(ge=0)]
    avoided_gco2: float
    slack_consumed_h: Annotated[float, Field(ge=0)]
    actual_start: UtcDatetime
    baseline_start: UtcDatetime
    runtime_s: Annotated[int, Field(gt=0)]
    computed_at: UtcDatetime

    @model_validator(mode="after")
    def _avoided_is_the_difference(self) -> AttributionRecord:
        expected = self.counterfactual_gco2 - self.actual_gco2
        # Tolerance covers float accumulation only. A real mismatch means the
        # counterfactual and the actual were computed over inconsistent
        # intervals, which would silently misreport the headline number.
        if abs(self.avoided_gco2 - expected) > 1e-6:
            raise ValueError(
                f"avoided_gco2 ({self.avoided_gco2}) does not equal "
                f"counterfactual - actual ({expected})"
            )
        return self

    @property
    def saving_ratio(self) -> float:
        """Fraction of the counterfactual emissions avoided.

        More robust than the absolute gCO2 figures, because the identical energy
        model is applied to both arms — this is the honest defence of the
        headline number.
        """
        if self.counterfactual_gco2 == 0:
            return 0.0
        return self.avoided_gco2 / self.counterfactual_gco2
