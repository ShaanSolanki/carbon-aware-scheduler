"""Admission webhook and annotation parsing (T4.2).

The DoD is four cases: an annotated Job is suspended and registered, an un-annotated Job is
untouched, a malformed annotation admits with a warning, and a dead webhook still lets Jobs
create. The last one is a property of `failurePolicy: Ignore` in the chart (T4.4), but the
in-process half of it — *this endpoint never rejects* — is asserted here exhaustively,
because it is the property that decides whether this system is safe to install.
"""

import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from cas.k8s import webhook
from cas.k8s.annotations import (
    DEADLINE,
    DEFAULT_DURATION_S,
    JOB_ID,
    MIN_CPU_CORES,
    JobRequest,
    parse_cpu,
    parse_deadline,
    parse_job,
    parse_memory,
    pod_resources,
)

NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)


def job_manifest(
    *, annotations: dict[str, str] | None = None, containers: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "nightly", "namespace": "batch", "annotations": annotations or {}},
        "spec": {
            "template": {
                "spec": {
                    "containers": containers
                    or [{"name": "main", "resources": {"requests": {"cpu": "2", "memory": "4Gi"}}}]
                }
            }
        },
    }


def review(manifest: dict[str, Any], *, uid: str = "abc-123") -> dict[str, Any]:
    return {
        "apiVersion": "admission.k8s.io/v1",
        "kind": "AdmissionReview",
        "request": {"uid": uid, "namespace": "batch", "operation": "CREATE", "object": manifest},
    }


class TestDeadlineParsing:
    @pytest.mark.parametrize(
        ("raw", "expected_hours"),
        [("9h", 9), ("90m", 1.5), ("30s", 30 / 3600), ("1h30m", 1.5), ("2d", 48)],
    )
    def test_durations_are_accepted(self, raw: str, expected_hours: float):
        """Kubernetes users write durations everywhere else, so accepting only an absolute
        timestamp would be the surprising choice."""
        assert parse_deadline(raw, now=NOW) == NOW + timedelta(hours=expected_hours)

    def test_an_rfc3339_instant_is_accepted(self):
        assert parse_deadline("2026-07-02T06:00:00Z", now=NOW) == datetime(
            2026, 7, 2, 6, tzinfo=UTC
        )

    def test_a_timestamp_without_an_offset_is_refused(self):
        """Ambiguous by hours, which here is the difference between meeting and missing a
        deadline. Guessing UTC is not an option (ARCHITECTURE §4)."""
        assert parse_deadline("2026-07-02T06:00:00", now=NOW) is None

    @pytest.mark.parametrize("raw", ["", "   ", "soon", "9 hours", "-5h", "9x", "1.5h"])
    def test_nonsense_is_refused_rather_than_guessed(self, raw: str):
        assert parse_deadline(raw, now=NOW) is None

    def test_a_duration_resolves_against_admission_time(self):
        """Not against first-schedule time.

        Resolving later would silently extend every deadline by however long the scheduler
        took to notice the Job — the user asked for "9 hours from now", and now is now.
        """
        early = parse_deadline("9h", now=NOW)
        late = parse_deadline("9h", now=NOW + timedelta(hours=1))

        assert late == early + timedelta(hours=1)


class TestResourceExtraction:
    def test_containers_add_up(self):
        # They run concurrently, so the pod needs the sum.
        cpu, mem = pod_resources(
            {
                "containers": [
                    {"resources": {"requests": {"cpu": "1", "memory": "2Gi"}}},
                    {"resources": {"requests": {"cpu": "500m", "memory": "1Gi"}}},
                ]
            }
        )

        assert cpu == pytest.approx(1.5)
        assert mem == pytest.approx(3.0)

    def test_init_containers_take_the_maximum_not_the_sum(self):
        """Kubernetes' own rule, and not a detail.

        Init containers run one at a time. Summing them over-reserves for every Job that
        has one, and an over-reserved job is harder to place — so it lands in a worse slot
        and the carbon result quietly degrades.
        """
        cpu, _ = pod_resources(
            {
                "containers": [{"resources": {"requests": {"cpu": "1"}}}],
                "initContainers": [
                    {"resources": {"requests": {"cpu": "4"}}},
                    {"resources": {"requests": {"cpu": "3"}}},
                ],
            }
        )

        # max(sum(containers)=1, max(init)=4) = 4, not 1+4+3.
        assert cpu == pytest.approx(4.0)

    def test_limits_are_used_when_requests_are_absent(self):
        # Kubernetes defaults a missing request to the limit, so this matches what the
        # cluster will actually reserve.
        cpu, mem = pod_resources(
            {"containers": [{"resources": {"limits": {"cpu": "2", "memory": "8Gi"}}}]}
        )

        assert cpu == pytest.approx(2.0)
        assert mem == pytest.approx(8.0)

    def test_a_pod_with_no_requests_gets_a_non_zero_floor(self):
        """Legal in Kubernetes, and dangerous here.

        Treating it as needing nothing would let the solver pack unlimited copies into one
        slot, and the capacity constraint would be meaningless for exactly the Jobs least
        likely to have been sized.
        """
        cpu, mem = pod_resources({"containers": [{"name": "main"}]})

        assert cpu == MIN_CPU_CORES
        assert mem > 0

    @pytest.mark.parametrize(
        ("raw", "cores"), [("1", 1.0), ("500m", 0.5), ("2500m", 2.5), ("0", 0.0)]
    )
    def test_cpu_quantities(self, raw: str, cores: float):
        assert parse_cpu(raw) == pytest.approx(cores)

    def test_binary_and_decimal_memory_suffixes_differ(self):
        """`Gi` and `G` are not the same unit and differ by about 7%.

        Both appear in real manifests. Treating them alike would misreport memory on every
        Job written the less common way.
        """
        assert parse_memory("1Gi") == pytest.approx(1.0)
        assert parse_memory("1G") == pytest.approx(1e9 / 1024**3)
        assert parse_memory("1Gi") != pytest.approx(parse_memory("1G"))

    @pytest.mark.parametrize("raw", ["banana", "1Zi", ""])
    def test_unparseable_quantities_are_none_not_zero(self, raw: str):
        # Zero would silently mean "needs nothing"; None lets the floor apply.
        assert parse_memory(raw) is None


class TestParseJob:
    def test_an_unannotated_job_is_not_ours(self):
        parsed, warnings = parse_job(job_manifest(), now=NOW)

        assert parsed is None
        assert warnings == []

    def test_an_annotated_job_is_parsed(self):
        parsed, warnings = parse_job(
            job_manifest(annotations={DEADLINE: "9h", "cas.io/duration-est-s": "1800"}), now=NOW
        )

        assert parsed is not None
        assert parsed.deadline == NOW + timedelta(hours=9)
        assert parsed.duration_est_s == 1800
        assert parsed.cpu_cores == pytest.approx(2.0)
        assert parsed.mem_gb == pytest.approx(4.0)
        assert parsed.external_ref == "batch/nightly"
        assert warnings == []

    def test_a_malformed_deadline_yields_a_warning_and_no_request(self):
        parsed, warnings = parse_job(job_manifest(annotations={DEADLINE: "tomorrow"}), now=NOW)

        assert parsed is None
        assert len(warnings) == 1
        assert "run immediately" in warnings[0]

    def test_a_past_deadline_yields_a_warning_and_no_request(self):
        # Admission would reject it anyway (T3.2); saying so at the door is more useful.
        parsed, warnings = parse_job(
            job_manifest(annotations={DEADLINE: "2020-01-01T00:00:00Z"}), now=NOW
        )

        assert parsed is None
        assert "not in the future" in warnings[0]

    def test_a_missing_duration_falls_back_and_says_so(self):
        """Kubernetes never states how long a Job will take.

        `activeDeadlineSeconds` is the only runtime bound a user ever writes, so it is the
        honest fallback; the default is labelled as an assumption in the warning.
        """
        parsed, warnings = parse_job(job_manifest(annotations={DEADLINE: "9h"}), now=NOW)

        assert parsed is not None
        assert parsed.duration_est_s == DEFAULT_DURATION_S
        assert any("assuming" in w for w in warnings)

    def test_active_deadline_seconds_is_preferred_over_the_default(self):
        manifest = job_manifest(annotations={DEADLINE: "9h"})
        manifest["spec"]["activeDeadlineSeconds"] = 600

        parsed, warnings = parse_job(manifest, now=NOW)

        assert parsed is not None
        assert parsed.duration_est_s == 600
        assert any("activeDeadlineSeconds" in w for w in warnings)

    def test_a_non_boolean_flexible_flag_defaults_to_false(self):
        """The safe direction. `region_flexible` authorises moving someone's data across a
        border, so an unreadable value must never be read as consent."""
        parsed, warnings = parse_job(
            job_manifest(annotations={DEADLINE: "9h", "cas.io/region-flexible": "maybe"}),
            now=NOW,
        )

        assert parsed is not None
        assert parsed.region_flexible is False
        assert any("not a boolean" in w for w in warnings)

    def test_optional_numbers_are_ignored_when_unusable(self):
        parsed, _ = parse_job(
            job_manifest(
                annotations={
                    DEADLINE: "9h",
                    "cas.io/input-data-gb": "lots",
                    "cas.io/energy-kwh": "-3",
                }
            ),
            now=NOW,
        )

        assert parsed is not None
        assert parsed.input_data_gb == 0.0
        assert parsed.energy_estimate_kwh is None


class TestTheEndpoint:
    @staticmethod
    def _app() -> FastAPI:
        app = FastAPI()
        app.include_router(webhook.router)
        return app

    async def _post(self, body: Any) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/admission/jobs", json=body)

    @staticmethod
    def _patch_ops(payload: dict[str, Any]) -> list[dict[str, Any]]:
        raw = payload["response"]["patch"]
        return json.loads(base64.b64decode(raw))

    @pytest.fixture(autouse=True)
    def _register(self):
        calls: list[JobRequest] = []

        async def register(request: JobRequest) -> str | None:
            calls.append(request)
            return "job-uuid-1"

        webhook.set_register(register)
        yield calls
        webhook._state.register = None

    async def test_an_annotated_job_is_suspended_and_registered(self, _register: list[JobRequest]):
        """DoD case 1."""
        response = await self._post(review(job_manifest(annotations={DEADLINE: "9h"})))

        assert response.status_code == 200
        payload = response.json()
        assert payload["response"]["allowed"] is True
        ops = self._patch_ops(payload)
        assert {"op": "add", "path": "/spec/suspend", "value": True} in ops
        assert len(_register) == 1

    def test_the_job_id_pointer_escapes_the_slash(self):
        """RFC 6901: `/` inside a key is `~1`.

        Written literally, the path would address a nested object that does not exist and
        the API server would reject the patch — after the Job had already been admitted,
        leaving it unsuspended and unregistered. A silent half-failure.
        """
        assert JOB_ID == "cas.io/job-id"
        assert webhook._JOB_ID_POINTER == "/metadata/annotations/cas.io~1job-id"

    async def test_the_scheduler_id_is_written_back(self):
        response = await self._post(review(job_manifest(annotations={DEADLINE: "9h"})))

        ops = self._patch_ops(response.json())
        stamp = next(op for op in ops if op["path"].endswith("job-id"))
        assert stamp["value"] == "job-uuid-1"

    async def test_an_unannotated_job_is_admitted_with_no_patch(self, _register: list[JobRequest]):
        """DoD case 2. Zero patches, zero registration, zero warnings — invisible."""
        payload = (await self._post(review(job_manifest()))).json()

        assert payload["response"]["allowed"] is True
        assert "patch" not in payload["response"]
        assert "warnings" not in payload["response"]
        assert _register == []

    async def test_a_malformed_annotation_admits_with_a_warning(self, _register: list[JobRequest]):
        """DoD case 3, and the one that decides whether this is safe to install.

        Rejecting here would stop the user's Job being created at all — over a typo in an
        opt-in annotation.
        """
        payload = (
            await self._post(review(job_manifest(annotations={DEADLINE: "nine hours"})))
        ).json()

        assert payload["response"]["allowed"] is True
        assert "patch" not in payload["response"]
        assert payload["response"]["warnings"]
        assert _register == []

    async def test_the_uid_is_echoed(self):
        # The API server correlates the response by uid; without it the response is
        # discarded and the Job is admitted unpatched.
        payload = (await self._post(review(job_manifest(), uid="xyz-789"))).json()

        assert payload["response"]["uid"] == "xyz-789"

    async def test_a_registration_failure_admits_the_job_unsuspended(self):
        """Suspending a Job nothing is tracking would leave it sitting there forever.

        Running it immediately is worse for carbon and correct for everything else.
        """

        async def refuse(_: JobRequest) -> str | None:
            return None

        webhook.set_register(refuse)

        payload = (await self._post(review(job_manifest(annotations={DEADLINE: "9h"})))).json()

        assert payload["response"]["allowed"] is True
        assert "patch" not in payload["response"]
        assert any("run immediately" in w for w in payload["response"]["warnings"])

    async def test_an_exception_in_registration_still_admits(self):
        """The broadest except in the codebase, and deliberately so.

        Any bug anywhere in this path must cost a scheduling opportunity, never a Job
        creation.
        """

        async def explode(_: JobRequest) -> str | None:
            raise RuntimeError("scheduler on fire")

        webhook.set_register(explode)

        payload = (await self._post(review(job_manifest(annotations={DEADLINE: "9h"})))).json()

        assert payload["response"]["allowed"] is True
        assert "patch" not in payload["response"]

    async def test_an_unconfigured_webhook_still_admits(self):
        webhook._state.register = None

        payload = (await self._post(review(job_manifest(annotations={DEADLINE: "9h"})))).json()

        assert payload["response"]["allowed"] is True

    async def test_a_garbage_body_still_admits(self):
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/admission/jobs", content=b"not json", headers={"content-type": "application/json"}
            )

        assert response.status_code == 200
        assert response.json()["response"]["allowed"] is True

    async def test_an_empty_review_still_admits(self):
        payload = (await self._post({})).json()

        assert payload["response"]["allowed"] is True

    async def test_no_input_can_produce_a_rejection(self):
        """The property stated once, over every shape of bad input this endpoint can see.

        If any of these ever returns `allowed: false`, the system has become capable of
        blocking a cluster.
        """
        bodies: list[Any] = [
            {},
            {"request": {}},
            {"request": {"uid": "u", "object": None}},
            {"request": {"uid": "u", "object": {"metadata": None}}},
            {"request": {"uid": "u", "object": {"metadata": {"annotations": {DEADLINE: ""}}}}},
            review(job_manifest(annotations={DEADLINE: "9h"})),
            review(job_manifest(annotations={DEADLINE: "-1h"})),
            review(job_manifest(containers=[])),
        ]

        for body in bodies:
            payload = (await self._post(body)).json()
            assert payload["response"]["allowed"] is True, body

    async def test_health_reports_readiness_without_failing_the_probe(self):
        """200 even when unconfigured.

        A 503 would take the webhook out of its Service, and under `failurePolicy: Ignore`
        that means every Job silently stops being deferred — a worse outcome than a
        degraded flag on a dashboard.
        """
        webhook._state.register = None
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/healthz/webhook")

        assert response.status_code == 200
        assert response.json() == {"serving": True, "ready": False}
