"""CronJob annotation propagation (T4.6).

Kubernetes inherits only `spec.jobTemplate.metadata` onto the Jobs a CronJob creates. A
user who annotates the CronJob itself — the obvious thing to do — ends up with a CronJob
that looks scheduled and Jobs that are not. Closing that gap is the whole feature.

CronJobs are the highest-value case this project has. Nightly backups, scheduled test
suites and report builds are the most deferrable workloads that exist, and they are
exactly the ones nobody is watching at 3am.
"""

import base64
import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from cas.k8s import webhook
from cas.k8s.annotations import DEADLINE, PROPAGATED, cronjob_propagation
from cas.k8s.client import MANAGED_LABEL


def cronjob(
    *, annotations: dict[str, str] | None = None, template_metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "schedule": "0 2 * * *",
        "jobTemplate": {
            "spec": {
                "template": {
                    "spec": {
                        "containers": [{"name": "backup", "resources": {"requests": {"cpu": "1"}}}]
                    }
                }
            }
        },
    }
    if template_metadata is not None:
        spec["jobTemplate"]["metadata"] = template_metadata
    return {
        "apiVersion": "batch/v1",
        "kind": "CronJob",
        "metadata": {
            "name": "nightly-backup",
            "namespace": "ops",
            "annotations": annotations or {},
        },
        "spec": spec,
    }


def review(manifest: dict[str, Any], *, uid: str = "cron-1") -> dict[str, Any]:
    return {
        "apiVersion": "admission.k8s.io/v1",
        "kind": "AdmissionReview",
        "request": {"uid": uid, "namespace": "ops", "operation": "CREATE", "object": manifest},
    }


class TestPropagationRules:
    def test_an_unannotated_cronjob_propagates_nothing(self):
        propagate, warnings = cronjob_propagation(cronjob())

        assert propagate == {}
        assert warnings == []

    def test_every_carbon_annotation_is_carried_down(self):
        annotations = {
            DEADLINE: "6h",
            "cas.io/region": "UK",
            "cas.io/region-flexible": "true",
            "cas.io/input-data-gb": "2",
            "cas.io/energy-kwh": "0.5",
            "cas.io/duration-est-s": "900",
        }

        propagate, _ = cronjob_propagation(cronjob(annotations=annotations))

        assert propagate == annotations
        assert set(PROPAGATED) == set(annotations)

    def test_unrelated_annotations_are_left_alone(self):
        """Copying everything down would drag `kubectl.kubernetes.io/last-applied-...` and
        anything else the user or another controller put there onto every Job."""
        propagate, _ = cronjob_propagation(
            cronjob(
                annotations={
                    DEADLINE: "6h",
                    "team": "platform",
                    "argocd.argoproj.io/sync": "x",
                }
            )
        )

        assert propagate == {DEADLINE: "6h"}

    def test_an_absolute_deadline_on_a_recurring_schedule_warns(self):
        """Almost certainly a mistake.

        The first invocation might meet it; every later one is already past. The Job
        webhook refuses each of those individually so nothing breaks — but the user should
        hear it once, now, rather than discover it tomorrow.
        """
        propagate, warnings = cronjob_propagation(
            cronjob(annotations={DEADLINE: "2026-07-02T06:00:00Z"})
        )

        assert propagate  # still propagated: it is their call, not ours
        assert len(warnings) == 1
        assert "per-invocation" in warnings[0]

    def test_a_duration_does_not_warn(self):
        _, warnings = cronjob_propagation(cronjob(annotations={DEADLINE: "6h"}))

        assert warnings == []


class TestTheEndpoint:
    @staticmethod
    def _app() -> FastAPI:
        app = FastAPI()
        app.include_router(webhook.router)
        return app

    async def _post(self, body: Any) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/admission/cronjobs", json=body)

    @staticmethod
    def _ops(payload: dict[str, Any]) -> list[dict[str, Any]]:
        return json.loads(base64.b64decode(payload["response"]["patch"]))

    async def test_annotations_and_the_label_reach_the_job_template(self):
        """Without the label the Job webhook's objectSelector never sees the created Jobs,
        and the annotations sit there doing nothing."""
        response = await self._post(review(cronjob(annotations={DEADLINE: "6h"})))

        ops = self._ops(response.json())
        paths = {op["path"] for op in ops}
        assert "/spec/jobTemplate/metadata/annotations/cas.io~1deadline" in paths
        assert f"/spec/jobTemplate/metadata/labels/{MANAGED_LABEL.replace('/', '~1')}" in paths

    async def test_missing_parent_objects_are_created_first(self):
        """JSON Patch does not auto-create parents.

        Adding `/spec/jobTemplate/metadata/annotations/x` under a missing `annotations`
        fails the *whole* patch — which the API server then ignores, leaving a CronJob
        that looks patched and is not.
        """
        response = await self._post(review(cronjob(annotations={DEADLINE: "6h"})))

        ops = self._ops(response.json())
        # The parents must come before the keys written into them.
        assert ops[0]["path"] == "/spec/jobTemplate/metadata"
        assert ops[0]["value"] == {}
        assert [op["path"] for op in ops[1:3]] == [
            "/spec/jobTemplate/metadata/annotations",
            "/spec/jobTemplate/metadata/labels",
        ]

    async def test_existing_template_metadata_is_not_clobbered(self):
        """A CronJob that already labels its Jobs must keep those labels."""
        response = await self._post(
            review(
                cronjob(
                    annotations={DEADLINE: "6h"},
                    template_metadata={"labels": {"team": "platform"}, "annotations": {"a": "b"}},
                )
            )
        )

        ops = self._ops(response.json())
        # No `add` of an empty object over either existing map.
        assert not any(op["value"] == {} for op in ops)

    async def test_an_unannotated_cronjob_gets_no_patch(self):
        payload = (await self._post(review(cronjob()))).json()

        assert payload["response"]["allowed"] is True
        assert "patch" not in payload["response"]

    async def test_it_never_rejects(self):
        """Same contract as the Job endpoint. A CronJob that cannot be created because of
        a typo in an opt-in annotation is an outage, not an optimisation."""
        bodies: list[Any] = [
            {},
            {"request": {}},
            {"request": {"uid": "u", "object": None}},
            review(cronjob(annotations={DEADLINE: "nonsense"})),
            review(cronjob(annotations={DEADLINE: "2020-01-01T00:00:00Z"})),
            review({"kind": "CronJob", "spec": None, "metadata": None}),
        ]

        for body in bodies:
            payload = (await self._post(body)).json()
            assert payload["response"]["allowed"] is True, body

    async def test_a_garbage_body_still_admits(self):
        transport = httpx.ASGITransport(app=self._app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/admission/cronjobs",
                content=b"{{{",
                headers={"content-type": "application/json"},
            )

        assert response.status_code == 200
        assert response.json()["response"]["allowed"] is True

    @pytest.mark.parametrize("key", ["cas.io/deadline", "cas.io/region-flexible"])
    def test_pointer_escaping(self, key: str):
        # `/` inside a key is `~1` (RFC 6901). Written literally it addresses a nested
        # object that does not exist, and the API server drops the whole patch.
        assert webhook._escape(key) == key.replace("/", "~1")
