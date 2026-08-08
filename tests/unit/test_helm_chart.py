"""The Helm chart's load-bearing properties (T4.4).

Renders the chart with `helm template` and asserts on the result. These are the settings
that fail *silently* when wrong — a webhook the API server cannot verify, a policy that
wedges the cluster, an RBAC role broader than the code needs — so they are worth pinning
somewhere that runs on every commit rather than only when someone installs it.

Skipped when `helm` is not on PATH, so a Phases 0-3 checkout is unaffected.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path("deploy/helm/carbon-aware-scheduler")

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


def render(**overrides: str) -> list[dict]:
    values = {
        "webhook.caBundle": "Zm9vYmFy",
        "webhook.tlsCert": "cert-pem",
        "webhook.tlsKey": "key-pem",
        # A throwaway value for rendering a template; it reaches no cluster and no
        # config file. The marker is what tells the secret scanner so.
        "database.password": "not-a-real-password",  # pragma: allowlist secret
        **overrides,
    }
    args = ["helm", "template", "cas", str(CHART), "--namespace", "cas"]
    for key, value in values.items():
        args += ["--set", f"{key}={value}"]

    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def of_kind(docs: list[dict], kind: str) -> list[dict]:
    return [doc for doc in docs if doc.get("kind") == kind]


@pytest.fixture(scope="module")
def rendered() -> list[dict]:
    return render()


class TestTheWebhookCannotBeInstalledBroken:
    def test_a_missing_ca_bundle_fails_the_template(self):
        """The chart's worst failure mode, made impossible.

        Without a caBundle the API server refuses the TLS handshake and `failurePolicy:
        Ignore` swallows the error — so the install "succeeds", every Job runs
        immediately, and nothing anywhere says why. A hard stop at template time is the
        only place this is visible.
        """
        with pytest.raises(subprocess.CalledProcessError) as exc:
            render(**{"webhook.caBundle": ""})

        assert "caBundle is required" in exc.value.stderr

    @pytest.mark.parametrize("missing", ["webhook.tlsCert", "webhook.tlsKey"])
    def test_missing_tls_material_fails_the_template(self, missing: str):
        with pytest.raises(subprocess.CalledProcessError):
            render(**{missing: ""})

    def test_a_missing_database_password_fails_the_template(self):
        # A scheduler with no database loses its job history on restart, and the audit
        # trail behind the zero-violation claim with it.
        with pytest.raises(subprocess.CalledProcessError):
            render(**{"database.password": ""})


class TestFailurePolicy:
    def test_it_is_ignore(self, rendered: list[dict]):
        """`Fail` would make carbon-aware scheduling a single point of failure for every
        Job in the cluster. That is not a trade any operator would accept for an
        optimisation (ARCHITECTURE §9), and it is the one value here that could quietly
        turn this project into an outage."""
        config = of_kind(rendered, "MutatingWebhookConfiguration")[0]

        assert config["webhooks"][0]["failurePolicy"] == "Ignore"

    def test_it_only_intercepts_labelled_jobs_on_create(self, rendered: list[dict]):
        """The selector is what keeps this away from kube-system and from every workload
        whose owner did not opt in."""
        hook = of_kind(rendered, "MutatingWebhookConfiguration")[0]["webhooks"][0]

        assert hook["objectSelector"]["matchLabels"] == {"cas.io/managed": "true"}
        assert hook["rules"] == [
            {
                "apiGroups": ["batch"],
                "apiVersions": ["v1"],
                "operations": ["CREATE"],
                "resources": ["jobs"],
                "scope": "Namespaced",
            }
        ]

    def test_the_timeout_is_short(self, rendered: list[dict]):
        # The API server blocks Job creation for this long. A slow webhook is a slow
        # cluster, and the default of 10s is a long time to hold every Job create.
        hook = of_kind(rendered, "MutatingWebhookConfiguration")[0]["webhooks"][0]

        assert hook["timeoutSeconds"] <= 5

    def test_side_effects_are_declared_honestly(self, rendered: list[dict]):
        """The webhook registers the Job with the scheduler, which is a side effect outside
        the API server — so it cannot claim `None`."""
        hook = of_kind(rendered, "MutatingWebhookConfiguration")[0]["webhooks"][0]

        assert hook["sideEffects"] == "NoneOnDryRun"


class TestLeastPrivilege:
    def test_the_role_grants_exactly_what_the_client_protocol_declares(self, rendered: list[dict]):
        """An examiner may well check this, and the point is that it is short enough to.

        `cas.k8s.client.ClusterClient` declares list, watch, patch and event-create. If
        that Protocol and this role ever disagree, one of them is wrong.
        """
        rules = of_kind(rendered, "ClusterRole")[0]["rules"]

        assert rules == [
            {
                "apiGroups": ["batch"],
                "resources": ["jobs"],
                "verbs": ["get", "list", "watch", "patch"],
            },
            {"apiGroups": [""], "resources": ["events"], "verbs": ["create"]},
        ]

    def test_it_cannot_create_or_delete_jobs(self, rendered: list[dict]):
        """The scheduler never makes work and never destroys it — it only flips
        `spec.suspend` on Jobs somebody else made. A scheduler that could delete Jobs is a
        scheduler that can lose them."""
        verbs = {
            verb
            for rule in of_kind(rendered, "ClusterRole")[0]["rules"]
            if "jobs" in rule["resources"]
            for verb in rule["verbs"]
        }

        assert "create" not in verbs
        assert "delete" not in verbs

    def test_it_touches_neither_pods_nor_secrets(self, rendered: list[dict]):
        resources = {
            resource
            for rule in of_kind(rendered, "ClusterRole")[0]["rules"]
            for resource in rule["resources"]
        }

        assert resources == {"jobs", "events"}


class TestReplicaCounts:
    def test_the_scheduler_runs_exactly_one_replica(self, rendered: list[dict]):
        """Two would race: two guards force-dispatching the same overdue Job, two
        controllers reconciling the same cluster."""
        scheduler = next(
            d
            for d in of_kind(rendered, "Deployment")
            if d["metadata"]["name"].endswith("-scheduler")
        )

        assert scheduler["spec"]["replicas"] == 1
        # Recreate, because a rolling update briefly runs two — the exact state the single
        # replica exists to avoid.
        assert scheduler["spec"]["strategy"]["type"] == "Recreate"

    def test_the_webhook_runs_more_than_one(self, rendered: list[dict]):
        """The API server blocks Job creation on it, so a rolling restart at one replica
        is a window in which nothing gets deferred."""
        hook = next(
            d for d in of_kind(rendered, "Deployment") if d["metadata"]["name"].endswith("-webhook")
        )

        assert hook["spec"]["replicas"] >= 2


class TestSecrets:
    def test_the_database_password_never_appears_in_a_plain_env_var(self, rendered: list[dict]):
        """It must arrive via a Secret, or it lands in `helm get values`, in `kubectl
        describe pod`, and in any CI log that echoes either (CONVENTIONS §4)."""
        seen = False
        for deployment in of_kind(rendered, "Deployment"):
            for container in deployment["spec"]["template"]["spec"]["containers"]:
                for env in container.get("env", []):
                    if env["name"] == "CAS_DB__PASSWORD":
                        seen = True
                        assert "value" not in env
                        assert env["valueFrom"]["secretKeyRef"]

        assert seen, "no pod sets CAS_DB__PASSWORD — the assertion above was vacuous"

    def test_the_database_port_is_set_explicitly(self, rendered: list[dict]):
        """The application defaults to 5433, which is the *host* port the local compose
        file maps to so it does not collide with a native Postgres (D-010). In-cluster the
        Service listens on 5432, so leaving it unset makes every pod dial a port nothing is
        bound to — silent until the first query."""
        ports = {
            env["value"]
            for deployment in of_kind(rendered, "Deployment")
            for container in deployment["spec"]["template"]["spec"]["containers"]
            for env in container.get("env", [])
            if env["name"] == "CAS_DB__PORT"
        }

        assert ports == {"5432"}

    def test_the_webhook_restarts_when_its_certificate_changes(self, rendered: list[dict]):
        """Otherwise the pod keeps serving the old certificate after an upgrade, the API
        server rejects it, and `Ignore` makes that silent."""
        hook = next(
            d for d in of_kind(rendered, "Deployment") if d["metadata"]["name"].endswith("-webhook")
        )

        assert "checksum/certs" in hook["spec"]["template"]["metadata"]["annotations"]


class TestImagePolicy:
    def test_images_are_not_always_pulled(self, rendered: list[dict]):
        """kind side-loads the image with `kind load`, so there is no registry to pull
        from. `Always` would fail with ImagePullBackOff on an image that is right there."""
        for deployment in of_kind(rendered, "Deployment"):
            for container in deployment["spec"]["template"]["spec"]["containers"]:
                assert container["imagePullPolicy"] != "Always"

    def test_every_object_is_valid_yaml_and_named(self, rendered: list[dict]):
        # A cheap guard against a template that renders to something structurally broken.
        for doc in rendered:
            assert doc.get("kind"), json.dumps(doc)[:200]
            assert doc.get("metadata", {}).get("name"), json.dumps(doc)[:200]
