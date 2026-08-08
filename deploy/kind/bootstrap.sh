#!/usr/bin/env bash
#
# One command from nothing to a working carbon-aware scheduler on kind (T4.4).
#
# Idempotent by design: every step either creates what is missing or leaves what is there.
# Re-running it after a failure is the normal way to use it, so nothing here may assume it
# is the first run. That matters more than it sounds — a bootstrap that only works on a
# clean machine is a bootstrap nobody can debug, and this one has to be followable
# literally by someone who has never seen the project (T7.1).
#
# Usage:
#   ./deploy/kind/bootstrap.sh            # create cluster, install, run e2e
#   SKIP_E2E=1 ./deploy/kind/bootstrap.sh # just bring it up
#   ./deploy/kind/bootstrap.sh --clean    # delete the cluster first

set -euo pipefail

CLUSTER="${CLUSTER:-cas}"
NAMESPACE="${NAMESPACE:-cas}"
RELEASE="${RELEASE:-cas}"
IMAGE="${IMAGE:-carbon-aware-scheduler:dev}"
CHART="deploy/helm/carbon-aware-scheduler"
CERTS="deploy/kind/.certs"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "${REPO_ROOT}"

log() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

for tool in kind kubectl helm docker; do
  command -v "${tool}" >/dev/null 2>&1 || die "${tool} is not on PATH"
done

if [[ "${1:-}" == "--clean" ]]; then
  log "Deleting cluster ${CLUSTER}"
  kind delete cluster --name "${CLUSTER}" || true
fi

# --- cluster -----------------------------------------------------------------
if kind get clusters 2>/dev/null | grep -qx "${CLUSTER}"; then
  log "Cluster ${CLUSTER} already exists"
else
  log "Creating cluster ${CLUSTER}"
  kind create cluster --name "${CLUSTER}" --config deploy/kind/cluster.yaml
fi

kubectl config use-context "kind-${CLUSTER}" >/dev/null

# --- image -------------------------------------------------------------------
log "Building ${IMAGE}"
docker build -t "${IMAGE}" .

# Side-loaded rather than pulled: there is no registry here, which is also why the chart
# sets imagePullPolicy to IfNotPresent. With Always, the kubelet would try to pull an
# image that only exists on the node and fail with ImagePullBackOff.
log "Loading ${IMAGE} into ${CLUSTER}"
kind load docker-image "${IMAGE}" --name "${CLUSTER}"

# --- namespace and dependencies ----------------------------------------------
kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -

log "Installing Postgres and Redis"
kubectl apply -n "${NAMESPACE}" -f deploy/kind/dependencies.yaml

# Ten minutes, because the first run pulls TimescaleDB and Redis from Docker Hub onto a
# fresh node and that is genuinely slow — measured at nearly four minutes for Redis alone
# on a domestic connection. A tighter timeout does not make anything faster; it just fails
# the bootstrap on exactly the run where the user has least idea what went wrong.
log "  (first run pulls images — this can take several minutes)"
kubectl wait -n "${NAMESPACE}" --for=condition=available --timeout=600s \
  deployment/cas-postgres deployment/cas-redis

log "Running database migrations"
# CAS_DB__PORT is set explicitly: the application defaults to 5433, which is the *host*
# port the local compose file maps to so it does not collide with a native Postgres
# (D-010). In-cluster the Service listens on 5432, and without this every pod dials a port
# nothing is bound to. Silent until the first query, then baffling.
kubectl run -n "${NAMESPACE}" "cas-migrate-${RANDOM}" \
  --image="${IMAGE}" --image-pull-policy=IfNotPresent \
  --restart=Never --rm -i --command -- \
  env CAS_DB__HOST=cas-postgres \
      CAS_DB__PORT=5432 \
      CAS_DB__USER=cas \
      CAS_DB__PASSWORD=cas \
      CAS_DB__NAME=cas \
  alembic upgrade head

# --- certificates ------------------------------------------------------------
# Generated once and reused. Regenerating on every run would churn the Secret and leave
# the running webhook serving a certificate the API server no longer trusts — silently,
# because failurePolicy is Ignore.
if [[ -f "${CERTS}/tls.crt" ]]; then
  log "Reusing certificates in ${CERTS}"
else
  log "Generating webhook certificates"
  uv run cas k8s gen-certs --service cas-webhook --namespace "${NAMESPACE}" --out "${CERTS}"
fi
# base64 of the PEM, not of the DER. The API server's error for the wrong one is
# `unable to parse bytes as PEM block`, which it logs and never surfaces as an Event —
# and under failurePolicy: Ignore it then fails open, so Jobs quietly stop being deferred.
# `base64 -w0` rather than plain base64 because GNU coreutils wraps at 76 columns and the
# newlines make the value invalid.
CA_BUNDLE="$(base64 -w0 < "${CERTS}/ca.crt")"

# --- install -----------------------------------------------------------------
log "helm upgrade --install ${RELEASE}"
helm upgrade --install "${RELEASE}" "${CHART}" \
  --namespace "${NAMESPACE}" \
  --set image.repository="${IMAGE%%:*}" \
  --set image.tag="${IMAGE##*:}" \
  --set database.host=cas-postgres \
  --set database.port=5432 \
  --set database.password=cas \
  --set redis.url="redis://cas-redis:6379/0" \
  --set webhook.caBundle="${CA_BUNDLE}" \
  --set-file webhook.tlsCert="${CERTS}/tls.crt" \
  --set-file webhook.tlsKey="${CERTS}/tls.key" \
  --wait --timeout 5m

log "Waiting for the webhook to be ready"
kubectl wait -n "${NAMESPACE}" --for=condition=available --timeout=180s \
  "deployment/${RELEASE}-carbon-aware-scheduler-webhook"

# --- e2e ---------------------------------------------------------------------
if [[ "${SKIP_E2E:-}" == "1" ]]; then
  log "Skipping e2e (SKIP_E2E=1)"
else
  log "Running e2e"
  NAMESPACE="${NAMESPACE}" ./deploy/kind/e2e.sh
fi

log "Done. Try:  kubectl -n ${NAMESPACE} get jobs -o wide"
