#!/usr/bin/env bash
#
# End-to-end proof on a real cluster (T4.2 and T4.3 DoD).
#
# Four assertions, and the last two are the ones worth having:
#
#   1. An annotated Job is suspended and registered.
#   2. An un-annotated Job is untouched.
#   3. A malformed annotation admits the Job with a warning — it is NOT rejected.
#   4. With the webhook scaled to zero, Jobs still create normally.
#
# (3) and (4) are the properties that decide whether this is safe to install in someone
# else's cluster. A webhook that can reject a Job over a typo, or that wedges the cluster
# when it is down, is not an optimisation — it is an outage waiting for a bad deploy.

set -euo pipefail

NAMESPACE="${NAMESPACE:-cas}"
RELEASE="${RELEASE:-cas}"
WEBHOOK_DEPLOY="${RELEASE}-carbon-aware-scheduler-webhook"
TEST_NS="${TEST_NS:-cas-e2e}"

pass() { printf '  \033[1;32mPASS\033[0m %s\n' "$*"; }
fail() { printf '  \033[1;31mFAIL\033[0m %s\n' "$*" >&2; FAILURES=$((FAILURES + 1)); }
log()  { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }
FAILURES=0

cleanup() {
  kubectl delete namespace "${TEST_NS}" --ignore-not-found --wait=false >/dev/null 2>&1 || true
  kubectl -n "${NAMESPACE}" scale deployment "${WEBHOOK_DEPLOY}" --replicas=2 >/dev/null 2>&1 || true
}
trap cleanup EXIT

kubectl create namespace "${TEST_NS}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null

# The label is what the webhook's objectSelector matches on, so an unlabelled Job is
# invisible to it no matter what annotations it carries.
job_manifest() {
  local name="$1" labelled="$2" deadline="$3"
  cat <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${name}
  namespace: ${TEST_NS}
$(if [[ "${labelled}" == "yes" ]]; then printf '  labels:\n    cas.io/managed: "true"\n'; fi)
$(if [[ -n "${deadline}" ]]; then printf '  annotations:\n    cas.io/deadline: "%s"\n    cas.io/duration-est-s: "5"\n' "${deadline}"; fi)
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: work
          image: busybox:1.36
          command: ["sh", "-c", "echo ran; sleep 2"]
          resources:
            requests:
              cpu: 100m
              memory: 64Mi
EOF
}

suspended_of() {
  kubectl -n "${TEST_NS}" get job "$1" -o jsonpath='{.spec.suspend}' 2>/dev/null
}

# --- 1: annotated Job is suspended and registered ----------------------------
log "1/4  An annotated Job is suspended and registered"
job_manifest e2e-deferred yes "6h" | kubectl apply -f - >/dev/null
sleep 2
if [[ "$(suspended_of e2e-deferred)" == "true" ]]; then
  pass "spec.suspend is true"
else
  fail "expected spec.suspend=true, got '$(suspended_of e2e-deferred)'"
fi
if kubectl -n "${TEST_NS}" get job e2e-deferred -o jsonpath='{.metadata.annotations.cas\.io/job-id}' \
   | grep -Eq '^[0-9a-f-]{36}$'; then
  pass "registered with the scheduler (cas.io/job-id present)"
else
  fail "no cas.io/job-id annotation — the webhook admitted but did not register"
fi

# --- 2: un-annotated Job is untouched ----------------------------------------
log "2/4  An un-annotated Job is untouched"
job_manifest e2e-plain yes "" | kubectl apply -f - >/dev/null
sleep 2
if [[ -z "$(suspended_of e2e-plain)" || "$(suspended_of e2e-plain)" == "false" ]]; then
  pass "not suspended"
else
  fail "an un-annotated Job was suspended — the webhook is intercepting too much"
fi

# --- 3: malformed annotation admits with a warning ---------------------------
log "3/4  A malformed annotation admits the Job rather than rejecting it"
if job_manifest e2e-typo yes "nine hours" | kubectl apply -f - 2>&1 | tee /tmp/cas-e2e-typo.txt >/dev/null; then
  pass "Job was created (not rejected)"
  if [[ -z "$(suspended_of e2e-typo)" || "$(suspended_of e2e-typo)" == "false" ]]; then
    pass "and left unsuspended, so it runs immediately"
  else
    fail "a Job with an unusable deadline was suspended — it would wait forever"
  fi
else
  fail "the webhook REJECTED a Job over a malformed annotation. $(cat /tmp/cas-e2e-typo.txt)"
fi

# --- 4: webhook down, Jobs still create --------------------------------------
log "4/4  With the webhook down, Jobs still create (failurePolicy: Ignore)"
kubectl -n "${NAMESPACE}" scale deployment "${WEBHOOK_DEPLOY}" --replicas=0 >/dev/null
kubectl -n "${NAMESPACE}" wait --for=delete pod \
  -l "app.kubernetes.io/component=webhook" --timeout=60s >/dev/null 2>&1 || true

if job_manifest e2e-webhook-down yes "6h" | kubectl apply -f - >/dev/null 2>&1; then
  pass "Job created with no webhook running"
else
  fail "a dead webhook blocked Job creation — failurePolicy is not Ignore"
fi

kubectl -n "${NAMESPACE}" scale deployment "${WEBHOOK_DEPLOY}" --replicas=2 >/dev/null
kubectl -n "${NAMESPACE}" rollout status deployment "${WEBHOOK_DEPLOY}" --timeout=120s >/dev/null

# --- report ------------------------------------------------------------------
echo
if [[ "${FAILURES}" -eq 0 ]]; then
  printf '\033[1;32me2e: all checks passed\033[0m\n'
else
  printf '\033[1;31me2e: %d check(s) failed\033[0m\n' "${FAILURES}" >&2
  kubectl -n "${NAMESPACE}" logs -l "app.kubernetes.io/component=webhook" --tail=50 || true
  exit 1
fi
