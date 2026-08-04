"""M6 Kubernetes Integration, M7 CI Runner Plugin.

Existing `batch/v1` Jobs and CronJobs opt in with a single annotation
(`cas.io/deadline`) and no code change. The mechanism is `spec.suspend`, GA
since Kubernetes 1.24 — no custom scheduler and no pod-level interference.

A mutating admission webhook suspends annotated Jobs at creation and registers
them; a controller un-suspends them when the scheduler dispatches.

The webhook is deliberately **fail-open** (`failurePolicy: Ignore`): if it is
down, jobs run normally rather than the cluster wedging. That is an availability
trade-off, documented as such.
"""
