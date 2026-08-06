"""allow a REJECTED job to hold a deadline that is already in the past

`ck_jobs_deadline_after_submit` required `deadline > submitted_at` for every row. That
is exactly right for a job the scheduler is responsible for, and exactly wrong for the
first thing admission checks.

ARCHITECTURE §5's first admission check is "deadline in the future, else REJECTED", and
the `jobs.rejection_reason` column exists to record precisely that outcome — so the
schema always intended rejections to be stored. But a job submitted with a past deadline
cannot be written at all under the original constraint: the row the audit trail wants is
the one row the table refuses. The rejection would have to be dropped on the floor or
recorded somewhere else, and either choice makes the rejection count unreliable in a
different way.

Storing rejections is not bookkeeping for its own sake. "Zero deadline violations" is
only meaningful beside the number of submissions that were refused, because a system can
always reach zero violations by rejecting everything. The two figures have to come from
the same place (T3.2, RESULTS-CONTRACT §5).

The fix keeps the invariant where it does work and lifts it only where it blocks the
truth: the constraint now exempts `REJECTED` rows, which by definition never enter the
queue and are never dispatched. Every state the Safety Guard or the solver can see is
still bound by it.

Revision ID: d5a9c31e8f42
Revises: c4f8a2e07b16
Create Date: 2026-08-06
"""

from collections.abc import Sequence

from alembic import op

# An alembic revision identifier, not a credential.
revision: str = "d5a9c31e8f42"  # pragma: allowlist secret
down_revision: str | None = "c4f8a2e07b16"  # pragma: allowlist secret
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CONSTRAINT = "ck_jobs_deadline_after_submit"


def upgrade() -> None:
    op.drop_constraint(CONSTRAINT, "jobs", type_="check")
    op.create_check_constraint(
        CONSTRAINT,
        "jobs",
        "state = 'REJECTED' OR deadline > submitted_at",
    )


def downgrade() -> None:
    # Any REJECTED row with a past deadline would fail the restored constraint, so they
    # are removed first. That is a real loss of audit history, which is why the
    # downgrade exists but is not something to run casually.
    op.execute("DELETE FROM jobs WHERE state = 'REJECTED' AND deadline <= submitted_at")
    op.drop_constraint(CONSTRAINT, "jobs", type_="check")
    op.create_check_constraint(CONSTRAINT, "jobs", "deadline > submitted_at")
