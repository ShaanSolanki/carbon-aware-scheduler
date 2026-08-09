"""stats_rollup — running totals per region

A maintained summary of `attribution`, folded forward as each job completes (T5.3), so the
dashboard and the stats API do not aggregate the whole table on every request.

It is deliberately a **cache of a derivable fact**. `cas.attribution.stats.verify`
recomputes the same figures from `attribution` and returns both, and an invariant test
asserts they match — including negative savings, which are the ones a careless rollup would
be most likely to drop. A summary that has silently drifted from its source is worse than
no summary at all, because the number it feeds is the headline result of the project.

No foreign key to `attribution`: the rollup is keyed on region, not on job, and it must
survive an individual attribution row being recomputed or removed. Consistency is
maintained by writing both inside one transaction, which is a property of the code rather
than of the schema — stated here so the absence of a constraint is not read as an
oversight.

Revision ID: e7b2f4d09a31
Revises: d5a9c31e8f42
Create Date: 2026-08-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# An alembic revision identifier, not a credential.
revision: str = "e7b2f4d09a31"  # pragma: allowlist secret
down_revision: str | None = "d5a9c31e8f42"  # pragma: allowlist secret
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "stats_rollup",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("jobs", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("avoided_gco2", sa.Double(), nullable=False, server_default="0"),
        sa.Column("actual_gco2", sa.Double(), nullable=False, server_default="0"),
        sa.Column("counterfactual_gco2", sa.Double(), nullable=False, server_default="0"),
        sa.Column("slack_consumed_h", sa.Double(), nullable=False, server_default="0"),
        sa.Column("negative_jobs", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("region", name="pk_stats_rollup"),
        # Counts cannot go backwards. `avoided_gco2` deliberately has no such constraint:
        # a negative total is a real outcome, not corruption.
        sa.CheckConstraint("jobs >= 0", name="ck_stats_rollup_jobs_non_negative"),
        sa.CheckConstraint(
            "negative_jobs >= 0 AND negative_jobs <= jobs",
            name="ck_stats_rollup_negative_within_total",
        ),
    )


def downgrade() -> None:
    op.drop_table("stats_rollup")
