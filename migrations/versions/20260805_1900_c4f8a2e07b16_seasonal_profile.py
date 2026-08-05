"""seasonal_profile — the last-resort intensity fallback

Implements the bottom tier of ARCHITECTURE §11's degradation ladder (T1.6):
live → cache → **seasonal profile**.

A `(region, month, day_type, hour)` mean, computed from stored history. It exists so
that a source outage degrades the scheduler's *accuracy* rather than its
*availability* — with no intensity at all the solver has nothing to optimise
against and every job falls back to first-come-first-served, which is the baseline
the whole thesis is arguing against.

`built_from_estimated` is recorded per row because it changes what the profile
means. Normally it is built from settled observations only; a region served
exclusively by a derived source (EIA, where every value is `is_estimated=True` by
construction — D-017) has no settled rows at all, so the profile is built from
derived ones and says so. Without the column, a profile of estimates would be
indistinguishable from a profile of measurements.

Revision ID: c4f8a2e07b16
Revises: b2d7e4a91c53
Create Date: 2026-08-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# An alembic revision identifier, not a credential.
revision: str = "c4f8a2e07b16"  # pragma: allowlist secret
down_revision: str | None = "b2d7e4a91c53"  # pragma: allowlist secret
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "seasonal_profile",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("month", sa.Integer(), nullable=False),
        # 'weekday' / 'weekend'. Text rather than a boolean so a future holiday
        # class can be added without a migration that rewrites the key.
        sa.Column("day_type", sa.Text(), nullable=False),
        sa.Column("hour", sa.Integer(), nullable=False),
        sa.Column("mean_gco2_kwh", sa.Double(), nullable=False),
        # Reported alongside the mean: a bucket built from 4 samples and one built
        # from 400 are both "the profile", and only one of them is worth trusting.
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("built_from_estimated", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column(
            "computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("region", "month", "day_type", "hour", name="pk_seasonal_profile"),
        sa.CheckConstraint("month BETWEEN 1 AND 12", name="ck_seasonal_profile_month"),
        sa.CheckConstraint("hour BETWEEN 0 AND 23", name="ck_seasonal_profile_hour"),
        sa.CheckConstraint("mean_gco2_kwh >= 0", name="ck_seasonal_profile_non_negative"),
        sa.CheckConstraint("sample_count > 0", name="ck_seasonal_profile_has_samples"),
        sa.CheckConstraint(
            "day_type IN ('weekday', 'weekend')", name="ck_seasonal_profile_day_type"
        ),
    )


def downgrade() -> None:
    op.drop_table("seasonal_profile")
