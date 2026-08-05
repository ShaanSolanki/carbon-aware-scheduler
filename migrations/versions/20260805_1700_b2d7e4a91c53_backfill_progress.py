"""backfill_progress — resumable backfill checkpoints

Implements the checkpoint store T1.5 needs (ROADMAP Phase 1).

The table exists because **the backfill is the task most likely to be interrupted
in practice**: it runs for tens of minutes against a rate-limited public API over a
home internet connection. Resumability is the whole point of the command, not a
convenience, so the checkpoint has to survive the process — which means a row, not
a variable.

One row per (region, source, chunk). Chunk boundaries are part of the key so a
resumed run can ask "was *this* chunk finished?" rather than "how far did we get?".
The difference matters: a run that failed on chunk 7 of 50 but had already
completed 8 and 9 from an earlier attempt should skip all three, and a high-water
mark cannot express that.

Revision ID: b2d7e4a91c53
Revises: 8f3a1c9d2b47
Create Date: 2026-08-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# An alembic revision identifier, not a credential.
revision: str = "b2d7e4a91c53"  # pragma: allowlist secret
down_revision: str | None = "8f3a1c9d2b47"  # pragma: allowlist secret
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Chunk lifecycle. `PENDING` is written before the fetch so an interrupted chunk
#: is distinguishable from one never attempted — that distinction is what makes a
#: partial chunk visible instead of silently skipped.
CHUNK_STATUSES = ("PENDING", "DONE", "FAILED")


def upgrade() -> None:
    # `postgresql.ENUM`, not `sa.Enum`: `create_type` is a dialect-level option and
    # the generic type silently ignores it, so `create_table` would create the type
    # a second time and fail with DuplicateObject. Create it once explicitly, then
    # reference it with `create_type=False`.
    status = postgresql.ENUM(*CHUNK_STATUSES, name="backfill_chunk_status", create_type=False)
    status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "backfill_progress",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("chunk_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("chunk_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", status, nullable=False),
        sa.Column("rows_written", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        # `kind` in the key because carbon and weather are backfilled over the same
        # range by the same command; without it one would mark the other complete.
        sa.PrimaryKeyConstraint(
            "region", "source", "kind", "chunk_start", name="pk_backfill_progress"
        ),
        sa.CheckConstraint("chunk_end > chunk_start", name="ck_backfill_progress_ordered"),
        sa.CheckConstraint("rows_written >= 0", name="ck_backfill_progress_rows_non_negative"),
    )

    # The resume query: "which chunks of this run are already DONE?". It runs once
    # per resumed invocation over the whole plan, so it is worth an index even
    # though the table is small.
    op.create_index(
        "ix_backfill_progress_resume",
        "backfill_progress",
        ["region", "source", "kind", "status"],
    )


def downgrade() -> None:
    op.drop_index("ix_backfill_progress_resume", table_name="backfill_progress")
    op.drop_table("backfill_progress")
    postgresql.ENUM(name="backfill_chunk_status").drop(op.get_bind(), checkfirst=True)
