"""Chunk planning (T1.5).

Pure arithmetic, no DB — the plan decides what the resume logic later compares
against, so an off-by-one here becomes a permanent hole in the stored series.
"""

from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pytest

from cas.core.errors import CASError
from cas.data.backfill import Backfiller, plan_chunks


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[arg-type]  # positional y/m/d


class TestPlanning:
    def test_a_range_shorter_than_one_chunk_is_a_single_chunk(self):
        chunks = plan_chunks(utc(2026, 1, 1), utc(2026, 1, 3), chunk_days=14, kinds=["carbon"])

        assert len(chunks) == 1
        assert (chunks[0].start, chunks[0].end) == (utc(2026, 1, 1), utc(2026, 1, 3))

    def test_the_final_chunk_is_clipped_to_the_requested_end(self):
        # A chunk that ran past `end` would fetch data nobody asked for and, worse,
        # record a checkpoint claiming a window that was never requested.
        chunks = plan_chunks(utc(2026, 1, 1), utc(2026, 1, 20), chunk_days=14, kinds=["carbon"])

        assert len(chunks) == 2
        assert chunks[-1].end == utc(2026, 1, 20)

    def test_chunks_tile_the_range_exactly(self):
        """No gaps, no overlaps — the property the stored series inherits."""
        chunks = plan_chunks(utc(2026, 1, 1), utc(2026, 3, 1), chunk_days=7, kinds=["carbon"])

        assert chunks[0].start == utc(2026, 1, 1)
        assert chunks[-1].end == utc(2026, 3, 1)
        for earlier, later in pairwise(chunks):
            assert earlier.end == later.start

    def test_chunks_run_oldest_first(self):
        """So an interrupted run leaves a contiguous prefix, not islands.

        A partial series that simply stops is far easier to reason about later than
        one with a hole in the middle.
        """
        chunks = plan_chunks(utc(2026, 1, 1), utc(2026, 2, 1), chunk_days=7, kinds=["carbon"])

        starts = [chunk.start for chunk in chunks]
        assert starts == sorted(starts)

    def test_each_kind_gets_its_own_full_pass(self):
        chunks = plan_chunks(
            utc(2026, 1, 1), utc(2026, 1, 29), chunk_days=14, kinds=["carbon", "weather"]
        )

        assert [c.kind for c in chunks] == ["carbon", "carbon", "weather", "weather"]

    def test_an_empty_or_inverted_range_plans_nothing(self):
        assert plan_chunks(utc(2026, 1, 1), utc(2026, 1, 1), kinds=["carbon"]) == []
        assert plan_chunks(utc(2026, 2, 1), utc(2026, 1, 1), kinds=["carbon"]) == []

    def test_a_zero_chunk_width_is_refused(self):
        # It would plan infinitely many zero-width chunks.
        with pytest.raises(ValueError, match="at least 1"):
            plan_chunks(utc(2026, 1, 1), utc(2026, 2, 1), chunk_days=0, kinds=["carbon"])

    def test_naive_datetimes_are_rejected(self):
        with pytest.raises(ValueError, match="timezone-naive"):
            plan_chunks(datetime(2026, 1, 1), datetime(2026, 2, 1), kinds=["carbon"])  # noqa: DTZ001

    def test_a_range_ending_exactly_on_a_boundary_makes_no_empty_chunk(self):
        # 14 days from Jan 1 lands exactly on Jan 15. A zero-width trailing chunk
        # would checkpoint a window containing nothing and count as work done.
        assert (
            len(plan_chunks(utc(2026, 1, 1), utc(2026, 1, 15), chunk_days=14, kinds=["carbon"]))
            == 1
        )

    def test_one_day_past_a_boundary_needs_a_second_chunk(self):
        chunks = plan_chunks(utc(2026, 1, 1), utc(2026, 1, 16), chunk_days=14, kinds=["carbon"])

        assert len(chunks) == 2
        assert (chunks[1].start, chunks[1].end) == (utc(2026, 1, 15), utc(2026, 1, 16))
        assert chunks[1].end - chunks[1].start == timedelta(days=1)


class TestHistoryGuard:
    def test_a_live_only_source_cannot_back_a_backfill(self):
        """Refused at construction, not 40 minutes in.

        Electricity Maps on a free tier reports `supports_history=False` (D-018).
        Discovering that after a long run of successful-looking chunks — which would
        have been the free tier's 24-hour window repeated — is the wrong time.
        """

        class LiveOnly:
            name = "live-only"

            @property
            def supports_history(self) -> bool:
                return False

            def supports_region(self, region: str) -> bool:
                return True

            async def fetch_range(self, region: str, start: datetime, end: datetime) -> list:  # type: ignore[type-arg]
                raise AssertionError("must never be called")

            async def fetch_forecast(self, region: str) -> None:
                return None

        with pytest.raises(CASError, match="supports_history=False"):
            Backfiller(
                region="UK",
                carbon=LiveOnly(),  # type: ignore[arg-type]  # structural stand-in
                weather=None,
                # Never touched: the guard raises before anything is constructed.
                session_factory=None,  # type: ignore[arg-type]
            )
