"""Resumable historical backfill (T1.5, M1).

This is the task most likely to be interrupted in practice — tens of minutes
against a rate-limited public API over a home connection — so **resumability is the
feature, not a nicety**. Everything here follows from that.

The unit of work is a chunk, and a chunk's outcome is a **row**, not a variable,
because the process is the thing that dies. A checkpoint is written before the
fetch (`PENDING`) and updated after it (`DONE`), so a resumed run can distinguish
three states that a high-water mark collapses into one:

* never attempted — do it
* attempted and interrupted (`PENDING`) — **do it again**; the chunk may be half
  stored, and only the idempotent upsert makes redoing it safe (T1.4)
* completed (`DONE`) — skip it

A high-water mark ("we reached 2024-03-01") cannot express a run that failed on
chunk 7 while chunks 8 and 9 were already done by an earlier attempt. Per-chunk
rows can, and that is the case the DoD test exercises.

Chunks are processed **sequentially with a configurable delay**, not concurrently.
Concurrency here would buy a few minutes and risk being rate-limited into a
multi-hour backoff, and the operator's own API budget is not ours to spend.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from cas.core.db import session_scope
from cas.core.errors import CASError
from cas.core.logging import get_logger
from cas.core.tables import BackfillChunkStatus, BackfillProgressRow
from cas.core.timeutil import ensure_utc, utcnow
from cas.data.repository import ObservationRepository
from cas.data.sources.base import CarbonSource, WeatherSource

log = get_logger(__name__)

Kind = Literal["carbon", "weather"]

#: Chunk width. Matches the UK adapter's own request chunking, so one backfill
#: chunk is one upstream request and a failure maps to exactly one checkpoint row.
DEFAULT_CHUNK_DAYS = 14

#: Pause between chunks. Deliberately non-zero by default: this hammers a free
#: public API otherwise, and being rate-limited into a long backoff costs more time
#: than the delay ever does.
DEFAULT_DELAY_S = 1.0


@dataclass(frozen=True)
class Chunk:
    """One unit of work: a half-open `[start, end)` window for one kind."""

    kind: Kind
    start: datetime
    end: datetime


@dataclass
class ChunkOutcome:
    chunk: Chunk
    status: BackfillChunkStatus
    rows_written: int = 0
    error: str | None = None
    skipped: bool = False


@dataclass
class BackfillReport:
    """What a run did. Returned rather than printed, so tests can assert on it."""

    region: str
    outcomes: list[ChunkOutcome] = field(default_factory=list)

    @property
    def done(self) -> int:
        return sum(1 for o in self.outcomes if o.status is BackfillChunkStatus.DONE)

    @property
    def skipped(self) -> int:
        return sum(1 for o in self.outcomes if o.skipped)

    @property
    def failed(self) -> int:
        return sum(1 for o in self.outcomes if o.status is BackfillChunkStatus.FAILED)

    @property
    def rows_written(self) -> int:
        return sum(o.rows_written for o in self.outcomes)

    @property
    def all_done(self) -> bool:
        return bool(self.outcomes) and self.failed == 0


def plan_chunks(
    start: datetime, end: datetime, *, chunk_days: int = DEFAULT_CHUNK_DAYS, kinds: Sequence[Kind]
) -> list[Chunk]:
    """Split `[start, end)` into per-kind chunks, oldest first.

    Oldest first so that an interrupted run leaves a **contiguous** prefix of
    history rather than islands. A partial series with a hole in the middle is
    much harder to reason about later than one that simply stops.
    """
    start = ensure_utc(start, name="start")
    end = ensure_utc(end, name="end")
    if end <= start:
        return []
    if chunk_days < 1:
        raise ValueError(f"chunk_days must be at least 1, got {chunk_days}")

    width = timedelta(days=chunk_days)
    chunks: list[Chunk] = []
    for kind in kinds:
        cursor = start
        while cursor < end:
            chunks.append(Chunk(kind=kind, start=cursor, end=min(cursor + width, end)))
            cursor += width
    return chunks


class Backfiller:
    """Fills history for one region, chunk by chunk, checkpointing as it goes."""

    def __init__(
        self,
        *,
        region: str,
        carbon: CarbonSource,
        weather: WeatherSource | None,
        session_factory: async_sessionmaker[AsyncSession],
        chunk_days: int = DEFAULT_CHUNK_DAYS,
        delay_s: float = DEFAULT_DELAY_S,
        clock: Callable[[], datetime] = utcnow,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        if not carbon.supports_history:
            # A live-only source cannot back a backfill, and finding that out after
            # 40 minutes of successful-looking chunks is the wrong time (D-018).
            raise CASError(
                f"source {carbon.name!r} reports supports_history=False; "
                "it cannot serve a historical backfill",
                source=carbon.name,
                region=region,
            )
        self._region = region
        self._carbon = carbon
        self._weather = weather
        self._session_factory = session_factory
        self._chunk_days = chunk_days
        self._delay_s = delay_s
        self._clock = clock
        # Injectable so tests do not actually wait out the inter-chunk delay
        # (CONVENTIONS §5 forbids sleep() in tests).
        self._sleep = sleep or asyncio.sleep

    @property
    def kinds(self) -> list[Kind]:
        return ["carbon", "weather"] if self._weather is not None else ["carbon"]

    async def run(
        self,
        start: datetime,
        end: datetime,
        *,
        resume: bool = False,
        on_progress: Callable[[ChunkOutcome], None] | None = None,
    ) -> BackfillReport:
        """Backfill `[start, end)`.

        With `resume=True`, chunks already recorded `DONE` are skipped. Without it
        every chunk is redone — which is safe rather than merely tolerable, because
        the upsert corrects instead of duplicating (T1.4), and that is exactly the
        property that lets `--resume` be optional instead of mandatory.
        """
        chunks = plan_chunks(start, end, chunk_days=self._chunk_days, kinds=self.kinds)
        completed = await self._completed_chunks() if resume else set()
        report = BackfillReport(region=self._region)

        log.info(
            "backfill.start",
            region=self._region,
            source=self._carbon.name,
            chunks=len(chunks),
            already_done=len(completed),
            resume=resume,
            start=start.isoformat(),
            end=end.isoformat(),
        )

        for index, chunk in enumerate(chunks):
            if (chunk.kind, chunk.start) in completed:
                outcome = ChunkOutcome(chunk=chunk, status=BackfillChunkStatus.DONE, skipped=True)
                report.outcomes.append(outcome)
                if on_progress is not None:
                    on_progress(outcome)
                continue

            outcome = await self._process(chunk)
            report.outcomes.append(outcome)
            if on_progress is not None:
                on_progress(outcome)

            # No delay after the final chunk — it would only slow the command down
            # for no upstream benefit.
            if self._delay_s > 0 and index < len(chunks) - 1:
                await self._sleep(self._delay_s)  # type: ignore[misc]  # injectable in tests

        log.info(
            "backfill.done",
            region=self._region,
            done=report.done,
            skipped=report.skipped,
            failed=report.failed,
            rows=report.rows_written,
        )
        return report

    # -- internals ---------------------------------------------------------

    async def _completed_chunks(self) -> set[tuple[str, datetime]]:
        stmt = select(BackfillProgressRow.kind, BackfillProgressRow.chunk_start).where(
            BackfillProgressRow.region == self._region,
            BackfillProgressRow.source == self._carbon.name,
            BackfillProgressRow.status == BackfillChunkStatus.DONE,
        )
        async with session_scope(self._session_factory) as session:
            rows = (await session.execute(stmt)).all()
        # Normalised to UTC: the checkpoint is compared against planned chunk
        # boundaries, and a session-dependent offset would make every chunk look
        # unfinished.
        return {(kind, ensure_utc(chunk_start)) for kind, chunk_start in rows}

    async def _process(self, chunk: Chunk) -> ChunkOutcome:
        """Fetch and store one chunk, checkpointing on both sides of the fetch."""
        await self._mark(chunk, BackfillChunkStatus.PENDING)

        try:
            rows = await self._fetch_and_store(chunk)
        except (CASError, SQLAlchemyError) as exc:
            detail = getattr(exc, "detail", str(exc))
            await self._mark(chunk, BackfillChunkStatus.FAILED, error=detail)
            # WARNING, not ERROR: one failed chunk is recoverable by re-running
            # with --resume, which is the whole design (CONVENTIONS §6).
            log.warning(
                "backfill.chunk_failed",
                region=self._region,
                kind=chunk.kind,
                start=chunk.start.isoformat(),
                error=detail,
                remedy="re-run with --resume; completed chunks will be skipped",
            )
            return ChunkOutcome(chunk=chunk, status=BackfillChunkStatus.FAILED, error=detail)

        await self._mark(chunk, BackfillChunkStatus.DONE, rows_written=rows)
        log.debug(
            "backfill.chunk_done",
            region=self._region,
            kind=chunk.kind,
            start=chunk.start.isoformat(),
            rows=rows,
        )
        return ChunkOutcome(chunk=chunk, status=BackfillChunkStatus.DONE, rows_written=rows)

    async def _fetch_and_store(self, chunk: Chunk) -> int:
        """One transaction per chunk.

        Per chunk rather than per run: a run-long transaction would hold a
        connection for the whole backfill and lose every chunk on any failure,
        which is precisely the resumability this command exists to provide.
        """
        if chunk.kind == "carbon":
            observations = await self._carbon.fetch_range(self._region, chunk.start, chunk.end)
            async with session_scope(self._session_factory) as session:
                return await ObservationRepository(session).upsert_intensity(observations)

        assert self._weather is not None  # guarded by `kinds`
        weather = await self._weather.fetch_range(self._region, chunk.start, chunk.end)
        async with session_scope(self._session_factory) as session:
            return await ObservationRepository(session).upsert_weather(weather)

    async def _mark(
        self,
        chunk: Chunk,
        status: BackfillChunkStatus,
        *,
        rows_written: int = 0,
        error: str | None = None,
    ) -> None:
        """Write the checkpoint in its **own** transaction.

        Deliberately separate from the data write. If they shared a transaction, a
        crash between "data committed" and "checkpoint committed" would be
        impossible — but so would recording a FAILED chunk at all, since the
        rollback would erase the note explaining why. Redoing a chunk whose data
        landed is free (the upsert corrects); losing the record of a failure is not.
        """
        now = self._clock()
        values = {
            "region": self._region,
            "source": self._carbon.name,
            "kind": chunk.kind,
            "chunk_start": chunk.start,
            "chunk_end": chunk.end,
            "status": status,
            "rows_written": rows_written,
            "attempts": 1,
            "last_error": error,
            "started_at": now,
            "finished_at": None if status is BackfillChunkStatus.PENDING else now,
        }
        stmt = pg_insert(BackfillProgressRow).values([values])
        stmt = stmt.on_conflict_do_update(
            index_elements=["region", "source", "kind", "chunk_start"],
            set_={
                "chunk_end": stmt.excluded.chunk_end,
                "status": stmt.excluded.status,
                "rows_written": stmt.excluded.rows_written,
                # Counts retries across runs, so a chunk that keeps failing is
                # visible as a pattern rather than as one bad afternoon.
                "attempts": BackfillProgressRow.attempts + 1,
                "last_error": stmt.excluded.last_error,
                "finished_at": stmt.excluded.finished_at,
            },
        )
        async with session_scope(self._session_factory) as session:
            await session.execute(stmt)
