"""`cas backfill` — load historical data (T1.5).

    cas backfill --region UK --start 2023-01-01 --end 2025-08-01 --resume

Thin by design: argument parsing, a progress display, and an exit code. The
resumability that makes this command worth having lives in `data/backfill.py`,
where it can be tested without a terminal.

The exit code is the contract for scripting it: **non-zero if any chunk failed**, so
`cas backfill … && cas data quality …` cannot proceed on a partial series.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from cas.core.db import create_engine, create_session_factory
from cas.core.errors import CASError
from cas.core.logging import configure_logging
from cas.core.settings import load_settings
from cas.core.tables import BackfillChunkStatus
from cas.data.backfill import (
    DEFAULT_CHUNK_DAYS,
    DEFAULT_DELAY_S,
    Backfiller,
    BackfillReport,
    ChunkOutcome,
)
from cas.data.sources.registry import (
    build_source_registry,
    build_weather_source,
    make_http_client,
)

console = Console()


def _parse_day(value: str, *, name: str) -> datetime:
    """Accept `YYYY-MM-DD` and treat it as midnight UTC.

    Explicitly UTC rather than local: a backfill boundary that shifted with the
    operator's timezone would make two runs from different machines disagree about
    which chunks exist (ARCHITECTURE §4).
    """
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def register(app: typer.Typer) -> None:
    """Attach the command. Called from `cli.main` so help stays honest."""

    @app.command()
    def backfill(  # An operator command; every flag below is a real knob.
        region: str = typer.Option(..., "--region", help="Region code, e.g. UK."),
        start: str = typer.Option(..., "--start", help="Inclusive start date, YYYY-MM-DD."),
        end: str = typer.Option(..., "--end", help="Exclusive end date, YYYY-MM-DD."),
        resume: bool = typer.Option(
            False, "--resume", help="Skip chunks already recorded complete."
        ),
        chunk_days: int = typer.Option(
            DEFAULT_CHUNK_DAYS, "--chunk-days", min=1, help="Days per chunk."
        ),
        delay: float = typer.Option(
            DEFAULT_DELAY_S,
            "--delay",
            min=0.0,
            help="Seconds between chunks. Keep it non-zero against a public API.",
        ),
        weather: bool = typer.Option(
            True, "--weather/--no-weather", help="Also backfill weather for the same range."
        ),
    ) -> None:
        """Backfill carbon intensity (and weather) for a region."""
        exit_code = asyncio.run(
            _run(
                region=region,
                start=_parse_day(start, name="--start"),
                end=_parse_day(end, name="--end"),
                resume=resume,
                chunk_days=chunk_days,
                delay=delay,
                include_weather=weather,
            )
        )
        raise typer.Exit(code=exit_code)


async def _run(  # Mirrors the command's flags.
    *,
    region: str,
    start: datetime,
    end: datetime,
    resume: bool,
    chunk_days: int,
    delay: float,
    include_weather: bool,
) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    if end <= start:
        console.print(f"[red]--end ({end.date()}) must be after --start ({start.date()})[/red]")
        return 2

    engine = create_engine(settings)
    client = make_http_client(settings)
    try:
        try:
            sources = build_source_registry(settings, client)
            carbon = sources.for_region(region)
            weather_source = build_weather_source(settings, client) if include_weather else None
        except CASError as exc:
            # A configuration error before any work starts. Report it plainly
            # rather than as a traceback — the reader is an operator.
            console.print(f"[red]{exc.detail}[/red]")
            if exc.context:
                console.print(exc.context)
            return 2

        backfiller = Backfiller(
            region=region,
            carbon=carbon,
            weather=weather_source,
            session_factory=create_session_factory(engine),
            chunk_days=chunk_days,
            delay_s=delay,
        )

        total = _chunk_count(start, end, chunk_days, len(backfiller.kinds))
        console.print(
            f"Backfilling [bold]{region}[/bold] from [bold]{start.date()}[/bold] to "
            f"[bold]{end.date()}[/bold] via [bold]{carbon.name}[/bold] — "
            f"{total} chunks of {chunk_days}d" + (" (resuming)" if resume else "")
        )

        rows_seen = 0
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("chunks", total=total)

            def advance(outcome: ChunkOutcome) -> None:
                nonlocal rows_seen
                rows_seen += outcome.rows_written
                progress.update(
                    task,
                    advance=1,
                    description=(
                        f"{outcome.chunk.kind} {outcome.chunk.start.date()} — {rows_seen:,} rows"
                    ),
                )

            report = await backfiller.run(start, end, resume=resume, on_progress=advance)

        _summarise(report)
        # Non-zero on any failure, so `backfill && data quality` cannot proceed on
        # a partial series.
        return 0 if report.all_done else 1
    finally:
        await client.aclose()
        await engine.dispose()


def _chunk_count(start: datetime, end: datetime, chunk_days: int, kinds: int) -> int:
    span_days = (end - start).days + (1 if (end - start).seconds else 0)
    per_kind = max(1, -(-span_days // chunk_days))  # ceiling division
    return per_kind * kinds


def _summarise(report: BackfillReport) -> None:
    table = Table(title=f"Backfill summary — {report.region}", show_header=True)
    table.add_column("Outcome")
    table.add_column("Chunks", justify="right")
    table.add_row("stored", str(report.done - report.skipped))
    table.add_row("skipped (already done)", str(report.skipped))
    table.add_row("[red]failed[/red]", str(report.failed))
    table.add_row("[bold]rows written[/bold]", f"{report.rows_written:,}")
    console.print(table)

    if report.failed:
        console.print(
            f"[yellow]{report.failed} chunk(s) failed. Re-run with --resume — "
            "completed chunks are skipped.[/yellow]"
        )
        for outcome in report.outcomes:
            if outcome.status is BackfillChunkStatus.FAILED:
                console.print(
                    f"  [red]•[/red] {outcome.chunk.kind} "
                    f"{outcome.chunk.start.date()} → {outcome.error}"
                )
