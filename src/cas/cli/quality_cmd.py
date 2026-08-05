"""`cas data quality` — the pre-training gate (T1.7).

    cas data quality --region UK

Written to be put in front of a training run, in CI or in a Makefile:

    cas data quality --region UK && cas train ...

so **the exit code is the whole interface**. Non-zero means the series is not fit to
train or evaluate on, and the reasons are printed rather than left in a log. A model
trained over a three-day hole trains happily, validates happily, and is quietly
wrong about the periods it never saw.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from cas.core.db import create_engine, create_session_factory, session_scope
from cas.core.logging import configure_logging
from cas.core.settings import load_settings
from cas.data.quality import (
    DEFAULT_MAX_STALENESS_H,
    DEFAULT_MIN_COVERAGE,
    OUTLIER_Z,
    QualityReport,
    assess,
)

console = Console()

#: Where the report lands, per RESULTS-CONTRACT §1. Committed evidence, so the path
#: is fixed rather than a flag with a default.
DEFAULT_OUTPUT = Path("eval/reports/eda/coverage.json")

#: Outliers are reported for a human to look at, so the list has to stay readable.
MAX_LISTED = 10


def _parse_day(value: str, *, name: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def register(data_app: typer.Typer) -> None:
    """Attach `quality` to the shared `data` sub-app.

    The sub-app is owned by `cli.main` rather than created here, because `eda`
    (T1.8) also lives under `cas data` — two modules each building their own would
    silently give the second one's commands to a group nobody registered.
    """

    @data_app.command("quality")
    def quality(
        region: str = typer.Option(..., "--region", help="Region code, e.g. UK."),
        start: str | None = typer.Option(
            None, "--start", help="Restrict to a range (YYYY-MM-DD). Defaults to all stored data."
        ),
        end: str | None = typer.Option(None, "--end", help="Exclusive range end (YYYY-MM-DD)."),
        source: str | None = typer.Option(None, "--source", help="Restrict to one source."),
        min_coverage: float = typer.Option(
            DEFAULT_MIN_COVERAGE, "--min-coverage", min=0.0, max=1.0, help="Gate threshold."
        ),
        max_staleness_h: float = typer.Option(
            DEFAULT_MAX_STALENESS_H, "--max-staleness-h", min=0.0, help="Newest-period age limit."
        ),
        outlier_z: float = typer.Option(OUTLIER_Z, "--outlier-z", min=0.0, help="|z| to flag."),
        output: Path = typer.Option(
            DEFAULT_OUTPUT, "--output", help="Where to write the JSON report."
        ),
        write: bool = typer.Option(True, "--write/--no-write", help="Write the JSON report."),
    ) -> None:
        """Report coverage, gaps, outliers, duplicates and staleness."""
        raise typer.Exit(
            code=asyncio.run(
                _quality(
                    region=region,
                    start=_parse_day(start, name="--start") if start else None,
                    end=_parse_day(end, name="--end") if end else None,
                    source=source,
                    min_coverage=min_coverage,
                    max_staleness_h=max_staleness_h,
                    outlier_z=outlier_z,
                    output=output,
                    write=write,
                )
            )
        )


async def _quality(  # Mirrors the command's flags.
    *,
    region: str,
    start: datetime | None,
    end: datetime | None,
    source: str | None,
    min_coverage: float,
    max_staleness_h: float,
    outlier_z: float,
    output: Path,
    write: bool,
) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    engine = create_engine(settings)
    try:
        async with session_scope(create_session_factory(engine)) as session:
            report = await assess(
                session,
                region,
                start=start,
                end=end,
                source=source,
                min_coverage=min_coverage,
                max_staleness_h=max_staleness_h,
                outlier_z=outlier_z,
            )
    finally:
        await engine.dispose()

    _render(report)
    if write:
        written = report.write(output)
        console.print(f"\nreport written to [bold]{written}[/bold]")

    return 0 if report.passed else 1


def _render(report: QualityReport) -> None:
    table = Table(title=f"Data quality — {report.region}", show_header=True)
    table.add_column("Check")
    table.add_column("Value", justify="right")

    coverage_colour = "green" if report.coverage >= report.thresholds["min_coverage"] else "red"
    table.add_row("range", f"{report.first_period or '—'} → {report.last_period or '—'}")
    table.add_row(
        "periods (actual / expected)", f"{report.actual_periods:,} / {report.expected_periods:,}"
    )
    table.add_row("coverage", f"[{coverage_colour}]{report.coverage:.4%}[/{coverage_colour}]")
    table.add_row("estimated", f"{report.estimated_periods:,} ({report.estimated_fraction:.2%})")
    table.add_row("gaps", str(len(report.gaps)))
    table.add_row("outliers (reported, not removed)", str(len(report.outliers)))
    table.add_row(
        "duplicate keys",
        "0" if report.duplicate_keys == 0 else f"[red]{report.duplicate_keys}[/red]",
    )
    if report.staleness_h is not None:
        stale_colour = "red" if report.stale else "green"
        table.add_row(
            "newest period age", f"[{stale_colour}]{report.staleness_h:.1f}h[/{stale_colour}]"
        )
    if report.mean_intensity is not None:
        spread = (
            f"{report.min_intensity:.1f} / {report.mean_intensity:.1f} / {report.max_intensity:.1f}"
        )
        table.add_row("gCO₂/kWh (min / mean / max)", spread)
    console.print(table)

    if report.gaps:
        console.print(f"\n[yellow]Gaps ({len(report.gaps)}), longest first:[/yellow]")
        for gap in sorted(report.gaps, key=lambda g: g.duration_h, reverse=True)[:MAX_LISTED]:
            console.print(
                f"  • {gap.start} → {gap.end}  ({gap.duration_h}h, {gap.missing_periods} periods)"
            )
        if len(report.gaps) > MAX_LISTED:
            console.print(f"  … and {len(report.gaps) - MAX_LISTED} more (see the JSON report)")

    if report.outliers:
        console.print(f"\n[yellow]Outliers ({len(report.outliers)}), largest |z| first:[/yellow]")
        for outlier in sorted(report.outliers, key=lambda o: abs(o.z), reverse=True)[:MAX_LISTED]:
            console.print(
                f"  • {outlier.ts}  {outlier.value:.1f} gCO₂/kWh "
                f"(rolling mean {outlier.rolling_mean:.1f}, z={outlier.z:+.1f})"
            )
        if len(report.outliers) > MAX_LISTED:
            console.print(f"  … and {len(report.outliers) - MAX_LISTED} more (see the JSON report)")

    if report.passed:
        console.print("\n[green]PASS[/green] — fit to train and evaluate on.")
    else:
        console.print("\n[red]FAIL[/red] — not fit to train on:")
        for reason in report.failures:
            console.print(f"  [red]•[/red] {reason}")
