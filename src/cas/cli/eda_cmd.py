"""`cas data eda` — the thesis motivation figures (T1.8).

    cas data eda

Produces the five artifacts RESULTS-CONTRACT §1 requires and prints the statistic
the thesis has to state: the max-hour to min-hour mean intensity ratio, per region.

**The exit code does not depend on whether the synopsis' claim holds.** A region that
comes out at 1.4x is a finding, not a failure — it is the evidence behind the region
recommendation (B2), and making the command fail on it would create a quiet incentive
to pick a statistic that flatters the claim instead. It exits non-zero only when there
is no data to analyse.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from cas.core.db import create_engine, create_session_factory, session_scope
from cas.core.logging import configure_logging
from cas.core.settings import load_settings
from cas.data.eda import RegionEDA, analyse, regions_with_data, write_summary
from cas.data.figures import render_all

console = Console()

#: Committed evidence, per RESULTS-CONTRACT §1 — a fixed location, not a preference.
DEFAULT_OUT_DIR = Path("eval/reports/eda")
DEFAULT_SUMMARY = DEFAULT_OUT_DIR / "coverage.json"


def register(data_app: typer.Typer) -> None:
    """Attach `eda` to the existing `data` sub-app."""

    @data_app.command("eda")
    def eda(
        region: list[str] = typer.Option(
            [],
            "--region",
            help="Regions to analyse. Repeatable. Defaults to every region with data.",
        ),
        out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir", help="Where figures go."),
        summary: Path = typer.Option(DEFAULT_SUMMARY, "--summary", help="JSON summary path."),
        include_estimated: bool = typer.Option(
            False,
            "--include-estimated",
            help="Include modelled values. For measuring their effect, not for reporting.",
        ),
    ) -> None:
        """Generate the EDA figures and report the real max/min swing ratio."""
        raise typer.Exit(
            code=asyncio.run(
                _eda(
                    regions=list(region),
                    out_dir=out_dir,
                    summary=summary,
                    include_estimated=include_estimated,
                )
            )
        )


async def _eda(*, regions: list[str], out_dir: Path, summary: Path, include_estimated: bool) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    engine = create_engine(settings)
    try:
        factory = create_session_factory(engine)
        async with session_scope(factory) as session:
            targets = regions or await regions_with_data(session)
            if not targets:
                console.print(
                    "[red]No region has stored observations.[/red] Run `cas backfill` first."
                )
                return 1
            results = [
                await analyse(session, name, include_estimated=include_estimated)
                for name in targets
            ]
    finally:
        await engine.dispose()

    populated = [result for result in results if result.by_hour]
    if not populated:
        console.print("[red]No settled observations to analyse.[/red]")
        return 1

    written = render_all(populated, out_dir)
    summary_path = write_summary(populated, summary)

    _render(populated, written, summary_path)
    return 0


def _render(results: list[RegionEDA], figures: list[Path], summary: Path) -> None:
    table = Table(title="EDA — observed daily swing", show_header=True)
    table.add_column("Region")
    table.add_column("Observations", justify="right")
    table.add_column("Dirtiest hour", justify="right")
    table.add_column("Cleanest hour", justify="right")
    table.add_column("Ratio", justify="right")
    table.add_column("≥3x claim")

    for result in results:
        swing = result.swing
        if swing is None:
            table.add_row(result.region, f"{result.observations:,}", "—", "—", "—", "—")
            continue
        verdict = (
            "[green]holds[/green]" if swing.meets_synopsis_claim else "[yellow]does not[/yellow]"
        )
        table.add_row(
            result.region,
            f"{result.observations:,}",
            f"{swing.max_hour:02d}:00 — {swing.max_mean:.1f}",
            f"{swing.min_hour:02d}:00 — {swing.min_mean:.1f}",
            f"[bold]{swing.ratio:.2f}x[/bold]",
            verdict,
        )
    console.print(table)

    for result in results:
        if result.swing is not None:
            console.print(f"\n[bold]{result.region}[/bold]: {result.swing.as_sentence()}")
        if result.within_day is not None:
            # A different question, stated as such. Not a second attempt at the
            # synopsis claim — the verdict above stands.
            console.print(
                f"  Median [bold]within-day[/bold] swing: "
                f"[bold]{result.within_day.median:.2f}x[/bold] "
                f"(IQR {result.within_day.p25:.2f}x to {result.within_day.p75:.2f}x, "
                f"{result.within_day.days:,} complete days). This is what a scheduler "
                "with a day of slack can act on; the ratio above is what the synopsis "
                "claim is judged against."
            )
        if result.excluded_estimated:
            # Stated rather than silently applied: excluding modelled values changes
            # the number, so the reader is told it happened and by how much.
            console.print(
                f"  [dim]{result.excluded_estimated:,} modelled observation(s) excluded "
                "(is_estimated=True) — figures use settled values only.[/dim]"
            )

    console.print(f"\n{len(figures)} figure(s) written:")
    for path in figures:
        console.print(f"  • {path}")
    console.print(f"summary merged into [bold]{summary}[/bold]")

    if len(results) == 1:
        console.print(
            "\n[yellow]Only one region has data, so region_comparison.png cannot yet make "
            "its point — RESULTS-CONTRACT §1 calls it the most important motivation figure. "
            "Needs a second region (blocker B2).[/yellow]"
        )
