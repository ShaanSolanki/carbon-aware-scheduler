"""`cas profile refresh` — rebuild the seasonal fallback (T1.6).

    cas profile refresh --region UK

Exists so that "refreshed nightly" (ARCHITECTURE §11) is something an operator or a
cron entry can actually do, rather than a property the code merely claims. Phase 4
schedules it; until then it is run by hand after a backfill.

The exit code is the contract: **non-zero if the profile came out empty**, because a
region whose fallback tier does not exist has no degradation path at all, and that
should fail a deploy check rather than be discovered during an outage.
"""

from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.table import Table

from cas.core.db import create_engine, create_session_factory, session_scope
from cas.core.logging import configure_logging
from cas.core.settings import load_settings
from cas.data.profile import MIN_SAMPLES, load_profile, refresh_profile

console = Console()


def register(app: typer.Typer) -> None:
    """Attach the `profile` sub-app."""
    profile_app = typer.Typer(
        name="profile", help="Seasonal fallback profile (ARCHITECTURE §11).", no_args_is_help=True
    )

    @profile_app.command("refresh")
    def refresh(
        region: str = typer.Option(..., "--region", help="Region code, e.g. UK."),
        min_samples: int = typer.Option(
            MIN_SAMPLES,
            "--min-samples",
            min=1,
            help="Minimum observations per (month, day_type, hour) bucket.",
        ),
    ) -> None:
        """Recompute the seasonal profile for a region from stored history."""
        raise typer.Exit(code=asyncio.run(_refresh(region=region, min_samples=min_samples)))

    app.add_typer(profile_app)


async def _refresh(*, region: str, min_samples: int) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    engine = create_engine(settings)
    try:
        factory = create_session_factory(engine)
        async with session_scope(factory) as session:
            buckets = await refresh_profile(session, region, min_samples=min_samples)
        async with session_scope(factory) as session:
            profile = await load_profile(session, region)
    finally:
        await engine.dispose()

    if not buckets:
        console.print(
            f"[red]No profile could be built for {region}.[/red] "
            f"No (month, day_type, hour) bucket has {min_samples}+ observations. "
            "Run `cas backfill` first."
        )
        # Non-zero: a region with no fallback tier has no degradation path.
        return 1

    counts = [point.sample_count for point in profile.points.values()]
    means = [point.mean_gco2_kwh for point in profile.points.values()]

    table = Table(title=f"Seasonal profile — {region}", show_header=True)
    table.add_column("Property")
    table.add_column("Value", justify="right")
    table.add_row("buckets", f"{buckets:,}")
    table.add_row("of a possible", f"{12 * 2 * 24:,}")
    table.add_row("samples per bucket (min / median / max)", _spread(counts))
    table.add_row("mean gCO₂/kWh (min / median / max)", _spread(means, precision=1))
    table.add_row(
        "built from",
        "[yellow]derived values[/yellow]"
        if profile.built_from_estimated
        else "settled observations",
    )
    console.print(table)

    if buckets < 12 * 2 * 24:
        # Not an error: a year of history cannot populate every bucket, and saying
        # so is more useful than a silent partial profile.
        console.print(
            f"[yellow]{12 * 2 * 24 - buckets} bucket(s) have too little history and will "
            "not be served — the provider omits those slots rather than inventing them."
            "[/yellow]"
        )
    return 0


def _spread(values: list[float] | list[int], *, precision: int = 0) -> str:
    ordered = sorted(values)
    median = ordered[len(ordered) // 2]
    return " / ".join(f"{value:,.{precision}f}" for value in (ordered[0], median, ordered[-1]))
