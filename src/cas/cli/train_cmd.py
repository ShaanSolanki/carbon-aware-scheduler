"""`cas train` — fit the forecast models (T2.3).

    cas train --region UK --start 2024-08-01 --end 2026-06-01 --seed 42

Trains both variants by default: `full` (with weather) and `no_weather`
(calendar+lags only). The second is not an afterthought — it is the degradation path
T2.5 falls back to when weather is unavailable, and it is the pessimistic bound for
the perfect-weather problem in D-024.

`--end` should stop **before** the window T2.4 evaluates over. The command prints a
reminder rather than enforcing it, because a deliberate full-history fit is a
legitimate thing to want for a production model; what is not legitimate is
accidentally evaluating on training data, so the reminder names the risk.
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
from cas.forecast.dataset import (
    DEFAULT_ISSUE_STRIDE_H,
    DEFAULT_MAX_HORIZON_H,
    DEFAULT_TARGET_STRIDE_H,
    build_dataset,
)
from cas.forecast.model import (
    VARIANT_FULL,
    VARIANT_NO_WEATHER,
    QuantileModels,
    save,
    train,
    version_for,
)

console = Console()

DEFAULT_MODEL_DIR = Path("artifacts/models")


def _parse_day(value: str, *, name: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def register(app: typer.Typer) -> None:
    """Attach `cas train`."""

    @app.command()
    def train_cmd(  # Named to avoid shadowing the imported `train`.
        region: str = typer.Option(..., "--region", help="Region code, e.g. UK."),
        start: str = typer.Option(..., "--start", help="First issue time (YYYY-MM-DD)."),
        end: str = typer.Option(..., "--end", help="Exclusive last issue time (YYYY-MM-DD)."),
        seed: int = typer.Option(42, "--seed", help="Recorded in metadata; pins reproducibility."),
        issue_stride_h: int = typer.Option(
            DEFAULT_ISSUE_STRIDE_H, "--issue-stride-h", min=1, help="Hours between issue times."
        ),
        target_stride_h: int = typer.Option(
            DEFAULT_TARGET_STRIDE_H, "--target-stride-h", min=1, help="Hours between targets."
        ),
        max_horizon_h: int = typer.Option(
            DEFAULT_MAX_HORIZON_H, "--max-horizon-h", min=1, help="Longest horizon to train for."
        ),
        model_dir: Path = typer.Option(DEFAULT_MODEL_DIR, "--model-dir", help="Artifact root."),
        variants: bool = typer.Option(
            True,
            "--both-variants/--full-only",
            help="Also train the calendar+lag-only variant used by the degradation path.",
        ),
    ) -> None:
        """Train quantile forecast models and write versioned artifacts."""
        raise typer.Exit(
            code=asyncio.run(
                _train(
                    region=region,
                    start=_parse_day(start, name="--start"),
                    end=_parse_day(end, name="--end"),
                    seed=seed,
                    issue_stride_h=issue_stride_h,
                    target_stride_h=target_stride_h,
                    max_horizon_h=max_horizon_h,
                    model_dir=model_dir,
                    both_variants=variants,
                )
            )
        )

    # Typer takes the command name from the function; rename it back.
    train_cmd.__name__ = "train"


async def _train(  # Mirrors the command's flags.
    *,
    region: str,
    start: datetime,
    end: datetime,
    seed: int,
    issue_stride_h: int,
    target_stride_h: int,
    max_horizon_h: int,
    model_dir: Path,
    both_variants: bool,
) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    if end <= start:
        console.print(f"[red]--end ({end.date()}) must be after --start ({start.date()})[/red]")
        return 2

    console.print(
        f"Training [bold]{region}[/bold] on issues from [bold]{start.date()}[/bold] to "
        f"[bold]{end.date()}[/bold], seed [bold]{seed}[/bold]"
    )
    console.print(
        "[dim]Reminder: the backtest (T2.4) must evaluate on issue times after --end, "
        "or it is scoring the model on its own training data.[/dim]"
    )

    engine = create_engine(settings)
    trained: list[tuple[QuantileModels, Path]] = []
    try:
        factory = create_session_factory(engine)
        wanted = [VARIANT_FULL, VARIANT_NO_WEATHER] if both_variants else [VARIANT_FULL]

        for variant in wanted:
            with console.status(f"building the {variant} dataset…"):
                async with session_scope(factory) as session:
                    dataset = await build_dataset(
                        session,
                        region,
                        start=start,
                        end=end,
                        issue_stride_h=issue_stride_h,
                        target_stride_h=target_stride_h,
                        max_horizon_h=max_horizon_h,
                        include_weather=variant == VARIANT_FULL,
                    )

            if not dataset.rows:
                console.print(
                    f"[red]No training rows for {region}.[/red] "
                    "Run `cas backfill` and check `cas data quality` first."
                )
                return 1

            console.print(
                f"  {variant}: [bold]{len(dataset):,}[/bold] rows from "
                f"{len(set(dataset.issued_at)):,} issue times "
                f"({dataset.skipped_issues:,} issues skipped)"
            )

            with console.status(f"training {variant} (3 quantiles, single-threaded)…"):
                models = train(dataset, seed=seed, variant=variant)
                directory = save(models, model_dir, version_for(datetime.now(UTC), seed))
            trained.append((models, directory))
    finally:
        await engine.dispose()

    _summarise(trained)
    return 0


def _summarise(trained: list[tuple[QuantileModels, Path]]) -> None:
    table = Table(title="Trained models", show_header=True)
    table.add_column("Variant")
    table.add_column("Rows", justify="right")
    table.add_column("Best iterations (q10/q50/q90)", justify="right")
    table.add_column("Path")

    for models, directory in trained:
        best = models.metadata.best_iterations
        table.add_row(
            models.variant,
            f"{models.metadata.rows:,}",
            " / ".join(str(best.get(key, "—")) for key in ("q10", "q50", "q90")),
            str(directory),
        )
    console.print(table)

    console.print(
        "\n[dim]Each directory holds q10/q50/q90 model files and a metadata.json "
        "recording the seed, feature order, training range, hyperparameters, git sha "
        "and a SHA-256 per file — so any reported number can be traced back to the "
        "exact artifact that produced it.[/dim]"
    )
