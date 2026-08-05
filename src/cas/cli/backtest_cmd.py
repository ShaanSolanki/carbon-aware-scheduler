"""`cas backtest` — evaluate the model against every baseline (T2.4).

    cas backtest --region UK --model artifacts/models/UK/full/<version>

Prints the RESULTS-CONTRACT §2 table, writes `metrics.json`, `mae_by_horizon.png` and
`calibration.png`, and **exits non-zero only if calibration fails**.

That exit code is deliberate. Losing to a baseline is a *finding* to be reported
(CONVENTIONS §10.2 — do not tune the experiment until it agrees with the proposal); a
mis-calibrated interval is a *defect*, because the Safety Guard derives its margin
from the quantile spread. So accuracy is printed and calibration is enforced.

`--eval-start` defaults to the model's own `train_end`, which is the correct boundary
and two days later than the `--end` a caller passed to `cas train`.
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
from cas.forecast import conformal
from cas.forecast import report as forecast_report
from cas.forecast.backtest import (
    DEFAULT_ISSUE_STRIDE_H,
    MODEL_NAME,
    REPORTED_HORIZONS,
    BacktestReport,
    run_backtest,
)
from cas.forecast.eval_figures import render_all
from cas.forecast.model import ModelMetadata, QuantileModels, load

console = Console()

DEFAULT_OUT_DIR = Path("eval/reports/forecast")


def _parse_day(value: str, *, name: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def register(app: typer.Typer) -> None:
    """Attach `cas backtest`."""

    @app.command()
    def backtest(
        region: str = typer.Option(..., "--region", help="Region code, e.g. UK."),
        model: Path = typer.Option(..., "--model", help="A saved model directory."),
        eval_start: str | None = typer.Option(
            None,
            "--eval-start",
            help="Defaults to the model's train_end, which is the correct boundary.",
        ),
        eval_end: str | None = typer.Option(
            None, "--eval-end", help="Exclusive (YYYY-MM-DD). Defaults to the newest observation."
        ),
        issue_stride_h: int = typer.Option(
            DEFAULT_ISSUE_STRIDE_H, "--issue-stride-h", min=1, help="Hours between issue times."
        ),
        out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir", help="Where artifacts go."),
    ) -> None:
        """Walk-forward backtest with the calibration gate."""
        raise typer.Exit(
            code=asyncio.run(
                _backtest(
                    region=region,
                    model_dir=model,
                    eval_start=_parse_day(eval_start, name="--eval-start") if eval_start else None,
                    eval_end=_parse_day(eval_end, name="--eval-end") if eval_end else None,
                    issue_stride_h=issue_stride_h,
                    out_dir=out_dir,
                )
            )
        )


async def _backtest(  # Mirrors the command's flags.
    *,
    region: str,
    model_dir: Path,
    eval_start: datetime | None,
    eval_end: datetime | None,
    issue_stride_h: int,
    out_dir: Path,
) -> int:
    settings = load_settings()
    configure_logging(env=settings.env, level=settings.log_level)

    try:
        boosters, metadata = load(model_dir)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    models = QuantileModels(
        region=metadata.region, variant=metadata.variant, boosters=boosters, metadata=metadata
    )
    start = eval_start or datetime.fromisoformat(metadata.train_end)
    _announce(metadata, start, eval_start is None)

    engine = create_engine(settings)
    try:
        async with session_scope(create_session_factory(engine)) as session:
            end = eval_end or await _newest_observation(session, region)
            if end is None:
                console.print(f"[red]No observations stored for {region}.[/red]")
                return 1
            with console.status("running the walk-forward backtest…"):
                report = await run_backtest(
                    session,
                    models=models,
                    region=region,
                    eval_start=start,
                    eval_end=end,
                    issue_stride_h=issue_stride_h,
                )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2
    finally:
        await engine.dispose()

    figures = render_all(report, out_dir)
    metrics_path = report.write(out_dir / "metrics.json")
    # Written every run, so the prose and the numbers cannot drift apart — and so the
    # §5.1 official-forecast framing exists while the numbers are fresh rather than being
    # composed at thesis time (T2.7).
    report_path = forecast_report.write(report, out_dir)
    _render(report, figures, metrics_path)
    console.print(f"report  → [bold]{report_path}[/bold]")

    # Persist the adjustment beside the model **only when the gate passes**. Storing a
    # calibration that failed its own check would make inference serve an interval the
    # evaluation rejected — and it would do so silently, which is worse than serving the
    # raw one and saying so (T2.5).
    adjustment = report.conformal
    if report.passed and adjustment is not None:
        path = conformal.save(adjustment, model_dir)
        console.print(f"\ncalibration → [bold]{path}[/bold]  [dim](inference now serves it)[/dim]")
    elif adjustment is not None:
        console.print(
            "\n[yellow]Calibration not saved: the gate did not pass, so inference keeps "
            "serving the raw interval rather than one this run could not vouch for.[/yellow]"
        )

    # Calibration is the only gate. Accuracy is a result.
    return 0 if report.passed else 1


async def _newest_observation(session: object, region: str) -> datetime | None:
    from sqlalchemy import func, select

    from cas.core.tables import CarbonIntensityRow
    from cas.core.timeutil import ensure_utc

    stmt = select(func.max(CarbonIntensityRow.ts)).where(CarbonIntensityRow.region == region)
    newest = (await session.execute(stmt)).scalar_one_or_none()  # type: ignore[attr-defined]
    return None if newest is None else ensure_utc(newest)


def _announce(metadata: ModelMetadata, start: datetime, defaulted: bool) -> None:
    console.print(
        f"Model [bold]{metadata.variant}[/bold], seed [bold]{metadata.seed}[/bold], "
        f"trained on {metadata.rows:,} rows up to [bold]{metadata.train_end[:16]}[/bold]"
    )
    if defaulted:
        console.print(
            "[dim]Evaluating from the model's train_end — two days later than the --end "
            "passed to `cas train`, because labels extend 48h past the last issue.[/dim]"
        )
    console.print(f"Evaluation starts [bold]{start.isoformat()[:16]}[/bold]\n")


def _render(report: BacktestReport, figures: list[Path], metrics: Path) -> None:
    table = Table(title=f"Forecast error — {report.region} (MAE, gCO₂eq/kWh)", show_header=True)
    table.add_column("Forecaster")
    for horizon in REPORTED_HORIZONS:
        table.add_column(f"{horizon}h", justify="right")
    table.add_column("all horizons", justify="right")
    table.add_column("targets covered", justify="right")

    # Our model first, then baselines by overall MAE — the reading order a reviewer
    # wants rather than dictionary order.
    ordering = sorted(
        report.forecasters.values(),
        key=lambda m: (m.name != MODEL_NAME, m.mae),
    )
    for metrics_row in ordering:
        cells = []
        for horizon in REPORTED_HORIZONS:
            point = metrics_row.by_horizon.get(horizon)
            cells.append(f"{point.mae:.1f}" if point else "—")
        name = metrics_row.name
        label = f"[bold]{name}[/bold]" if name == MODEL_NAME else name
        table.add_row(
            label,
            *cells,
            f"{metrics_row.mae:.1f}",
            f"{metrics_row.coverage_of_targets:.0%}",
        )
    console.print(table)

    # --- the declared success criterion --------------------------------
    console.print("\n[bold]Declared criterion (RESULTS-CONTRACT §2):[/bold] beat persistence and")
    console.print("seasonal-average at all three horizons.")
    for baseline in ("persistence", "seasonal_average"):
        verdicts = []
        for horizon in REPORTED_HORIZONS:
            won = report.beats(baseline, horizon)
            verdicts.append(
                f"{horizon}h "
                + ("[green]✔[/green]" if won else "[red]✘[/red]" if won is False else "—")
            )
        console.print(f"  vs {baseline}: " + "   ".join(verdicts))

    official = report.forecasters.get("official")
    if official is None or official.n == 0:
        console.print(
            "\n[yellow]The official grid forecast could not be evaluated: no stored issues "
            "in this window. The UK API publishes no historical forecast archive, so that "
            "baseline only accumulates while a collector runs (D-025). "
            "RESULTS-CONTRACT §5.1 requires the comparison, so this window must be "
            "reported as it is — not omitted.[/yellow]"
        )

    # --- the gate ------------------------------------------------------
    raw = report.calibration_raw
    cal = report.calibration
    if raw is not None and cal is not None:
        console.print("\n[bold]Calibration gate[/bold] (q10 to q90, nominal 80%)")
        # Both numbers, always. A conformal adjustment that silently replaced a bad
        # figure would hide the defect it exists to correct.
        raw_colour = "green" if raw.passed else "red"
        console.print(
            f"  raw model interval:  [{raw_colour}]{raw.coverage:.1%}[/{raw_colour}]"
            + ("" if raw.passed else "   [dim]← the defect[/dim]")
        )
        colour = "green" if cal.passed else "red"
        console.print(
            f"  conformal-adjusted:  [{colour}]{cal.coverage:.1%}[/{colour}]   "
            f"[{colour}]{'PASS' if cal.passed else 'FAIL'}[/{colour}]"
        )
        if report.conformal is not None:
            fitted = report.conformal
            console.print(
                f"  [dim]offsets: {fitted.lower_offset:+.1f} lower, "
                f"{fitted.upper_offset:+.1f} upper, fitted on "
                f"{fitted.calibration_n:,} held-out points[/dim]"
            )
        console.print(
            "  bands (adjusted): "
            + ", ".join(f"{key} {value:.1%}" for key, value in sorted(cal.bins.items()))
        )
        if not cal.passed:
            console.print(f"\n[red]{cal.verdict}[/red]")

    console.print(f"\nmetrics → [bold]{metrics}[/bold]")
    for path in figures:
        console.print(f"figure  → {path}")
