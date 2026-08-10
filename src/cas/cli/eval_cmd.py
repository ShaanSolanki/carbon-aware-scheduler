"""`cas eval …` — the evaluation commands behind the results chapter (Phase 6)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import typer

from cas.eval.trace import DEFAULT_START, TRACE_VERSION, write

DEFAULT_TRACE = Path("eval/traces") / f"{TRACE_VERSION}.json"


def register(app: typer.Typer) -> None:
    @app.command("trace")
    def trace(
        out: Path = typer.Option(DEFAULT_TRACE, "--out"),
        days: int = typer.Option(7, "--days"),
        jobs_per_day: int = typer.Option(120, "--jobs-per-day"),
    ) -> None:
        """Regenerate the committed workload trace.

        Deterministic: same arguments produce a byte-identical file, so re-running this
        after a checkout must leave `git status` clean. If it does not, the distribution
        changed and the trace needs a new version name — the committed numbers were derived
        from the old one.
        """
        summary = write(out, start=DEFAULT_START, days=days, jobs_per_day=jobs_per_day)
        typer.echo(f"wrote {out}")
        typer.echo(json.dumps(summary, indent=2))


DEFAULT_INPUTS = Path("eval/replay")


def register_replay(app: typer.Typer) -> None:
    """`cas eval snapshot` and `cas eval replay`."""

    @app.command("snapshot")
    def snapshot(
        region: str = typer.Option("UK", "--region"),
        days: int = typer.Option(7, "--days"),
        out: Path = typer.Option(None, "--out"),
    ) -> None:
        """Freeze observed intensity and per-hour forecast snapshots for the trace window.

        Needs the database and a trained model. Run once; the replay then reads the file
        and needs neither, which is what makes a committed result reproducible after the
        model is retrained.
        """
        import asyncio

        from cas.core.db import create_engine, create_session_factory
        from cas.core.settings import load_settings
        from cas.eval.snapshot import build, write
        from cas.eval.trace import DEFAULT_START
        from cas.forecast.service import ForecastService, registry_from_settings

        target = out or DEFAULT_INPUTS / f"inputs_{region}.json"

        async def go() -> dict[str, object]:
            settings = load_settings()
            engine = create_engine(settings)
            factory = create_session_factory(engine)
            try:
                service = ForecastService(
                    registry=registry_from_settings(settings.forecast.model_dir),
                    session_factory=factory,
                    ttl_s=0,
                    collect_interval_s=settings.sources.collect_interval_s,
                )
                return await build(
                    session_factory=factory,
                    forecast=service,
                    region=region,
                    start=DEFAULT_START,
                    end=DEFAULT_START + timedelta(days=days),
                )
            finally:
                await engine.dispose()

        document = asyncio.run(go())
        write(target, document)
        typer.echo(f"wrote {target}")
        typer.echo(json.dumps(document["counts"], indent=2))

    @app.command("replay")
    def replay(
        trace_path: Path = typer.Option(DEFAULT_TRACE, "--trace"),
        region: str = typer.Option("UK", "--region"),
        arm: str = typer.Option("both", "--scheduler", help="fcfs, carbon or both."),
        inputs_path: Path = typer.Option(None, "--inputs"),
        headroom: float = typer.Option(
            None,
            "--headroom",
            help=(
                "Multiplier on peak run-on-arrival demand when sizing the cluster. "
                "Defaults to 1.0, at which the FCFS baseline never queues. Varying this "
                "is T6.5's job, not a way to improve a result."
            ),
        ),
        out: Path = typer.Option(None, "--out"),
    ) -> None:
        """Replay the trace through one or both schedulers and write the metrics."""
        from cas.core.settings import load_settings
        from cas.eval.replay import (
            PEAK_HEADROOM,
            ReplayInputs,
            capacity_for,
            compare,
            run_carbon,
            run_fcfs,
        )
        from cas.eval.trace import load

        settings = load_settings()
        inputs = ReplayInputs.load(inputs_path or DEFAULT_INPUTS / f"inputs_{region}.json")
        trace = load(trace_path)
        capacity = capacity_for(trace, headroom=headroom or PEAK_HEADROOM)
        typer.echo(
            f"cluster: {capacity.cores} cores, {capacity.mem_gb} GB "
            f"({headroom or PEAK_HEADROOM:g}x peak run-on-arrival demand)"
        )

        results = {}
        if arm in {"fcfs", "both"}:
            results["fcfs"] = run_fcfs(
                trace,
                inputs,
                scheduler=settings.scheduler,
                energy=settings.energy,
                capacity=capacity,
            )
        if arm in {"carbon", "both"}:
            results["carbon"] = run_carbon(
                trace,
                inputs,
                scheduler=settings.scheduler,
                energy=settings.energy,
                guard=settings.guard,
                capacity=capacity,
            )

        for name, result in results.items():
            typer.echo(f"\n[{name}]")
            typer.echo(json.dumps(result.metrics, indent=2))

        if len(results) == 2:
            table = compare(results["fcfs"], results["carbon"])
            typer.echo("\n[comparison]")
            typer.echo(json.dumps(table, indent=2))
            target = out or Path("eval/reports/scheduling") / f"results_{region}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(
                    {
                        "comparison": table,
                        "fcfs": results["fcfs"].metrics,
                        "carbon": results["carbon"].metrics,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            typer.echo(f"\nwrote {target}")
