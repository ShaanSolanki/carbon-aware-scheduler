"""`cas eval …` — the evaluation commands behind the results chapter (Phase 6)."""

from __future__ import annotations

import json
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
