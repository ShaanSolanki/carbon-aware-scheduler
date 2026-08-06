"""`cas bench solver` (T3.8).

Measures the solver against the synopsis' p95 < 2s target and writes the JSON the thesis
cites.

**Exits non-zero when the target is missed.** The alternative — printing a number and
returning 0 — is how a slower system ships while the thesis still claims 2 seconds. A
failing exit code makes the gap something a person has to look at and decide about, which
is what the stop-and-report rule in the task spec asks for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from cas.core.logging import configure_logging, get_logger
from cas.schedule.bench import (
    DEFAULT_HEADROOM,
    DEFAULT_RUNS,
    DEFAULT_SEED,
    P95_TARGET_S,
    run_benchmark,
    sweep_headroom,
    write_report,
    write_sweep,
)

log = get_logger(__name__)

DEFAULT_REPORT = Path("eval/reports/bench/solver.json")
DEFAULT_SWEEP_REPORT = Path("eval/reports/bench/solver_headroom_sweep.json")


def register(app: typer.Typer) -> None:
    bench_app = typer.Typer(name="bench", help="Performance benchmarks.", no_args_is_help=True)
    bench_app.command("solver")(solver)
    bench_app.command("sweep")(sweep)
    app.add_typer(bench_app, name="bench")


def solver(
    jobs: Annotated[int, typer.Option(min=1, help="Queue size to solve.")] = 500,
    slots: Annotated[int, typer.Option(min=1, help="Horizon length, in 1h slots.")] = 48,
    runs: Annotated[
        int, typer.Option(min=1, help="Scenarios to solve. Each gets its own seed.")
    ] = DEFAULT_RUNS,
    seed: Annotated[
        int, typer.Option(help="Base seed. Fixed so runs are comparable.")
    ] = DEFAULT_SEED,
    time_limit_s: Annotated[
        float, typer.Option(min=0.01, help="Per-solve budget passed to CP-SAT.")
    ] = P95_TARGET_S,
    headroom: Annotated[
        float,
        typer.Option(min=1.0, help="Cluster capacity as a multiple of mean demand."),
    ] = DEFAULT_HEADROOM,
    workers: Annotated[
        int | None, typer.Option(help="Search workers. Defaults to cpu_count - 1.")
    ] = None,
    out: Annotated[Path, typer.Option(help="Where to write the JSON report.")] = DEFAULT_REPORT,
) -> None:
    """Benchmark the CP-SAT solve and write p50/p95/p99 to a report."""
    configure_logging()

    result = run_benchmark(
        jobs=jobs,
        slots=slots,
        runs=runs,
        seed=seed,
        time_limit_s=time_limit_s,
        workers=workers,
        headroom=headroom,
    )
    path = write_report(result, out)

    typer.echo(f"jobs={result.jobs} slots={result.slots} runs={result.runs} seed={result.seed}")
    typer.echo(
        f"workers={result.workers} time_limit={result.time_limit_s}s headroom={result.headroom}x"
    )
    typer.echo(
        f"variables={result.variables} (unpruned {result.variables_unpruned}, "
        f"pruning removed {result.pruning_ratio:.1%})"
    )
    typer.echo(f"statuses={result.statuses} usable={result.usable_runs}/{result.runs}")
    typer.echo(
        f"p50={result.p50_s:.3f}s  p95={result.p95_s:.3f}s  "
        f"p99={result.p99_s:.3f}s  max={result.max_s:.3f}s"
    )
    typer.echo(f"report: {path}")

    if result.meets_target:
        typer.echo(f"PASS: p95 {result.p95_s:.3f}s <= {P95_TARGET_S}s target")
        return

    # Non-zero, deliberately. See the module docstring.
    typer.echo(
        f"FAIL: p95 {result.p95_s:.3f}s exceeds the {P95_TARGET_S}s target.\n"
        "Apply the T3.8 remedies in order, re-measuring after each: tighter pruning, "
        "symmetry breaking on identical jobs, a coarser far horizon, then objective "
        "and bound tightening. If it is still unreachable, stop and report the measured "
        "number rather than shipping a slower system against a 2s claim.",
        err=True,
    )
    raise typer.Exit(code=1)


def sweep(
    jobs: Annotated[int, typer.Option(min=1)] = 500,
    slots: Annotated[int, typer.Option(min=1)] = 48,
    runs: Annotated[int, typer.Option(min=1, help="Scenarios per headroom level.")] = 5,
    seed: Annotated[int, typer.Option()] = DEFAULT_SEED,
    out: Annotated[Path, typer.Option()] = DEFAULT_SWEEP_REPORT,
) -> None:
    """Measure the 2s target across capacity pressures.

    The headline p95 turns out to depend almost entirely on how full the cluster is, so
    this is the measurement that actually answers "is the scheduler fast enough" — and it
    is what belongs in the thesis beside the single number.
    """
    configure_logging()
    results = sweep_headroom(jobs=jobs, slots=slots, runs=runs, seed=seed)

    typer.echo(f"{'headroom':>10}  {'usable':>8}  {'p95':>8}  statuses")
    for result in results:
        typer.echo(
            f"{result.headroom:>9.1f}x  {result.usable_runs:>3}/{result.runs:<4}  "
            f"{result.p95_s:>7.3f}s  {result.statuses}"
        )

    write_sweep(results, out)
    typer.echo(f"report: {out}")

    passing = [r.headroom for r in results if r.meets_target]
    if passing:
        typer.echo(f"The {P95_TARGET_S}s target holds at {min(passing):.1f}x headroom and above.")
    else:
        typer.echo("The target held at no measured headroom level.", err=True)
        raise typer.Exit(code=1)
