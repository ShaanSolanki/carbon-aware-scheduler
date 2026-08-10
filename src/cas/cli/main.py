"""`cas` command entry point.

Subcommands are registered by the task that implements them, so the help output
never advertises something that does not work yet.
"""

import typer

from cas import __version__
from cas.cli import (
    advise_cmd,
    backfill_cmd,
    backtest_cmd,
    bench_cmd,
    eda_cmd,
    eval_cmd,
    k8s_cmd,
    profile_cmd,
    quality_cmd,
    run_cmd,
    submit_cmd,
    train_cmd,
)

app = typer.Typer(
    name="cas",
    help="Carbon-Aware Compute Scheduler — operator commands.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _root() -> None:
    """Group callback.

    Present so that Typer always keeps subcommand dispatch. Without it, an app
    holding exactly one command collapses into that command and `cas version`
    stops parsing — which would silently break again every time the command
    count passes through one.
    """


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


# Registered by the task that implements it, so `cas --help` never advertises a
# command that does not work.
backfill_cmd.register(app)
profile_cmd.register(app)
train_cmd.register(app)
backtest_cmd.register(app)
bench_cmd.register(app)
k8s_cmd.register(app)
advise_cmd.register(app)
run_cmd.register(app)
submit_cmd.register(app)

# `cas data …` is shared by more than one module, so the group is owned here. Two
# modules each creating their own `data` Typer would hand the second one's commands
# to a group nobody attached.
# `cas eval …` groups the Phase 6 experiments: trace generation, replay, and the runs
# behind the results chapter.
eval_app = typer.Typer(name="eval", help="Evaluation experiments (Phase 6).", no_args_is_help=True)
eval_cmd.register(eval_app)
eval_cmd.register_replay(eval_app)
eval_cmd.register_report(eval_app)
app.add_typer(eval_app, name="eval")

data_app = typer.Typer(
    name="data", help="Inspect the stored observation series.", no_args_is_help=True
)
quality_cmd.register(data_app)
eda_cmd.register(data_app)
app.add_typer(data_app, name="data")


if __name__ == "__main__":
    app()
