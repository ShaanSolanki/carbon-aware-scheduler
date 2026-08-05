"""`cas` command entry point.

Subcommands are registered by the task that implements them, so the help output
never advertises something that does not work yet.
"""

import typer

from cas import __version__
from cas.cli import backfill_cmd, profile_cmd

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


if __name__ == "__main__":
    app()
