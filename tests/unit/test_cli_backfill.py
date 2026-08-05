"""`cas backfill` wiring and argument handling (T1.5).

The engine is tested against a real database elsewhere. What is worth testing here
is the layer that engine sits behind: that the command is actually **wired into**
`cas`, that its flags exist, and that a bad date is rejected before anything
connects.

**Assertions introspect the command tree rather than scraping `--help`.** The first
version of this file searched the rendered help text for flag names, which passed
locally and failed in CI: rich lays help out to the terminal width, so at the
runner's 80 columns the option names were wrapped and interleaved with ANSI escapes.
That was a test of rich's renderer, not of our wiring — and a fragile one. The
command tree is the thing we actually control.

No database is touched: every case below fails or exits before a connection is
attempted, which is itself part of what is being checked.
"""

from typing import Any

from typer.main import get_command
from typer.testing import CliRunner

from cas.cli.main import app

runner = CliRunner()


def command_tree() -> Any:
    """The click group `cas` compiles to.

    Duck-typed rather than `isinstance(..., click.Group)`: Typer returns its own
    `TyperGroup`, and asserting on the concrete class would be testing Typer's
    internals. What matters is that `cas` still dispatches subcommands at all —
    Typer collapses a single-command app into that command, so this is the thing
    that would silently break.
    """
    group = get_command(app)
    assert hasattr(group, "commands"), "cas must stay a group, or subcommands vanish"
    return group


def flags_of(name: str) -> set[str]:
    command = command_tree().commands[name]
    return {opt for param in command.params for opt in param.opts}


class TestWiring:
    def test_the_command_is_registered(self):
        # Guards the `register(app)` call in cli.main — easy to lose in a merge, and
        # its absence would only show up as a missing command at runtime.
        assert "backfill" in command_tree().commands

    def test_version_still_dispatches_alongside_it(self):
        # Typer collapses a single-command app into that command (T0.1). Adding more
        # commands is exactly when that behaviour changes, so re-check it.
        result = runner.invoke(app, ["version"])

        assert result.exit_code == 0

    def test_every_documented_flag_exists(self):
        assert {
            "--region",
            "--start",
            "--end",
            "--resume",
            "--chunk-days",
            "--delay",
            "--weather",
        } <= flags_of("backfill")

    def test_region_start_and_end_are_required(self):
        # Not defaults: a backfill that silently picked its own range would quietly
        # fetch the wrong two years.
        params = {param.name: param for param in command_tree().commands["backfill"].params}

        assert params["region"].required
        assert params["start"].required
        assert params["end"].required

    def test_resume_defaults_to_off(self):
        # `--resume` skips completed chunks, so defaulting it on would make a
        # deliberate re-fetch impossible to ask for.
        params = {param.name: param for param in command_tree().commands["backfill"].params}

        assert params["resume"].default is False


class TestArgumentValidation:
    def test_a_malformed_date_is_rejected_before_anything_connects(self):
        result = runner.invoke(
            app, ["backfill", "--region", "UK", "--start", "01-01-2023", "--end", "2023-02-01"]
        )

        assert result.exit_code != 0
        assert "YYYY-MM-DD" in result.output

    def test_a_missing_required_option_is_rejected(self):
        result = runner.invoke(app, ["backfill", "--region", "UK"])

        assert result.exit_code != 0

    def test_a_zero_chunk_width_is_rejected_by_the_parser(self):
        # `min=1` on the option, so this never reaches the planner's own guard.
        result = runner.invoke(
            app,
            [
                "backfill",
                "--region",
                "UK",
                "--start",
                "2023-01-01",
                "--end",
                "2023-02-01",
                "--chunk-days",
                "0",
            ],
        )

        assert result.exit_code != 0

    def test_a_negative_delay_is_rejected(self):
        result = runner.invoke(
            app,
            [
                "backfill",
                "--region",
                "UK",
                "--start",
                "2023-01-01",
                "--end",
                "2023-02-01",
                "--delay",
                "-1",
            ],
        )

        assert result.exit_code != 0
