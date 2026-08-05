"""`cas backfill` argument handling (T1.5).

The engine is tested against a real database elsewhere. What is worth testing here
is the layer that engine sits behind: that the command is actually **wired into**
`cas`, that a bad date is rejected before anything connects, and that the exit code
means what a shell script would assume.

No database is touched — every case below fails or exits before a connection is
attempted, which is itself the property being checked.
"""

from typer.testing import CliRunner

from cas.cli.main import app

runner = CliRunner()


class TestWiring:
    def test_the_command_is_registered(self):
        # Guards the `register(app)` call in cli.main: `cas --help` must advertise
        # the command, and the module-level registration is easy to lose in a merge.
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "backfill" in result.stdout

    def test_version_still_dispatches_alongside_it(self):
        # Typer collapses a single-command app into that command (T0.1). Adding a
        # second command is exactly when that behaviour changes, so re-check it.
        result = runner.invoke(app, ["version"])

        assert result.exit_code == 0

    def test_help_documents_every_flag(self):
        result = runner.invoke(app, ["backfill", "--help"])

        assert result.exit_code == 0
        for flag in ("--region", "--start", "--end", "--resume", "--chunk-days", "--delay"):
            assert flag in result.stdout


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
