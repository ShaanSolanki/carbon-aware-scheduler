"""Operator entry points, exposed as the `cas` command.

Commands are added by the task that implements the behaviour behind them, so
that no command exists before it works: `collect` and `backfill` with M1,
`train` with M2, `replay` with M10, `serve` with the API.
"""
