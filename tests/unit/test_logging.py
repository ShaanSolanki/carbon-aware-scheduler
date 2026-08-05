"""Structured logging and correlation ids (T0.2, CONVENTIONS §6).

The correlation id is what makes the decision log usable as thesis evidence: it
is how everything one scheduler tick did gets pulled out of a shared log.
"""

import contextlib
import io
import json

import pytest

from cas.core.logging import (
    configure_logging,
    correlation_scope,
    get_correlation_id,
    get_job_id,
    get_logger,
    job_scope,
    new_correlation_id,
)


class TestCorrelationScope:
    def test_no_id_outside_a_scope(self):
        assert get_correlation_id() is None

    def test_scope_binds_and_then_restores(self):
        with correlation_scope("abc123") as bound:
            assert bound == "abc123"
            assert get_correlation_id() == "abc123"
        assert get_correlation_id() is None

    def test_scope_generates_an_id_when_not_given_one(self):
        with correlation_scope() as bound:
            assert bound
            assert get_correlation_id() == bound

    def test_nested_scopes_restore_the_outer_value(self):
        # An API request that triggers a nested operation must not lose its own
        # id when the inner one finishes.
        with correlation_scope("outer"):
            with correlation_scope("inner"):
                assert get_correlation_id() == "inner"
            assert get_correlation_id() == "outer"

    def test_id_is_restored_even_when_the_body_raises(self):
        with pytest.raises(RuntimeError), correlation_scope("boom"):
            raise RuntimeError("failure inside the scope")
        assert get_correlation_id() is None

    def test_generated_ids_are_distinct(self):
        assert len({new_correlation_id() for _ in range(100)}) == 100


class TestJobScope:
    def test_job_id_binds_and_restores(self):
        assert get_job_id() is None
        with job_scope("j-42"):
            assert get_job_id() == "j-42"
        assert get_job_id() is None


class TestRenderedOutput:
    def test_prod_output_is_json_carrying_both_ids(self, capsys):
        configure_logging(env="prod", level="INFO")
        with correlation_scope("corr-1"), job_scope("j-7"):
            get_logger("test").info("scheduled", slot="2026-03-15T02:00:00Z", intensity_gco2_kwh=88)

        line = capsys.readouterr().err.strip().splitlines()[-1]
        event = json.loads(line)
        assert event["event"] == "scheduled"
        assert event["correlation_id"] == "corr-1"
        assert event["job_id"] == "j-7"
        assert event["level"] == "info"
        # The decision's reason travels with it — this is the evidence trail.
        assert event["intensity_gco2_kwh"] == 88
        assert "timestamp" in event

    def test_ids_are_absent_rather_than_null_outside_a_scope(self, capsys):
        configure_logging(env="prod", level="INFO")
        get_logger("test").info("startup")
        event = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert "correlation_id" not in event
        assert "job_id" not in event

    def test_explicit_value_is_not_overwritten_by_the_ambient_one(self, capsys):
        # Replay and backfill re-log historical events; an explicitly passed id
        # must survive.
        configure_logging(env="prod", level="INFO")
        with correlation_scope("ambient"):
            get_logger("test").info("replayed", correlation_id="original")
        event = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert event["correlation_id"] == "original"

    def test_level_filtering_drops_quieter_lines(self, capsys):
        configure_logging(env="prod", level="WARNING")
        logger = get_logger("test")
        logger.info("should not appear")
        logger.warning("degraded but handled")
        err = capsys.readouterr().err
        assert "should not appear" not in err
        assert "degraded but handled" in err

    def test_dev_output_is_not_json(self, capsys):
        configure_logging(env="test", level="INFO")
        get_logger("test").info("human readable")
        line = capsys.readouterr().err.strip().splitlines()[-1]
        assert "human readable" in line
        with pytest.raises(json.JSONDecodeError):
            json.loads(line)

    def test_exception_info_is_serialised_in_json_mode(self, capsys):
        configure_logging(env="prod", level="INFO")
        try:
            raise ValueError("underlying cause")
        except ValueError:
            get_logger("test").exception("dispatch failed")
        event = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert "underlying cause" in event["exception"]


class TestStreamResolution:
    """Regression: the output stream is resolved per line, not at configure time.

    `WriteLoggerFactory(file=sys.stderr)` bound the stream when
    `configure_logging` ran, so every logger held that exact object. Anything that
    later replaced it — pytest's capture, a redirect, a reloaded worker — left the
    logger writing to a closed file, and the *next log call raised*. That turns the
    observability layer into a source of outages, and it is silent until it isn't:
    found when an `INFO` line from the source registry crashed a unit test that had
    nothing to do with logging.
    """

    def test_a_stream_swapped_after_configuration_still_receives_lines(self, capsys):
        configure_logging(env="prod", level="INFO")
        get_logger("test").info("before the swap")

        replacement = io.StringIO()
        with contextlib.redirect_stderr(replacement):
            get_logger("test").info("after the swap")

        assert "after the swap" in replacement.getvalue()
        # And nothing leaked back to the original stream.
        assert "after the swap" not in capsys.readouterr().err

    def test_logging_to_a_closed_stream_is_the_failure_being_prevented(self):
        # Proves the mechanism rather than trusting it: a logger built once and
        # reused would hold `closed`, and the second call would raise.
        configure_logging(env="prod", level="INFO")
        closed = io.StringIO()
        closed.close()

        with contextlib.redirect_stderr(closed), pytest.raises(ValueError, match="closed file"):
            get_logger("test").info("into the void")

        survivor = io.StringIO()
        with contextlib.redirect_stderr(survivor):
            get_logger("test").info("still working")
        assert "still working" in survivor.getvalue()
