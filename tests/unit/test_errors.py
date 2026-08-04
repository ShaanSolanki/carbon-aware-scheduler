"""Error taxonomy (T0.2, CONVENTIONS §3)."""

import pytest

from cas.core.errors import (
    ALL_ERRORS,
    CASError,
    ConfigError,
    DispatchError,
    InfeasibleJobError,
    SolverError,
    SourceUnavailableError,
)


class TestTaxonomy:
    @pytest.mark.parametrize("error_cls", ALL_ERRORS)
    def test_every_error_inherits_the_base(self, error_cls):
        # A single base is what lets the API boundary render any domain failure
        # as problem+json without knowing each one.
        assert issubclass(error_cls, CASError)

    @pytest.mark.parametrize("error_cls", ALL_ERRORS)
    def test_every_error_declares_its_own_problem_type(self, error_cls):
        assert error_cls.problem_type != CASError.problem_type
        assert error_cls.problem_type.startswith("https://cas.io/problems/")

    def test_problem_types_are_unique(self):
        # A duplicated URI would make two different failures indistinguishable
        # to a client.
        types = [e.problem_type for e in ALL_ERRORS]
        assert len(types) == len(set(types))

    @pytest.mark.parametrize("error_cls", ALL_ERRORS)
    def test_every_error_has_a_sensible_http_status(self, error_cls):
        assert 400 <= error_cls.http_status <= 599


class TestProblemDocument:
    def test_shape_is_rfc7807(self):
        problem = InfeasibleJobError(
            "deadline precedes earliest possible completion",
            job_id="j-1",
            deadline="2026-03-15T10:00:00Z",
        ).as_problem()
        assert problem["type"] == "https://cas.io/problems/infeasible-job"
        assert problem["status"] == 422
        assert problem["detail"].startswith("deadline precedes")
        assert problem["context"] == {
            "job_id": "j-1",
            "deadline": "2026-03-15T10:00:00Z",
        }

    def test_context_is_omitted_when_empty(self):
        assert "context" not in SolverError("solver produced no plan").as_problem()

    def test_context_cannot_shadow_a_reserved_key(self):
        # Extensions are namespaced under "context" precisely so that a caller
        # passing status=... cannot rewrite the response status.
        problem = DispatchError("executor refused", status=200, type="spoofed").as_problem()
        assert problem["status"] == 502
        assert problem["type"] == "https://cas.io/problems/dispatch-error"


class TestTransience:
    def test_source_errors_are_transient_by_default(self):
        # Retry logic reads this flag rather than guessing from a status code.
        assert SourceUnavailableError("upstream 503").transient is True

    def test_permanent_source_errors_opt_out(self):
        err = SourceUnavailableError("upstream 404 for region ZZ", transient=False)
        assert err.transient is False
        assert err.as_problem()["context"] == {"transient": False}


class TestBasics:
    def test_detail_is_the_str_form(self):
        assert str(ConfigError("bad port")) == "bad port"

    def test_repr_includes_context_for_logs(self):
        assert "job_id" in repr(SolverError("timeout", job_id="j-9"))

    def test_errors_are_catchable_as_the_base(self):
        with pytest.raises(CASError):
            raise ConfigError("nope")
