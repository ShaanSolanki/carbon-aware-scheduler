"""Configuration loading, overriding, and failing loud (T0.2).

`_env_file=None` everywhere: these tests must not pick up a developer's real
`.env`, or they would pass or fail depending on whose machine they run on.

That covered the file but not the environment. `CAS_*` variables still reached
these tests, and CI setting `CAS_ENV=test` job-wide turned the defaults test red on
the runner while it stayed green locally. `conftest.py` in this directory now clears
them for every unit test — see the note there.
"""

import pytest

from cas.core.errors import ConfigError
from cas.core.settings import get_settings, load_settings


def _settings(**overrides):
    return load_settings(_env_file=None, **overrides)


class TestDefaults:
    def test_defaults_match_the_documented_architecture(self):
        s = _settings()
        assert s.env == "dev"
        assert s.scheduler.slot_minutes == 60  # ARCHITECTURE §4
        assert s.scheduler.solver_time_limit_s == 5.0  # ARCHITECTURE §6
        assert (s.guard.k, s.guard.min_margin_min, s.guard.max_margin_h) == (1.5, 15, 4.0)
        assert (s.energy.w_per_core, s.energy.w_per_gb) == (15.0, 3.0)
        assert (s.energy.base_w, s.energy.pue) == (50.0, 1.2)
        assert s.forecast.horizon_h == 48
        assert s.forecast.quantiles == [0.1, 0.5, 0.9]

    def test_default_config_needs_no_api_keys(self):
        # The whole build starting with zero credentials depends on this
        # (DECISIONS D-001).
        s = _settings()
        assert s.sources.regions == ["UK"]
        assert s.sources.region_source_map == {"UK": "uk_nationalgrid"}
        assert s.sources.eia_api_key is None
        assert s.sources.electricitymaps_api_key is None

    def test_quantile_accessors_bracket_the_median(self):
        s = _settings()
        assert s.forecast.lower_quantile == 0.1
        assert s.forecast.upper_quantile == 0.9


class TestEnvOverride:
    def test_nested_delimiter_reaches_a_leaf(self, monkeypatch):
        monkeypatch.setenv("CAS_GUARD__K", "2.5")
        assert _settings().guard.k == 2.5

    def test_top_level_override(self, monkeypatch):
        monkeypatch.setenv("CAS_ENV", "prod")
        s = _settings()
        assert s.env == "prod"
        assert s.is_prod

    def test_comma_separated_list_is_accepted(self, monkeypatch):
        # Operators hand-edit .env; requiring JSON there would be hostile.
        monkeypatch.setenv("CAS_SOURCES__REGIONS", "UK, IN")
        monkeypatch.setenv(
            "CAS_SOURCES__REGION_SOURCE_MAP", "UK:uk_nationalgrid, IN:electricitymaps"
        )
        s = _settings()
        assert s.sources.regions == ["UK", "IN"]
        assert s.sources.region_source_map == {"UK": "uk_nationalgrid", "IN": "electricitymaps"}

    def test_quantiles_parse_from_a_comma_string(self, monkeypatch):
        monkeypatch.setenv("CAS_FORECAST__QUANTILES", "0.05,0.5,0.95")
        assert _settings().forecast.quantiles == [0.05, 0.5, 0.95]

    def test_keyword_overrides_win(self):
        assert _settings(env="test").env == "test"


class TestFailsLoud:
    def test_out_of_range_value_raises_config_error(self, monkeypatch):
        monkeypatch.setenv("CAS_ENERGY__PUE", "0.5")  # PUE < 1 is physically impossible
        with pytest.raises(ConfigError) as exc:
            _settings()
        assert "energy.pue" in str(exc.value.context)

    def test_unknown_enum_value_raises_config_error(self, monkeypatch):
        monkeypatch.setenv("CAS_LOG_LEVEL", "CHATTY")
        with pytest.raises(ConfigError):
            _settings()

    def test_malformed_pair_map_raises_config_error(self, monkeypatch):
        monkeypatch.setenv("CAS_SOURCES__REGION_SOURCE_MAP", "UK=uk_nationalgrid")
        with pytest.raises(ConfigError):
            _settings()

    def test_region_without_a_source_is_rejected(self, monkeypatch):
        # ARCHITECTURE §3: a configured region with no usable source must fail at
        # startup, not at the first poll.
        monkeypatch.setenv("CAS_SOURCES__REGIONS", "UK,IN")
        monkeypatch.setenv("CAS_SOURCES__REGION_SOURCE_MAP", "UK:uk_nationalgrid")
        with pytest.raises(ConfigError) as exc:
            _settings()
        assert "IN" in str(exc.value.context)

    def test_empty_region_list_is_rejected(self, monkeypatch):
        monkeypatch.setenv("CAS_SOURCES__REGIONS", "")
        with pytest.raises(ConfigError):
            _settings()

    def test_guard_may_not_tick_slower_than_the_solver(self, monkeypatch):
        # The guard exists to act between solver ticks. If this were allowed the
        # deadline guarantee would silently depend on solver health
        # (ARCHITECTURE §7).
        monkeypatch.setenv("CAS_GUARD__INTERVAL_S", "300")
        monkeypatch.setenv("CAS_SCHEDULER__INTERVAL_S", "300")
        with pytest.raises(ConfigError) as exc:
            _settings()
        assert "Safety Guard" in str(exc.value.context)

    def test_inverted_margin_clamp_is_rejected(self, monkeypatch):
        monkeypatch.setenv("CAS_GUARD__MIN_MARGIN_MIN", "600")  # 10h
        monkeypatch.setenv("CAS_GUARD__MAX_MARGIN_H", "4")
        with pytest.raises(ConfigError):
            _settings()

    @pytest.mark.parametrize(
        "quantiles",
        [
            "0.1,0.9",  # too few
            "0.1,0.2,0.9",  # no median
            "0.9,0.5,0.1",  # not increasing
            "0.0,0.5,1.0",  # not strictly inside (0, 1)
            "0.5,0.5,0.5",  # not distinct
        ],
    )
    def test_bad_quantiles_are_rejected(self, monkeypatch, quantiles):
        # The q10-q90 spread sizes the Safety Guard's margin, so a malformed
        # quantile set is a correctness problem, not just an accuracy one.
        monkeypatch.setenv("CAS_FORECAST__QUANTILES", quantiles)
        with pytest.raises(ConfigError):
            _settings()

    def test_config_error_lists_every_offending_field(self, monkeypatch):
        monkeypatch.setenv("CAS_ENERGY__PUE", "0.1")
        monkeypatch.setenv("CAS_DB__PORT", "99999")
        with pytest.raises(ConfigError) as exc:
            _settings()
        errors = exc.value.context["errors"]
        assert isinstance(errors, list)
        fields = {e["field"] for e in errors}
        assert {"energy.pue", "db.port"} <= fields


class TestSecrets:
    def test_password_is_not_exposed_by_repr(self):
        # CONVENTIONS §4: a secret must not reach a log line or a traceback.
        s = _settings()
        assert "cas_dev_password" not in repr(s)
        assert "cas_dev_password" not in str(s.db)

    def test_dsn_percent_encodes_credentials(self, monkeypatch):
        # An unescaped '@' or '/' in a password produces a URL pointing at a
        # different host entirely.
        monkeypatch.setenv("CAS_DB__PASSWORD", "p@ss/word")
        dsn = _settings().db.async_dsn
        assert "p%40ss%2Fword" in dsn
        assert "p@ss/word" not in dsn

    def test_sync_and_async_dsns_use_the_right_drivers(self):
        s = _settings()
        assert s.db.async_dsn.startswith("postgresql+asyncpg://")
        assert s.db.sync_dsn.startswith("postgresql+psycopg://")

    def test_redis_url_includes_the_database_index(self, monkeypatch):
        monkeypatch.setenv("CAS_REDIS__DB", "3")
        assert _settings().redis.url.endswith("/3")


class TestEiaDerivationParameters:
    """Two stated thesis assumptions, overridable from the environment (T1.3).

    They live in configuration for the same reason the region centroids do: T6.5
    varies them, and a number the thesis reports should not require a code edit to
    change.
    """

    def test_both_default_to_the_adapters_documented_values(self):
        # None means "use the table in cas.data.sources.eia". The value is not
        # restated in settings, so the two cannot drift apart.
        s = _settings()
        assert s.sources.eia_emission_factors is None
        assert s.sources.eia_max_unattributed_share is None

    def test_factors_parse_from_the_hand_editable_pair_form(self, monkeypatch):
        monkeypatch.setenv("CAS_SOURCES__EIA_EMISSION_FACTORS", "COL:820, NG:490.5, WND:11")
        assert _settings().sources.eia_emission_factors == {
            "COL": 820.0,
            "NG": 490.5,
            "WND": 11.0,
        }

    def test_a_malformed_factor_entry_fails_loud(self, monkeypatch):
        monkeypatch.setenv("CAS_SOURCES__EIA_EMISSION_FACTORS", "COL=820")
        with pytest.raises(ConfigError):
            _settings()

    def test_a_negative_factor_is_refused(self, monkeypatch):
        # A negative factor would let generation subtract emissions — arithmetic
        # that would still produce a number, and a flattering one.
        monkeypatch.setenv("CAS_SOURCES__EIA_EMISSION_FACTORS", "COL:-820")
        with pytest.raises(ConfigError):
            _settings()

    def test_an_empty_factor_table_is_refused(self):
        # It would make every US hour unattributable, i.e. silently produce no data
        # at all rather than fail.
        with pytest.raises(ConfigError):
            _settings(sources={"eia_emission_factors": {}})

    @pytest.mark.parametrize(
        "knob", ["CAS_SOURCES__EIA_EMISSION_FACTORS", "CAS_SOURCES__EIA_MAX_UNATTRIBUTED_SHARE"]
    )
    def test_a_blank_env_var_means_unset(self, monkeypatch, knob):
        # `.env.example` documents every optional knob as `KNOB=`. Copying that
        # file verbatim must boot, or the documented template is the one
        # configuration that cannot start.
        monkeypatch.setenv(knob, "")
        s = _settings()
        assert s.sources.eia_emission_factors is None
        assert s.sources.eia_max_unattributed_share is None

    def test_the_unattributed_share_must_be_a_fraction(self, monkeypatch):
        monkeypatch.setenv("CAS_SOURCES__EIA_MAX_UNATTRIBUTED_SHARE", "1.5")
        with pytest.raises(ConfigError):
            _settings()


class TestCaching:
    def test_get_settings_is_cached(self):
        get_settings.cache_clear()
        try:
            assert get_settings() is get_settings()
        finally:
            get_settings.cache_clear()
