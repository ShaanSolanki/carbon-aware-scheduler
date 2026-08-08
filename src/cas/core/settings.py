"""Configuration (CONVENTIONS §4).

Twelve-factor: everything comes from the environment, nothing is hardcoded in
logic, and every knob has a documented default in `.env.example`. Nested
sections use a double-underscore delimiter, so `CAS_GUARD__K=2.0` sets
`Settings.guard.k`.

Validation is deliberately strict and happens at **startup**, via
`load_settings()`, which converts pydantic's `ValidationError` into a
`ConfigError`. A misconfigured service must refuse to boot rather than run
half-working — a scheduler that comes up with a guard interval longer than its
solver interval would appear healthy while quietly being unable to protect a
deadline.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote_plus

from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from cas.core.errors import ConfigError

# Values arriving from the environment are strings; these helpers turn the
# operator-friendly comma-separated forms documented in .env.example into typed
# values. JSON would also work but is hostile to hand-edit in a .env file.


def _as_str_list(value: object) -> object:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


def _as_float_list(value: object) -> object:
    if isinstance(value, str):
        return [float(item) for item in value.split(",") if item.strip()]
    return value


def _as_centroid_map(value: object) -> object:
    """Parse `UK:54.0,-2.0|IN:22.0,79.0` into `{region: (lat, lon)}`.

    A pipe separates regions because a comma already separates latitude from
    longitude. Centroids are a reported thesis parameter — the weather features
    are sampled at these points — so they belong in configuration rather than
    being buried as constants.
    """
    if isinstance(value, str):
        centroids: dict[str, tuple[float, float]] = {}
        for chunk in value.split("|"):
            chunk = chunk.strip()
            if not chunk:
                continue
            region, _, coords = chunk.partition(":")
            lat_text, _, lon_text = coords.partition(",")
            if not region.strip() or not lat_text or not lon_text:
                raise ValueError(f"expected 'region:lat,lon' entries, got {chunk!r}")
            centroids[region.strip()] = (float(lat_text), float(lon_text))
        return centroids
    return value


def _blank_to_none(value: object) -> object:
    """An empty environment variable means "unset", not "invalid".

    `.env.example` documents every optional knob as `KNOB=`, so copying that file
    verbatim has to produce a working configuration — otherwise the documented
    template is the one thing that cannot boot.
    """
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _as_float_map(value: object) -> object:
    """Parse `COL:820,NG:490` into `{key: float}`.

    Used for the EIA emission factors, which are a stated thesis assumption rather
    than an implementation detail — they belong in configuration so the T6.5
    sensitivity analysis can vary them without editing code.
    """
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, str):
        factors: dict[str, float] = {}
        for chunk in value.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" not in chunk:
                raise ValueError(f"expected 'key:number' pairs, got {chunk!r}")
            key, number = chunk.split(":", 1)
            if not key.strip():
                raise ValueError(f"expected 'key:number' pairs, got {chunk!r}")
            factors[key.strip()] = float(number)
        return factors
    return value


def _as_pair_map(value: object) -> object:
    """Parse `UK:uk_nationalgrid,IN:electricitymaps` into a mapping."""
    if isinstance(value, str):
        pairs: dict[str, str] = {}
        for chunk in value.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" not in chunk:
                raise ValueError(f"expected 'region:source' pairs, got {chunk!r}")
            region, source = chunk.split(":", 1)
            pairs[region.strip()] = source.strip()
        return pairs
    return value


class DatabaseSettings(BaseModel):
    """Postgres 15 + TimescaleDB (ARCHITECTURE §5)."""

    host: str = "localhost"
    # 5433 mirrors the compose host-side mapping, which deliberately avoids the
    # 5432 a native Postgres install would already own (DECISIONS D-010).
    port: int = Field(default=5433, ge=1, le=65535)
    user: str = "cas"
    password: SecretStr = SecretStr("cas_dev_password")
    name: str = "cas"
    pool_size: int = Field(default=10, ge=1)
    max_overflow: int = Field(default=5, ge=0)
    connect_timeout_s: int = Field(default=5, ge=1)

    def _netloc(self) -> str:
        # Credentials are percent-encoded: an unescaped '@' or '/' in a password
        # silently produces a URL that points somewhere else entirely.
        user = quote_plus(self.user)
        password = quote_plus(self.password.get_secret_value())
        return f"{user}:{password}@{self.host}:{self.port}/{self.name}"

    @property
    def async_dsn(self) -> str:
        """asyncpg DSN — the application path."""
        return f"postgresql+asyncpg://{self._netloc()}"

    @property
    def sync_dsn(self) -> str:
        """psycopg DSN — alembic migrations, which run synchronously."""
        return f"postgresql+psycopg://{self._netloc()}"


class RedisSettings(BaseModel):
    """Scheduler tick lock and dashboard pub/sub (ARCHITECTURE §6, §10)."""

    host: str = "localhost"
    port: int = Field(default=6379, ge=1, le=65535)
    db: int = Field(default=0, ge=0)
    lock_ttl_s: int = Field(default=60, ge=1)

    @property
    def url(self) -> str:
        return f"redis://{self.host}:{self.port}/{self.db}"


class SourcesSettings(BaseModel):
    """Carbon and weather acquisition (ARCHITECTURE §3)."""

    regions: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["UK"])
    region_source_map: Annotated[dict[str, str], NoDecode] = Field(
        default_factory=lambda: {"UK": "uk_nationalgrid"}
    )
    collect_interval_s: int = Field(default=1800, ge=60)
    #: How far back each poll re-reads. Not redundant work: the UK operator
    #: publishes `forecast` for a settlement period it has not settled yet and
    #: replaces it with `actual` hours later (T1.1), so re-reading is how an
    #: estimated row becomes a settled one. Must exceed `collect_interval_s` or
    #: consecutive polls leave gaps between their windows.
    collect_lookback_h: int = Field(default=6, ge=1)
    http_timeout_s: int = Field(default=20, ge=1)
    max_retries: int = Field(default=4, ge=0)
    breaker_fail_threshold: int = Field(default=5, ge=1)
    breaker_cooldown_s: int = Field(default=300, ge=1)
    cache_ttl_s: int = Field(default=5400, ge=0)

    #: Where weather is sampled for each region. Documented as a thesis parameter:
    #: a single centroid is a simplification for a region-wide grid, and the
    #: choice of point affects the model's features.
    region_centroids: Annotated[dict[str, tuple[float, float]], NoDecode] = Field(
        default_factory=lambda: {"UK": (54.0, -2.0), "IN": (22.0, 79.0)}
    )

    # Optional and never a hard dependency (blockers B8, B9).
    eia_api_key: SecretStr | None = None
    electricitymaps_api_key: SecretStr | None = None

    #: Overrides for the EIA adapter's derivation parameters. `None` means "use the
    #: documented defaults in `cas.data.sources.eia`", which are the values
    #: recorded in RESULTS-CONTRACT §4. Exposed here because both are **stated
    #: thesis assumptions** — the emission factors set every US intensity, and the
    #: unattributed-share limit decides which hours are reported at all — and T6.5
    #: has to vary them without editing code. The canonical tables stay in the
    #: adapter; `core` must not import from `data`.
    eia_emission_factors: Annotated[dict[str, float] | None, NoDecode] = None
    eia_max_unattributed_share: float | None = Field(default=None, ge=0.0, le=1.0)

    _split_regions = field_validator("regions", mode="before")(_as_str_list)
    _split_map = field_validator("region_source_map", mode="before")(_as_pair_map)
    _split_centroids = field_validator("region_centroids", mode="before")(_as_centroid_map)
    _split_factors = field_validator("eia_emission_factors", mode="before")(_as_float_map)
    _optional_share = field_validator("eia_max_unattributed_share", mode="before")(_blank_to_none)

    @field_validator("eia_emission_factors")
    @classmethod
    def _factors_are_physical(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("an empty factor table would leave every US hour unattributable")
        negative = {fuel: factor for fuel, factor in value.items() if factor < 0.0}
        if negative:
            raise ValueError(f"emission factors cannot be negative: {negative}")
        return value

    @field_validator("region_centroids")
    @classmethod
    def _centroids_are_on_earth(
        cls, value: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        for region, (lat, lon) in value.items():
            if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
                raise ValueError(f"centroid for {region} is not a valid coordinate: {lat},{lon}")
        return value

    @field_validator("regions")
    @classmethod
    def _regions_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one region must be configured")
        return value

    @model_validator(mode="after")
    def _lookback_covers_the_interval(self) -> SourcesSettings:
        # Each poll reads `[now - lookback, now)`. If the lookback were shorter
        # than the gap between polls, consecutive windows would not touch and the
        # series would acquire a hole every interval — a hole that looks like a
        # quiet period rather than a bug.
        if self.collect_lookback_h * 3600 <= self.collect_interval_s:
            raise ValueError(
                f"collect_lookback_h ({self.collect_lookback_h}h) must exceed "
                f"collect_interval_s ({self.collect_interval_s}s), or consecutive "
                "poll windows leave a gap between them"
            )
        return self


class ForecastSettings(BaseModel):
    """M2 forecasting (ARCHITECTURE §7, ROADMAP Phase 2)."""

    horizon_h: int = Field(default=48, ge=1, le=168)
    quantiles: Annotated[list[float], NoDecode] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    model_dir: Path = Path("artifacts/models")
    cache_ttl_s: int = Field(default=900, ge=0)
    seed: int = 42

    _split_quantiles = field_validator("quantiles", mode="before")(_as_float_list)

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, value: list[float]) -> list[float]:
        if len(value) < 3:
            raise ValueError("need at least a lower, median and upper quantile")
        if any(not 0.0 < q < 1.0 for q in value):
            raise ValueError(f"quantiles must lie strictly within (0, 1), got {value}")
        if value != sorted(value) or len(set(value)) != len(value):
            raise ValueError(f"quantiles must be strictly increasing, got {value}")
        if 0.5 not in value:
            # The median is the point forecast the scheduler optimises against.
            raise ValueError(f"quantiles must include the median 0.5, got {value}")
        return value

    @property
    def lower_quantile(self) -> float:
        return self.quantiles[0]

    @property
    def upper_quantile(self) -> float:
        return self.quantiles[-1]


class SchedulerSettings(BaseModel):
    """M4 optimisation engine (ARCHITECTURE §6)."""

    interval_s: int = Field(default=300, ge=10)
    slot_minutes: int = Field(default=60, ge=1)
    solver_time_limit_s: float = Field(default=5.0, gt=0)
    capacity_cores: int = Field(default=64, ge=1)
    capacity_mem_gb: int = Field(default=256, ge=1)

    #: Off by default, deliberately. Phase 3's single-region behaviour is the proven,
    #: measured one; multi-region routes to an entirely separate model builder so that
    #: turning this off is a guarantee rather than a hope (T4.1).
    enable_multi_region: bool = False
    #: Energy to move a gigabyte between regions, kWh. A stated assumption carrying a
    #: sensitivity analysis, not a measurement — see `cas.schedule.transfer`.
    transfer_kwh_per_gb: float = Field(default=0.06, gt=0)
    #: Assumed inter-region bandwidth, gigabits per second.
    transfer_bandwidth_gbps: float = Field(default=1.0, gt=0)


class GuardSettings(BaseModel):
    """M5 Deadline Safety Guard (ARCHITECTURE §7).

    Every value here is reported in the thesis: the margin is a documented
    parameter of the deadline guarantee, not an implementation detail.
    """

    interval_s: int = Field(default=60, ge=1)
    k: float = Field(default=1.5, ge=0)
    min_margin_min: int = Field(default=15, ge=0)
    max_margin_h: float = Field(default=4.0, gt=0)

    @model_validator(mode="after")
    def _margins_ordered(self) -> GuardSettings:
        if self.min_margin_min / 60.0 > self.max_margin_h:
            raise ValueError(
                f"min_margin_min ({self.min_margin_min}m) exceeds "
                f"max_margin_h ({self.max_margin_h}h); the clamp would be inverted"
            )
        return self


class EnergySettings(BaseModel):
    """Energy model coefficients (ARCHITECTURE §8).

    These are **estimates**, not measurements. Each one is a stated thesis
    assumption carrying a sensitivity analysis (T6.5).
    """

    w_per_core: float = Field(default=15.0, gt=0)
    w_per_gb: float = Field(default=3.0, gt=0)
    base_w: float = Field(default=50.0, ge=0)
    pue: float = Field(default=1.2, ge=1.0)


class ApiSettings(BaseModel):
    """HTTP surface (ARCHITECTURE §10)."""

    # Binds all interfaces because the service runs in a container; exposure is
    # controlled by the compose/k8s network, not by the bind address.
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    _split_origins = field_validator("cors_origins", mode="before")(_as_str_list)


class Settings(BaseSettings):
    """Root configuration object. Construct via `load_settings()`."""

    model_config = SettingsConfigDict(
        env_prefix="CAS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_default=True,
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    sources: SourcesSettings = Field(default_factory=SourcesSettings)
    forecast: ForecastSettings = Field(default_factory=ForecastSettings)
    scheduler: SchedulerSettings = Field(default_factory=SchedulerSettings)
    guard: GuardSettings = Field(default_factory=GuardSettings)
    energy: EnergySettings = Field(default_factory=EnergySettings)
    api: ApiSettings = Field(default_factory=ApiSettings)

    @property
    def is_prod(self) -> bool:
        return self.env == "prod"

    @model_validator(mode="after")
    def _every_region_has_a_source(self) -> Settings:
        missing = [r for r in self.sources.regions if r not in self.sources.region_source_map]
        if missing:
            raise ValueError(
                f"regions {missing} have no entry in region_source_map "
                f"({self.sources.region_source_map}); every collected region needs a source"
            )
        return self

    @model_validator(mode="after")
    def _guard_ticks_faster_than_solver(self) -> Settings:
        # The guard exists to act *between* solver ticks. If it ran no more
        # often than the solver it could not, and the deadline guarantee would
        # quietly depend on the solver being healthy — exactly what
        # ARCHITECTURE §7 forbids.
        if self.guard.interval_s >= self.scheduler.interval_s:
            raise ValueError(
                f"guard.interval_s ({self.guard.interval_s}s) must be shorter than "
                f"scheduler.interval_s ({self.scheduler.interval_s}s): the Safety Guard "
                "has to be able to act between solver ticks (ARCHITECTURE §7)"
            )
        return self


def load_settings(**overrides: object) -> Settings:
    """Build `Settings`, raising `ConfigError` on anything invalid.

    Overrides are for tests and for the CLI; production reads the environment.
    """
    try:
        return Settings(**overrides)  # type: ignore[arg-type]  # kwargs are validated by pydantic
    except ValidationError as exc:
        raise ConfigError(
            "invalid configuration; see context for the offending fields",
            errors=[
                {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]}
                for e in exc.errors()
            ],
        ) from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once.

    Cached so that configuration is read at startup and cannot drift mid-run.
    Tests that need a different configuration call `load_settings()` directly,
    or `get_settings.cache_clear()`.
    """
    return load_settings()
