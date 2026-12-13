"""Configuration loading: YAML files plus environment variables (pydantic-settings).

Load order (later wins): ``configs/base.yaml`` -> ``configs/{GRIDSENSE_ENV}.yaml`` -> environment
variables (and ``.env``). Nested keys can be overridden with a double underscore, for example
``MARKET__BZN=DE-LU`` or ``FORECAST__CUTOFF_LOCAL_TIME=09:00``.
"""

from __future__ import annotations

import os
from datetime import date, time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


class MarketConfig(BaseModel):
    """Bidding zone and local time zone."""

    bzn: str
    country: str
    timezone: str
    # Day-ahead results for D are public on D-1 after the SDAC auction (gate closure 12:00 CET,
    # results ~12:45); 13:00 is the conservative "known from" time used for leakage checks.
    price_publication_local_time: time = time(13, 0)


class ForecastConfig(BaseModel):
    """Forecast cutoff, horizon and quantiles."""

    cutoff_local_time: time
    horizon_days: int
    quantiles: list[float]


class IngestionConfig(BaseModel):
    """Source API settings."""

    energy_charts_base_url: str
    max_calls_per_minute: int
    backfill_start: date
    reingest_days: int
    forecast_production_types: list[str]
    # actual generation kept by the live price job (None = all types; decision #52/#53)
    live_actual_production_types: list[str] | None = None
    backfill_forecast_issue_local: dict[str, time]
    actual_generation_lag_minutes: int = 180


class ValidationConfig(BaseModel):
    """Data validation rules (spec Section 6.4)."""

    price_review_min: float
    price_review_max: float
    resolution_change_date: date


class Location(BaseModel):
    """A weather location and its weight in the national average."""

    lat: float
    lon: float
    weight: float


class WeatherConfig(BaseModel):
    """Open-Meteo endpoints, variables and locations."""

    forecast_url: str
    previous_runs_url: str
    max_calls_per_minute: int
    variables: list[str]
    forecast_days: int
    history_lead_days: int
    history_availability_lag_hours: int
    history_start: date
    locations: dict[str, Location]


class RunWindow(BaseModel):
    """Local (Europe/Berlin) window in which a scheduled job may run."""

    start: time
    end: time
    give_up: time | None = None  # after this, "not ready yet" counts as a failure
    weekday: int | None = None  # 0 = Monday ... 6 = Sunday; None = every day


class SchedulesConfig(BaseModel):
    """Run windows of the scheduled flows (decision #53)."""

    ingest_forecasts: RunWindow
    forecast_daily: RunWindow
    ingest_prices: RunWindow
    monitor: RunWindow
    retrain: RunWindow


class ModelConfig(BaseModel):
    """LightGBM quantile model settings (spec 11.3 start parameters)."""

    lgbm_params: dict[str, float | int]
    renshare_lgbm_params: dict[str, float | int] = {}
    validation_days: int = 28
    early_stopping_rounds: int = 100
    refit_full_window: bool = True
    conformal_calibration: bool = True
    rolling_calibration: bool = True
    calibration_window_days: int = 56
    calibration_min_days: int = 14


class TuningConfig(BaseModel):
    """Optuna search (spec 11.3): objective = backtest MAE of p50 on the tuning window."""

    n_trials: int = 50
    window_days: int = 56  # days right before the backtest test period (never the test days)
    retrain_every_days: int = 28
    timeout_minutes: int = 240
    seed: int = 42


class BacktestConfig(BaseModel):
    """Walk-forward backtest settings."""

    min_train_days: int
    test_days: int
    retrain_every_days: int


class PromotionConfig(BaseModel):
    """Promotion gate thresholds."""

    eval_window_days: int
    min_improvement: float
    coverage_tolerance: float


class MonitoringConfig(BaseModel):
    """Monitoring and retraining thresholds."""

    mae_alert_ratio: float
    consecutive_days: int
    drift_share_threshold: float
    retrain_cooldown_days: int = 7
    drift_reference_days: int = 56
    neon_storage_limit_mb: float = 1024
    storage_warn_share: float = 0.7
    reports_base_url: str = "https://ramrachai-marma.github.io/Gridsense"  # GitHub Pages


class ReferenceLoad(BaseModel):
    """Reference load used in the business evaluation."""

    energy_kwh: float
    power_kw: float
    window_start: time
    window_end: time


class DecisionConfig(BaseModel):
    """Decision engine settings."""

    reference_load: ReferenceLoad


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated recursively with ``override``."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file; a missing or empty file gives an empty dict."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_yaml_config(config_dir: Path, env: str) -> dict[str, Any]:
    """Merge ``base.yaml`` with ``{env}.yaml`` from ``config_dir``."""
    base = _read_yaml(config_dir / "base.yaml")
    return _deep_merge(base, _read_yaml(config_dir / f"{env}.yaml"))


class _YamlSource(PydanticBaseSettingsSource):
    """Settings source that reads the merged YAML configuration."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        """Not used: values are returned as a whole by ``__call__``."""
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        """Return the merged YAML config for the current environment."""
        config_dir = Path(os.environ.get("GRIDSENSE_CONFIG_DIR", DEFAULT_CONFIG_DIR))
        env = os.environ.get("GRIDSENSE_ENV", "dev")
        return load_yaml_config(config_dir, env)


class Settings(BaseSettings):
    """All GridSense settings. Secrets come only from environment variables."""

    model_config = SettingsConfigDict(
        # Project-root .env (works from notebooks/ too); a .env in the cwd wins.
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Environment variables (Section 19)
    gridsense_env: str = "dev"
    database_url: str = ""
    mlflow_tracking_uri: str = ""
    azure_storage_connection_string: str = ""
    alert_webhook_url: str = ""
    gridsense_api_url: str = ""
    gridsense_api_key: str = ""
    # Root folder for raw responses and snapshots (data/raw/..., data/snapshots/...).
    gridsense_data_dir: str = "data"

    # YAML configuration (Section 19)
    market: MarketConfig
    forecast: ForecastConfig
    ingestion: IngestionConfig
    validation: ValidationConfig
    weather: WeatherConfig
    schedules: SchedulesConfig
    model: ModelConfig
    tuning: TuningConfig = TuningConfig()
    backtest: BacktestConfig
    promotion: PromotionConfig
    monitoring: MonitoringConfig
    decision: DecisionConfig

    @field_validator("database_url")
    @classmethod
    def _psycopg3_driver(cls, url: str) -> str:
        """Use the installed psycopg 3 driver for plain ``postgresql://`` URLs.

        Hosted Postgres (Neon, Render) hands out ``postgresql://...``; SQLAlchemy would then
        look for psycopg2, which is not installed (decision #53).
        """
        url = url.strip().strip("'\"")  # pasted secrets often carry a newline or quotes
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Priority: init args > env vars > .env > YAML files."""
        return (init_settings, env_settings, dotenv_settings, _YamlSource(settings_cls))


def get_settings() -> Settings:
    """Build a fresh Settings object (useful in tests)."""
    return Settings()  # type: ignore[call-arg]


settings = get_settings()
