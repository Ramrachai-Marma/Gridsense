"""Tests for configuration loading and overriding."""

from datetime import date, time
from pathlib import Path

import pytest

from gridsense.config import DEFAULT_CONFIG_DIR, get_settings, load_yaml_config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate tests from a developer's real environment and .env file."""
    for name in ["GRIDSENSE_ENV", "GRIDSENSE_CONFIG_DIR", "MARKET__BZN", "DATABASE_URL"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env in the working directory


def test_base_yaml_values() -> None:
    """Values from base.yaml are loaded with the right types."""
    s = get_settings()
    assert s.market.bzn == "DE-LU"
    assert s.market.timezone == "Europe/Berlin"
    assert s.forecast.cutoff_local_time == time(10, 30)
    assert s.forecast.quantiles == [0.1, 0.5, 0.9]
    assert s.ingestion.backfill_start == date(2022, 1, 1)
    assert s.ingestion.max_calls_per_minute == 2
    assert len(s.weather.locations) == 6
    assert s.weather.locations["husum"].lat == 54.48
    assert s.decision.reference_load.window_end == time(7, 0)
    assert s.promotion.min_improvement == 0.02


def test_env_yaml_overrides_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """configs/{GRIDSENSE_ENV}.yaml overrides base.yaml, keeping other keys."""
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "base.yaml").write_text((DEFAULT_CONFIG_DIR / "base.yaml").read_text())
    (cfg / "prod.yaml").write_text("monitoring:\n  mae_alert_ratio: 1.5\n")
    monkeypatch.setenv("GRIDSENSE_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("GRIDSENSE_ENV", "prod")
    s = get_settings()
    assert s.monitoring.mae_alert_ratio == 1.5
    assert s.monitoring.consecutive_days == 3  # untouched key kept
    assert s.gridsense_env == "prod"


def test_env_var_wins_over_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override YAML values."""
    monkeypatch.setenv("MARKET__BZN", "AT")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h/db")
    s = get_settings()
    assert s.market.bzn == "AT"
    assert s.market.country == "de"  # sibling key still from YAML
    assert s.database_url == "postgresql+psycopg://u:p@h/db"


def test_dotenv_file_is_read(tmp_path: Path) -> None:
    """A .env file in the working directory is read."""
    (tmp_path / ".env").write_text("GRIDSENSE_API_KEY=secret-from-dotenv\n")
    assert get_settings().gridsense_api_key == "secret-from-dotenv"


def test_missing_env_file_is_empty(tmp_path: Path) -> None:
    """An unknown environment name falls back to base.yaml only."""
    merged = load_yaml_config(DEFAULT_CONFIG_DIR, "does-not-exist")
    assert merged["market"]["bzn"] == "DE-LU"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgresql://u:p@h/db?sslmode=require", "postgresql+psycopg://u:p@h/db?sslmode=require"),
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("", ""),
        (' "postgresql://u:p@h/db"\n', "postgresql+psycopg://u:p@h/db"),
    ],
)
def test_database_url_uses_psycopg3(
    monkeypatch: pytest.MonkeyPatch, given: str, expected: str
) -> None:
    from gridsense.config import Settings

    monkeypatch.setenv("DATABASE_URL", given)
    assert Settings().database_url == expected  # type: ignore[call-arg]
