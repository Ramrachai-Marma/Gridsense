"""Weather forecasts are stored idempotently, live and historical issues side by side."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings
from gridsense.ingestion.weather import history_issue_time, parse_minutely, store_weather
from gridsense.validation.schemas import drop_past_slots

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "open_meteo"
LOCS = list(settings.weather.locations)
VARS = settings.weather.variables


def rows(name: str, suffix: str = "") -> pd.DataFrame:
    """Parsed fixture with an issue time column."""
    df = parse_minutely(json.loads((FIX / name).read_text()), LOCS, VARS, suffix)
    if suffix:
        df.insert(0, "issue_time_utc", history_issue_time(df["ts_utc"], 2, 6))
    else:
        df.insert(0, "issue_time_utc", pd.Timestamp(datetime(2026, 11, 28, 8, 30, tzinfo=UTC)))
        df["issue_time_utc"] = df["issue_time_utc"].dt.as_unit("us")
    return df


def count(engine: Engine) -> int:
    """Rows in weather_forecast."""
    with engine.connect() as c:
        return int(c.execute(text("SELECT count(*) FROM weather_forecast")).scalar_one())


def test_store_twice_no_duplicates(migrated_engine: Engine) -> None:
    """Live + history stored twice gives the same row count."""
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM weather_forecast"))
    live = rows("live_2026-11-28_2026-11-29.json")
    hist = rows("previous_day2_2026-11-19_2026-11-22.json", "_previous_day2")
    store_weather(migrated_engine, live)
    store_weather(migrated_engine, hist)
    n = count(migrated_engine)
    assert n == len(drop_past_slots(live)) + len(hist)  # slots before the 08:30 fetch dropped
    assert n < len(live) + len(hist)
    store_weather(migrated_engine, live)
    store_weather(migrated_engine, hist)
    assert count(migrated_engine) == n
    with migrated_engine.connect() as c:
        locs = c.execute(text("SELECT count(DISTINCT location) FROM weather_forecast")).scalar_one()
    assert locs == 6
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM weather_forecast"))
