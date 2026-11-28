"""Data test: a stored forecast is always issued before the slot it forecasts (no leakage)."""

from __future__ import annotations

import pandas as pd
import pandera.errors
import pytest

from gridsense.validation.schemas import (
    drop_past_slots,
    renewable_share_schema,
    weather_forecast_schema,
)


def _weather(issue: str, slots: list[str]) -> pd.DataFrame:
    ts = pd.to_datetime(slots, utc=True).as_unit("us")
    return pd.DataFrame(
        {
            "issue_time_utc": pd.Timestamp(issue, tz="UTC").as_unit("us"),
            "ts_utc": ts,
            "location": "berlin",
            "variable": "temperature_2m",
            "value": 1.0,
        }
    )


def test_live_snapshot_slots_before_fetch_are_dropped() -> None:
    """A 08:30 UTC snapshot keeps only slots starting after 08:30."""
    df = _weather("2026-11-28 08:30", ["2026-11-28 08:15", "2026-11-28 08:30", "2026-11-28 08:45"])
    kept = drop_past_slots(df)
    assert list(kept["ts_utc"].dt.strftime("%H:%M")) == ["08:45"]
    weather_forecast_schema().validate(kept)


def test_schema_rejects_forecast_issued_after_slot() -> None:
    """Without the filter the schema fails loudly."""
    df = _weather("2026-11-28 08:30", ["2026-11-28 08:15"])
    with pytest.raises(pandera.errors.SchemaError):
        weather_forecast_schema().validate(df)


def test_actual_rows_without_issue_time_are_kept() -> None:
    """Renewable-share actuals have no issue time and pass through."""
    df = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2026-11-28 08:00"], utc=True).as_unit("us"),
            "kind": ["actual"],
            "issue_time_utc": pd.Series([pd.NaT], dtype="datetime64[us, UTC]"),
            "share_pct": [55.0],
        }
    )
    assert len(drop_past_slots(df)) == 1
    renewable_share_schema().validate(df)
