"""build_features reads PostgreSQL and returns leakage-free rows (recorded price fixture)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from sqlalchemy import Engine, text

from gridsense.features.build import (
    CALENDAR_FEATURES,
    MISSING_FLAGS,
    PRICE_FEATURES,
    assert_no_leakage,
    build_features,
)
from gridsense.ingestion.energy_charts import parse_price, store_prices
from gridsense.timeutils import forecast_cutoff

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "energy_charts"
    / "price_DE-LU_2026-11-20_2026-11-26.json"
)


def test_build_features_from_database(migrated_engine: Engine) -> None:
    """Week 11-20..11-26 stored -> features for 11-27 have every price lag filled."""
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM prices"))
    store_prices(migrated_engine, parse_price(json.loads(FIXTURE.read_text())))

    target = date(2026, 11, 27)
    with migrated_engine.connect() as conn:
        f = build_features(target, forecast_cutoff(target), conn)
    assert len(f) == 96
    assert f[CALENDAR_FEATURES + PRICE_FEATURES].notna().all().all()
    assert (f[MISSING_FLAGS] == 1).all().all()  # no forecasts stored -> flagged, never invented
    assert_no_leakage(f)

    # One week later the lags of D-1 .. D-6 are missing (not stored): NaN, never invented.
    later = build_features(date(2026, 12, 1), forecast_cutoff(date(2026, 12, 1)), migrated_engine)
    assert later["price_lag_1d"].isna().all() and later["price_lag_7d"].notna().all()
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM prices"))


def test_build_features_with_forecasts_from_database(migrated_engine: Engine) -> None:
    """Recorded provider forecasts, weather and actuals -> real issue-time rules apply.

    Back-filled day-ahead issue times: load D-1 10:00 (= cutoff, allowed), wind D-1 18:00 (after
    the cutoff, so missing). Weather previous_day2 is issued about 42 h ahead (allowed).
    """
    import pandas as pd

    from gridsense.config import settings
    from gridsense.ingestion.energy_charts import (
        parse_power_forecast,
        parse_public_power,
        store_generation_actual,
        store_generation_forecast,
    )
    from gridsense.ingestion.weather import history_issue_time, parse_minutely, store_weather

    fix = FIXTURE.parents[1]
    tables = ["prices", "generation_forecast", "generation_actual", "weather_forecast"]
    with migrated_engine.begin() as c:
        for t in tables:
            c.execute(text(f"DELETE FROM {t}"))
    store_prices(migrated_engine, parse_price(json.loads(FIXTURE.read_text())))
    actual = fix / "energy_charts" / "public_power_de_2026-11-20_2026-11-26.json"
    gen, _ = parse_public_power(json.loads(actual.read_text()))
    store_generation_actual(migrated_engine, gen)
    for name in ["wind_onshore", "load"]:
        body = json.loads(
            (
                fix
                / "energy_charts"
                / f"public_power_forecast_{name}_day-ahead_2026-11-20_2026-11-26.json"
            ).read_text()  # noqa: E501
        )
        store_generation_forecast(migrated_engine, parse_power_forecast(body))
    wx = parse_minutely(
        json.loads((fix / "open_meteo" / "previous_day2_2026-11-19_2026-11-22.json").read_text()),
        list(settings.weather.locations), settings.weather.variables, "_previous_day2",
    )  # fmt: skip
    wx.insert(0, "issue_time_utc", history_issue_time(wx["ts_utc"], 2, 6))
    store_weather(migrated_engine, wx)

    target = date(2026, 11, 21)
    f = build_features(target, forecast_cutoff(target), migrated_engine)
    assert_no_leakage(f)
    assert (f["load_fc_missing"] == 0).all() and f["load_fc_mw"].notna().all()
    assert (f["wind_fc_missing"] == 1).all()  # D-1 18:00 issue is after the 10:00 cutoff
    assert (f["weather_missing"] == 0).all() and f["temp_fc"].notna().all()
    later = pd.Timestamp("2026-11-20 18:00", tz="UTC")  # D-1 19:00 local: wind issued
    g = build_features(target, later.to_pydatetime(), migrated_engine)
    # Onshore is now public (lineage shows its 17:00 UTC issue) but offshore is not stored:
    # wind_fc needs both, so it stays missing rather than being half a forecast.
    assert g["input_max_time_utc"].max() == pd.Timestamp("2026-11-20 17:00", tz="UTC")
    assert (g["wind_fc_missing"] == 1).all() and (g["solar_fc_missing"] == 1).all()
    with migrated_engine.begin() as c:
        for t in tables:
            c.execute(text(f"DELETE FROM {t}"))
