"""Renewable-share target and provider-benchmark loaders read PostgreSQL (recorded fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import Engine, text

from gridsense.evaluation.backtest import load_target
from gridsense.ingestion.energy_charts import (
    parse_power_forecast,
    parse_public_power,
    store_generation_actual,
    store_generation_forecast,
    store_renewable_share,
)
from gridsense.models.provider import load_renshare_proxy

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"
WEEK = "2026-11-20_2026-11-26"
TABLES = ["generation_actual", "generation_forecast", "renewable_share"]


def test_load_target_and_proxy(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as c:
        for t in TABLES:
            c.execute(text(f"DELETE FROM {t}"))
    gen, share = parse_public_power(json.loads((FIX / f"public_power_de_{WEEK}.json").read_text()))
    store_generation_actual(migrated_engine, gen)
    store_renewable_share(migrated_engine, share)
    for name in ["wind_onshore", "load"]:
        body = json.loads((FIX / f"public_power_forecast_{name}_day-ahead_{WEEK}.json").read_text())
        store_generation_forecast(migrated_engine, parse_power_forecast(body))

    data = load_target(migrated_engine, "ren_share")
    assert len(data) == 672 and data["y"].between(0, 150).all()
    assert (data["available_at"] > data.index).all()
    proxy = load_renshare_proxy(migrated_engine)
    assert proxy.isna().all()  # no offshore/solar forecasts and no week-before actuals stored
    with migrated_engine.begin() as c:
        for t in TABLES:
            c.execute(text(f"DELETE FROM {t}"))
