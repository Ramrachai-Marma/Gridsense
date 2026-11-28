"""build_features reads PostgreSQL and returns leakage-free rows (recorded price fixture)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from sqlalchemy import Engine, text

from gridsense.features.build import FEATURE_COLUMNS, assert_no_leakage, build_features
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
    assert f[FEATURE_COLUMNS].notna().all().all()
    assert_no_leakage(f)

    # One week later the lags of D-1 .. D-6 are missing (not stored): NaN, never invented.
    later = build_features(date(2026, 12, 1), forecast_cutoff(date(2026, 12, 1)), migrated_engine)
    assert later["price_lag_1d"].isna().all() and later["price_lag_7d"].notna().all()
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM prices"))
