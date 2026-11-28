"""Storing prices is idempotent: loading the same data twice creates no duplicates."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import Engine, text

from gridsense.ingestion.energy_charts import parse_price, store_prices

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"


def body(name: str) -> dict:  # type: ignore[type-arg]
    """Recorded response body."""
    return json.loads((FIXTURES / name).read_text())


def count(engine: Engine) -> int:
    """Number of rows in prices."""
    with engine.connect() as c:
        return int(c.execute(text("SELECT count(*) FROM prices")).scalar_one())


def clear(engine: Engine) -> None:
    """Empty the prices table."""
    with engine.begin() as c:
        c.execute(text("DELETE FROM prices"))


def test_load_twice_no_duplicates(migrated_engine: Engine) -> None:
    """Same week loaded twice: 672 rows both times."""
    clear(migrated_engine)
    df = parse_price(body("price_DE-LU_2026-11-20_2026-11-26.json"))
    assert store_prices(migrated_engine, df) == 672
    assert count(migrated_engine) == 672
    store_prices(migrated_engine, df)
    assert count(migrated_engine) == 672
    clear(migrated_engine)


def test_revision_updates_value(migrated_engine: Engine) -> None:
    """Re-ingesting a revised price overwrites the old value (spec 6.4 revisions)."""
    clear(migrated_engine)
    df = parse_price(body("price_DE-LU_2026-11-20_2026-11-26.json"))
    store_prices(migrated_engine, df)
    df.loc[0, "price_eur_mwh"] = 99.99
    store_prices(migrated_engine, df)
    with migrated_engine.connect() as c:
        price = c.execute(
            text("SELECT price_eur_mwh FROM prices WHERE ts_utc = :ts"), {"ts": df.loc[0, "ts_utc"]}
        ).scalar_one()
    assert price == 99.99
    assert count(migrated_engine) == 672
    clear(migrated_engine)


def test_hourly_history_stored_upsampled(migrated_engine: Engine) -> None:
    """Hourly DST-day prices are stored as 92 up-sampled quarter-hour rows."""
    clear(migrated_engine)
    store_prices(migrated_engine, parse_price(body("price_DE-LU_2025-03-30.json")))
    with migrated_engine.connect() as c:
        row = c.execute(
            text(
                "SELECT count(*) n, bool_and(is_upsampled) up, min(resolution_min) r, "
                "count(DISTINCT ts_utc) d FROM prices"
            )
        ).one()
    assert (row.n, row.up, row.r, row.d) == (92, True, 60, 92)
    clear(migrated_engine)


def test_null_price_stored_as_null(migrated_engine: Engine) -> None:
    """A null price is stored as SQL NULL, not 0 or NaN."""
    clear(migrated_engine)
    b = body("price_DE-LU_2026-11-20_2026-11-26.json")
    b["data"][0]["values"]["day_ahead_price"] = None
    store_prices(migrated_engine, parse_price(b))
    with migrated_engine.connect() as c:
        nulls = c.execute(
            text("SELECT count(*) FROM prices WHERE price_eur_mwh IS NULL")
        ).scalar_one()
    assert nulls == 1
    clear(migrated_engine)
