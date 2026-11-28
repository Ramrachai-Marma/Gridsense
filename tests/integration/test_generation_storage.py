"""Generation, provider forecasts and renewable shares are stored idempotently."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text

from gridsense.ingestion.energy_charts import (
    parse_power_forecast,
    parse_public_power,
    parse_ren_share_forecast_v1,
    store_generation_actual,
    store_generation_forecast,
    store_renewable_share,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"
WEEK = "2026-11-20_2026-11-26"
TABLES = ["generation_actual", "generation_forecast", "renewable_share"]


def load(name: str) -> Any:
    """Recorded response body."""
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def counts(engine: Engine) -> dict[str, int]:
    """Row count per table."""
    with engine.connect() as c:
        return {t: int(c.execute(text(f"SELECT count(*) FROM {t}")).scalar_one()) for t in TABLES}


def clear(engine: Engine) -> None:
    """Empty the three tables."""
    with engine.begin() as c:
        for t in TABLES:
            c.execute(text(f"DELETE FROM {t}"))


def store_all(engine: Engine) -> None:
    """Store one week of actuals, two back-filled forecasts and one live share forecast."""
    gen, share = parse_public_power(load(f"public_power_de_{WEEK}.json"))
    store_generation_actual(engine, gen)
    store_renewable_share(engine, share)
    for name in ["wind_onshore", "load"]:
        fc = parse_power_forecast(load(f"public_power_forecast_{name}_day-ahead_{WEEK}.json"))
        store_generation_forecast(engine, fc)
    ren = parse_ren_share_forecast_v1(
        load("ren_share_forecast_v1_de_2026-11-28.json"), datetime(2026, 11, 27, 9, tzinfo=UTC)
    )
    store_renewable_share(engine, ren)


def test_store_twice_no_duplicates(migrated_engine: Engine) -> None:
    """All three tables get data; a second load adds nothing."""
    clear(migrated_engine)
    store_all(migrated_engine)
    first = counts(migrated_engine)
    assert first["generation_actual"] == 672 * 19
    assert first["generation_forecast"] == 672 * 2
    assert first["renewable_share"] == 672 + 96
    store_all(migrated_engine)
    assert counts(migrated_engine) == first
    clear(migrated_engine)


def test_client_load_functions(tmp_path: Path, migrated_engine: Engine) -> None:
    """load_generation / load_forecast_history / load_forecast_snapshot with mocked HTTP."""
    import httpx

    from gridsense.ingestion.base import ApiClient, RateLimiter
    from gridsense.ingestion.energy_charts import (
        EnergyChartsClient,
        load_forecast_history,
        load_forecast_snapshot,
        load_generation,
    )

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/v2/public_power":
            return httpx.Response(200, json=load(f"public_power_de_{WEEK}.json"))
        if path == "/v2/public_power_forecast":
            body = load(f"public_power_forecast_load_day-ahead_{WEEK}.json")
            ptype = request.url.params["production_type"]
            body["attributes"]["production_type"] = ptype
            body["attributes"]["forecast_type"] = request.url.params["forecast_type"]
            body["series"] = [{"id": ptype}]
            for rec in body["data"]:
                rec["values"] = {ptype: rec["values"]["load"]}
            return httpx.Response(200, json=body)
        if path == "/ren_share_forecast":
            return httpx.Response(200, json=load("ren_share_forecast_v1_de_2026-11-28.json"))
        return httpx.Response(404)

    api = ApiClient(
        "energy_charts",
        "https://api.example.test",
        100,
        tmp_path,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        limiter=RateLimiter(100, sleep=lambda s: None),
        clock=lambda: datetime(2026, 11, 19, 22, tzinfo=UTC),  # before every mocked slot
    )
    client = EnergyChartsClient(api)
    clear(migrated_engine)
    from datetime import date

    assert load_generation(client, migrated_engine, date(2026, 11, 20), date(2026, 11, 26)) == (
        672 * 19,
        672,
    )
    assert (
        load_forecast_history(client, migrated_engine, date(2026, 11, 20), date(2026, 11, 26))
        == 4 * 672
    )
    snap = load_forecast_snapshot(client, migrated_engine, date(2026, 11, 27))
    assert snap == 4 * 672 + 96
    ftypes = {
        r.url.params["production_type"]: r.url.params["forecast_type"]
        for r in seen
        if r.url.path == "/v2/public_power_forecast" and r.url.params["start"] == "2026-11-27"
    }
    assert ftypes == {
        "solar": "current",
        "wind_onshore": "current",
        "wind_offshore": "current",
        "load": "day-ahead",
    }
    with migrated_engine.connect() as c:
        live_sources = (
            c.execute(text("SELECT DISTINCT source FROM generation_forecast ORDER BY 1"))
            .scalars()
            .all()
        )
    assert live_sources == ["energy_charts:current", "energy_charts:day-ahead"]
    clear(migrated_engine)


def test_new_issue_is_kept_next_to_old(migrated_engine: Engine) -> None:
    """A forecast with a new issue time adds rows; older issues are never overwritten."""
    clear(migrated_engine)
    body = load(f"public_power_forecast_load_day-ahead_{WEEK}.json")
    store_generation_forecast(migrated_engine, parse_power_forecast(body))
    live = parse_power_forecast(body, issue_time_utc=datetime(2026, 11, 19, 8, tzinfo=UTC))
    store_generation_forecast(migrated_engine, live)
    with migrated_engine.connect() as c:
        issues = c.execute(
            text("SELECT count(DISTINCT issue_time_utc) FROM generation_forecast")
        ).scalar_one()
    assert counts(migrated_engine)["generation_forecast"] == 2 * 672
    assert issues == 7 + 1  # 7 back-fill days + 1 live issue
    clear(migrated_engine)
