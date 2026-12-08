"""forecast_daily writes D+1 predictions; the API reads them back from PostgreSQL."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from gridsense.api import deps
from gridsense.api.main import app
from gridsense.models.forecast import Champion, forecast_daily, tomorrow, write_predictions
from gridsense.timeutils import forecast_cutoff

DAY = date(2026, 12, 1)


class Constant:
    """Stands in for the pyfunc champion: fixed quantiles per row."""

    def __init__(self, p50: float) -> None:
        self.p50 = p50

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        n = len(features)
        return pd.DataFrame({"p10": np.full(n, self.p50 - 5), "p50": np.full(n, self.p50),
                             "p90": np.full(n, self.p50 + 5)})  # fmt: skip


@pytest.fixture
def engine(migrated_engine: Engine) -> Iterator[Engine]:
    tables = "TRUNCATE predictions, prices, renewable_share, pipeline_runs"
    with migrated_engine.begin() as conn:
        conn.execute(text(tables))
    yield migrated_engine
    with migrated_engine.begin() as conn:  # leave the shared test database as found
        conn.execute(text(tables))


class NoRegistry:
    def champion(self, target: str) -> None:
        return None


@pytest.fixture
def client(engine: Engine) -> Iterator[TestClient]:
    app.dependency_overrides[deps.get_store] = lambda: deps.Store(engine)
    app.dependency_overrides[deps.get_registry] = lambda: NoRegistry()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def loader(target: str) -> Champion | None:
    if target == "price":
        return Champion(Constant(80.0), "gridsense-price:1")
    return None  # no renewable-share champion registered


def test_forecast_daily_stores_96_slots_issued_at_cutoff(engine: Engine) -> None:
    now = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)  # after the cutoff
    summary = forecast_daily(engine, DAY, now=now, loader=loader)
    assert summary["price"]["slots"] == 96 and summary["ren_share"] == "no champion"
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT issue_time_utc, model_version, count(*) FROM predictions GROUP BY 1, 2"
            )  # fmt: skip
        ).all()
    assert rows == [(forecast_cutoff(DAY), "gridsense-price:1", 96)]
    # re-running the same issue replaces the rows (idempotent)
    forecast_daily(engine, DAY, now=now, loader=loader)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM predictions")).scalar() == 96


def test_forecast_daily_before_cutoff_issues_now(engine: Engine) -> None:
    now = datetime(2026, 11, 30, 7, 30, tzinfo=UTC)  # 08:30 local, before 10:00
    summary = forecast_daily(engine, DAY, now=now, loader=loader)
    assert summary["issue_time"] == now.isoformat()
    assert tomorrow(now) == DAY


def test_api_serves_latest_issue(engine: Engine, client: TestClient) -> None:
    slots = pd.date_range("2026-11-30T23:00Z", periods=96, freq="15min")
    old = pd.DataFrame({"p10": 1.0, "p50": 2.0, "p90": 3.0}, index=slots)
    new = pd.DataFrame({"p10": 10.0, "p50": 20.0, "p90": 30.0}, index=slots[:95])
    cutoff = forecast_cutoff(DAY)
    write_predictions(engine, old, "price", "gridsense-price:1", cutoff - timedelta(days=1), "a")
    write_predictions(engine, new, "price", "gridsense-price:2", cutoff, "b")

    r = client.get("/api/v1/forecast", params={"date": DAY.isoformat()})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "gridsense-price:2"
    assert body["issue_time"] == "2026-11-30T10:30:00+01:00"
    assert len(body["slots"]) == 96
    assert body["slots"][0]["p50"] == 20.0 and body["slots"][-1]["p50"] is None

    assert client.get("/api/v1/forecast", params={"date": "2026-12-02"}).status_code == 404
    ren = client.get("/api/v1/forecast", params={"date": DAY.isoformat(), "target": "ren_share"})
    assert ren.status_code == 404
    health = client.get("/api/v1/health")
    assert health.status_code == 200 and health.json()["database"] == "ok"


def test_store_reads_recommend_inputs(engine: Engine) -> None:
    """Latest issue per slot, published prices and the provider share come from PostgreSQL."""
    store = deps.Store(engine)
    slots = pd.date_range("2026-11-30T23:00Z", periods=4, freq="15min")
    cutoff = forecast_cutoff(DAY)
    write_predictions(engine, pd.DataFrame({"p10": 1.0, "p50": 2.0, "p90": 3.0}, index=slots),
                      "price", "gridsense-price:1", cutoff - timedelta(days=1), "a")  # fmt: skip
    write_predictions(engine, pd.DataFrame({"p10": 5.0, "p50": 6.0, "p90": 7.0}, index=slots[:2]),
                      "price", "gridsense-price:2", cutoff, "b")  # fmt: skip
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO prices (ts_utc, bzn, price_eur_mwh, resolution_min, source, "
                          "ingested_at) "
                          "VALUES (:ts, 'DE-LU', 99.0, 15, 'test', now())"),
                     {"ts": slots[0].to_pydatetime()})  # fmt: skip
        conn.execute(text("INSERT INTO renewable_share (ts_utc, kind, issue_time_utc, share_pct) "
                          "VALUES (:ts, 'provider_forecast', :issue, 61.5)"),
                     {"ts": slots[3].to_pydatetime(), "issue": cutoff})  # fmt: skip
    first, end = slots[0].to_pydatetime(), (slots[-1] + timedelta(minutes=15)).to_pydatetime()
    fc = store.forecast_range("price", first, end)
    assert fc["p50"].tolist() == [6.0, 6.0, 2.0, 2.0]
    assert fc["model_version"].tolist()[1:3] == ["gridsense-price:2", "gridsense-price:1"]
    assert store.published_prices(first, end).tolist() == [99.0]
    assert store.provider_renewable_share(first, end).tolist() == [61.5]
    assert store.evaluation_daily("price", DAY).empty
    assert store.latest_slot("price") == slots[-1]
    assert store.latest_slot("ren_share") is None
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO pipeline_runs (flow_name, started_at, status, details) "
                          "VALUES ('forecast', now(), 'success', '{}'), "
                          "('forecast', now() - interval '1 day', 'failed', '{}')"))  # fmt: skip
    runs = store.pipeline_status()
    assert [(r["flow_name"], r["status"]) for r in runs] == [("forecast", "success")]
    assert store.latest_drift() is None
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO pipeline_runs (flow_name, started_at, status, details) VALUES "
            "('monitor', now() - interval '1 day', 'success', '{\"drift\": {\"drift_share\": "
            "0.4, \"latest_url\": \"https://x/drift/latest.html\"}}'), "
            "('monitor', now(), 'skipped', '{\"reason\": \"already monitored\"}')"))  # fmt: skip
    drift = store.latest_drift()
    assert drift is not None and drift["drift_share"] == 0.4  # the skipped run has no drift
    assert drift["report_url"] == "https://x/drift/latest.html"
