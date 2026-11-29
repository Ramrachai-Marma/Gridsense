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
    with migrated_engine.begin() as conn:
        conn.execute(text("TRUNCATE predictions"))
    yield migrated_engine


@pytest.fixture
def client(engine: Engine) -> Iterator[TestClient]:
    app.dependency_overrides[deps.get_store] = lambda: deps.Store(engine)
    app.dependency_overrides[deps.get_champion] = lambda: lambda target: None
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
    assert body["issue_time"] == "2026-11-30T10:00:00+01:00"
    assert len(body["slots"]) == 96
    assert body["slots"][0]["p50"] == 20.0 and body["slots"][-1]["p50"] is None

    assert client.get("/api/v1/forecast", params={"date": "2026-12-02"}).status_code == 404
    ren = client.get("/api/v1/forecast", params={"date": DAY.isoformat(), "target": "ren_share"})
    assert ren.status_code == 404
    health = client.get("/api/v1/health")
    assert health.status_code == 200 and health.json()["database"] == "ok"
