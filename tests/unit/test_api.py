"""API health and forecast endpoints with FastAPI's TestClient (no database, no MLflow)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gridsense.api import deps
from gridsense.api.main import app
from gridsense.models.baselines import day_index

DAY = date(2026, 12, 1)
ISSUE = pd.Timestamp("2026-11-30T09:00:00Z")


class FakeStore:
    def __init__(self, up: bool = True) -> None:
        self.up = up
        self.calls: list[tuple[str, date]] = []

    def ping(self) -> bool:
        return self.up

    def latest_forecast(self, target: str, day: date) -> tuple[pd.DataFrame, str, pd.Timestamp]:
        self.calls.append((target, day))
        if day != DAY:
            raise LookupError(f"no {target} forecast stored for {day.isoformat()}")
        slots = day_index(day)
        p50 = np.linspace(70, 80, len(slots))
        rows = pd.DataFrame({"p10": p50 - 10, "p50": p50, "p90": p50 + 10}, index=slots)
        rows.iloc[-1] = np.nan  # a missing slot stays in the response as null
        return rows, "gridsense-price:7", ISSUE


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def client(store: FakeStore) -> Iterator[TestClient]:
    app.dependency_overrides[deps.get_store] = lambda: store
    app.dependency_overrides[deps.get_champion] = lambda: {
        "price": "gridsense-price:7", "ren_share": None
    }.get  # fmt: skip
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_ok(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "ok"
    assert body["champion"] == {"price": "gridsense-price:7", "ren_share": None}
    assert body["time"][-6:] in ("+01:00", "+02:00")  # ISO 8601 with local offset


def test_health_degraded_when_db_down(client: TestClient, store: FakeStore) -> None:
    store.up = False
    r = client.get("/api/v1/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded" and r.json()["database"] == "unreachable"


def test_forecast_matches_spec_example_format(client: TestClient) -> None:
    r = client.get("/api/v1/forecast", params={"date": "2026-12-01", "target": "price"})
    assert r.status_code == 200
    body = r.json()
    assert body["delivery_date"] == "2026-12-01"
    assert body["bzn"] == "DE-LU" and body["target"] == "price" and body["unit"] == "EUR/MWh"
    assert body["model_version"] == "gridsense-price:7"
    assert body["issue_time"] == "2026-11-30T10:00:00+01:00"
    slots = body["slots"]
    assert len(slots) == 96
    assert slots[0] == {"start": "2026-12-01T00:00:00+01:00", "p10": 60.0, "p50": 70.0,
                        "p90": 80.0}  # fmt: skip
    assert slots[1]["start"] == "2026-12-01T00:15:00+01:00"
    assert slots[-1]["p50"] is None


def test_forecast_ren_share_unit(client: TestClient) -> None:
    r = client.get("/api/v1/forecast", params={"date": "2026-12-01", "target": "ren_share"})
    assert r.status_code == 200 and r.json()["unit"] == "%"


def test_forecast_defaults_to_tomorrow(
    client: TestClient, store: FakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gridsense.api.main.tomorrow", lambda: DAY)
    assert client.get("/api/v1/forecast").status_code == 200
    assert store.calls[-1] == ("price", DAY)


def test_forecast_missing_is_404(client: TestClient) -> None:
    r = client.get("/api/v1/forecast", params={"date": "2026-12-05"})
    assert r.status_code == 404
    assert r.json()["detail"] == "no price forecast stored for 2026-12-05"


@pytest.mark.parametrize(
    "params",
    [{"date": "2026-13-01"}, {"date": "tomorrow"}, {"date": "2026-12-01", "target": "co2"}],
)
def test_forecast_bad_query_is_422(client: TestClient, params: dict[str, str]) -> None:
    r = client.get("/api/v1/forecast", params=params)
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)  # Pydantic error details


def test_docs_are_served(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/v1/health", "/api/v1/forecast"} <= set(paths)


def test_api_key_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(deps.settings, "gridsense_api_key", "")
    deps.require_api_key(None)  # no key configured -> open
    monkeypatch.setattr(deps.settings, "gridsense_api_key", "s3cret")
    deps.require_api_key("s3cret")
    with pytest.raises(HTTPException) as err:
        deps.require_api_key("wrong")
    assert err.value.status_code == 401


def test_champion_lookup_survives_mlflow_down(monkeypatch: pytest.MonkeyPatch) -> None:
    deps._champion_cache.clear()

    def boom(name: str, alias: str) -> str:
        raise ConnectionError("down")

    monkeypatch.setattr("gridsense.models.registry.alias_version", boom)
    monkeypatch.setattr("gridsense.models.registry.setup_mlflow", lambda name: None)
    assert deps.get_champion()("price") is None
    monkeypatch.setattr("gridsense.models.registry.alias_version", lambda n, a: "3")
    assert deps.get_champion()("price") is None  # cached for CHAMPION_TTL_S
    deps._champion_cache.clear()
    assert deps.get_champion()("price") == "gridsense-price:3"
    deps._champion_cache.clear()


def test_store_ping_false_on_error() -> None:
    from sqlalchemy import create_engine

    engine = create_engine("postgresql+psycopg://x:y@127.0.0.1:1/none",
                           connect_args={"connect_timeout": 1})  # fmt: skip
    assert deps.Store(engine).ping() is False
