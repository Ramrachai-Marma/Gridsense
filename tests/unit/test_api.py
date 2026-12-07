"""API endpoints with FastAPI's TestClient (fake store and registry: no database, no MLflow)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gridsense.api import deps
from gridsense.api.main import app
from gridsense.models.baselines import day_index
from gridsense.timeutils import local_tz

DAY = date(2026, 12, 1)
ISSUE = pd.Timestamp("2026-11-30T09:00:00Z")
TZ = local_tz()

# Section 15 example request
EXAMPLE = {
    "energy_kwh": 44,
    "power_kw": 11,
    "earliest_start": "2026-12-01T18:00:00+01:00",
    "latest_end": "2026-12-02T07:00:00+01:00",
    "weight_cost": 0.8,
    "risk_mode": "p50",
}


def example_prices() -> pd.DataFrame:
    """Forecast for 2026-12-01 and 02: 120 EUR/MWh, cheap (40) from 01:15 to 05:15 local."""
    slots = pd.DatetimeIndex(np.concatenate([day_index(DAY), day_index(date(2026, 12, 2))]))
    local = slots.tz_convert(TZ)
    cheap = (local >= pd.Timestamp("2026-12-02T01:15", tz=TZ)) & (
        local < pd.Timestamp("2026-12-02T05:15", tz=TZ)
    )
    p50 = np.where(cheap, 40.0, 120.0)
    df = pd.DataFrame({"p10": p50 - 10, "p50": p50, "p90": p50 + 15}, index=slots)
    df["model_version"] = "gridsense-price:7"
    return df


class FakeStore:
    def __init__(self, up: bool = True) -> None:
        self.up = up
        self.calls: list[tuple[str, date]] = []
        self.prices = example_prices()
        self.published = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        self.share = pd.Series(50.0, index=self.prices.index)
        self.provider = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        self.evaluation = pd.DataFrame()
        self.drift: dict[str, Any] | None = None

    def ping(self) -> bool:
        return self.up

    def latest_drift(self) -> dict[str, Any] | None:
        return self.drift

    def pipeline_status(self) -> list[dict[str, Any]]:
        t = datetime(2026, 11, 30, 9, tzinfo=UTC)
        return [
            {"flow_name": "forecast", "status": "success", "started_at": t, "finished_at": t,
             "details": {}},
            {"flow_name": "monitor", "status": "failed", "started_at": t, "finished_at": None,
             "details": {"report_url": "https://example.org/drift.html"}},
        ]  # fmt: skip

    def latest_forecast(self, target: str, day: date) -> tuple[pd.DataFrame, str, pd.Timestamp]:
        self.calls.append((target, day))
        if day != DAY:
            raise LookupError(f"no {target} forecast stored for {day.isoformat()}")
        slots = day_index(day)
        p50 = np.linspace(70, 80, len(slots))
        rows = pd.DataFrame({"p10": p50 - 10, "p50": p50, "p90": p50 + 10}, index=slots)
        rows.iloc[-1] = np.nan  # a missing slot stays in the response as null
        return rows, "gridsense-price:7", ISSUE

    @staticmethod
    def _cut(obj: Any, first: datetime, end: datetime) -> Any:
        idx = pd.DatetimeIndex(obj.index)
        return obj[(idx >= pd.Timestamp(first)) & (idx < pd.Timestamp(end))]

    def forecast_range(self, target: str, first: datetime, end: datetime) -> pd.DataFrame:
        if target == "price":
            return self._cut(self.prices, first, end)
        share = self.share.to_frame("p50").assign(p10=np.nan, p90=np.nan, model_version="rs:1")
        return self._cut(share, first, end)

    def latest_slot(self, target: str) -> pd.Timestamp | None:
        return pd.DatetimeIndex(self.prices.index).max() if len(self.prices) else None

    def published_prices(self, first: datetime, end: datetime) -> pd.Series:
        return self._cut(self.published, first, end)

    def provider_renewable_share(self, first: datetime, end: datetime) -> pd.Series:
        return self._cut(self.provider, first, end)

    def evaluation_daily(self, target: str, since: date) -> pd.DataFrame:
        return self.evaluation


class FakeRegistry:
    def __init__(self) -> None:
        self.versions: dict[str, str | None] = {"price": "gridsense-price:7", "ren_share": None}

    def champion(self, target: str) -> str | None:
        return self.versions[target]

    def info(self, target: str) -> dict[str, Any] | None:
        if self.versions[target] is None:
            return None
        return {
            "target": target, "model_version": self.versions[target], "run_id": "abc",
            "trained_at": datetime(2026, 11, 28, 20, tzinfo=UTC),
            "registered_at": datetime(2026, 11, 28, 21, tzinfo=UTC),
            "train_window": ["2023-01-01", "2026-11-28"],
            "backtest_window": ["2026-06-02", "2026-11-28"],
            "backtest_metrics": {"mae": 27.86, "coverage_p10_p90": 0.785},
            "feature_version": "2", "features": ["price_lag_1d", "dow"],
            "top_drivers": [{"feature": "price_lag_1d", "mean_abs_shap": 52.3}],
            "git_sha": "baabaeb", "config_hash": "ba90", "dvc_snapshot_id": "c6ae.dir",
        }  # fmt: skip

    def backtest_daily(self, target: str) -> tuple[pd.DataFrame, str] | None:
        if self.versions[target] is None:
            return None
        days = [date(2026, 11, d) for d in range(1, 29)]
        df = pd.DataFrame({"delivery_date": days, "mae": 20.0, "baseline_mae": 40.0,
                           "coverage_p10_p90": 0.8, "n_slots": 96, "n_missing": 0,
                           "saving_eur": 2.5})  # fmt: skip
        return df, str(self.versions[target])


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry()


@pytest.fixture
def client(store: FakeStore, registry: FakeRegistry) -> Iterator[TestClient]:
    app.dependency_overrides[deps.get_store] = lambda: store
    app.dependency_overrides[deps.get_registry] = lambda: registry
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# --------------------------------------------------------------------------- health, forecast


def test_health_ok(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "ok"
    assert body["champion"] == {"price": "gridsense-price:7", "ren_share": None}
    assert body["time"][-6:] in ("+01:00", "+02:00")  # ISO 8601 with local offset
    assert [p["status"] for p in body["pipelines"]] == ["success", "failed"]
    assert body["drift_report"] == "https://example.org/drift.html"
    assert body["version"] == "dev"  # no RENDER_GIT_COMMIT locally


def test_health_reports_the_deployed_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The post-deploy smoke test waits for this commit (Step 7.6)."""
    monkeypatch.setenv("RENDER_GIT_COMMIT", " 717f293abc\n")
    assert client.get("/api/v1/health").json()["version"] == "717f293abc"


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
    assert {"/api/v1/health", "/api/v1/forecast", "/api/v1/recommend", "/api/v1/metrics/daily",
            "/api/v1/model"} <= set(paths)  # fmt: skip


# --------------------------------------------------------------------------------- recommend


def test_recommend_spec_example(client: TestClient) -> None:
    r = client.post("/api/v1/recommend", json=EXAMPLE)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["recommended_start"] == "2026-12-02T01:15:00+01:00"
    assert body["recommended_end"] == "2026-12-02T05:15:00+01:00"
    # 16 slots * 40 EUR/MWh * 11 kW / 4 / 1000 = 1.76; at 18:00 it would be 120 -> 5.28
    assert body["expected_cost_eur"] == 1.76
    assert body["cost_if_start_now_eur"] == 5.28
    assert body["expected_saving_eur"] == 3.52
    assert body["expected_saving_pct"] == 66.7
    assert body["cost_range_p10_p90_eur"] == [1.32, 2.42]
    assert body["mean_renewable_share_pct"] == 50.0
    assert body["model_version"] == "gridsense-price:7"
    assert body["n_slots"] == 16 and body["known_price_slots"] == 0


def test_recommend_uses_published_prices_where_known(client: TestClient, store: FakeStore) -> None:
    # the evening of 2026-12-01 is already published: 18:00-19:00 costs only 0
    evening = pd.date_range("2026-12-01T17:00Z", periods=16, freq="15min")
    store.published = pd.Series(0.0, index=evening)
    body = client.post("/api/v1/recommend", json={**EXAMPLE, "weight_cost": 1.0}).json()
    assert body["recommended_start"] == "2026-12-01T18:00:00+01:00"
    assert body["expected_cost_eur"] == 0.0
    assert body["known_price_slots"] == 16
    assert body["model_version"] == "published day-ahead prices"
    assert body["cost_range_p10_p90_eur"] == [0.0, 0.0]  # certain prices have no spread


def test_recommend_fills_share_from_provider(client: TestClient, store: FakeStore) -> None:
    store.share = store.share.iloc[:0]
    store.provider = pd.Series(70.0, index=store.prices.index)
    body = client.post("/api/v1/recommend", json=EXAMPLE).json()
    assert body["mean_renewable_share_pct"] == 70.0


def test_recommend_beyond_forecast_is_422_with_latest_slot(client: TestClient) -> None:
    late = {**EXAMPLE, "earliest_start": "2026-12-02T20:00:00+01:00",
            "latest_end": "2026-12-03T07:00:00+01:00", "weight_cost": 1.0}  # fmt: skip
    r = client.post("/api/v1/recommend", json=late)
    assert r.status_code == 422
    assert "latest available slot starts 2026-12-02T23:45:00+01:00" in r.json()["detail"]


def test_recommend_green_without_share_is_422(client: TestClient, store: FakeStore) -> None:
    store.share = store.share.iloc[:0]
    r = client.post("/api/v1/recommend", json=EXAMPLE)
    assert r.status_code == 422 and "renewable-share" in r.json()["detail"]


def test_recommend_window_too_short_is_422(client: TestClient) -> None:
    short = {**EXAMPLE, "latest_end": "2026-12-01T20:00:00+01:00"}
    r = client.post("/api/v1/recommend", json=short)
    assert r.status_code == 422 and "no start fits" in r.json()["detail"]


@pytest.mark.parametrize(
    "change",
    [
        {"energy_kwh": -1},
        {"risk_mode": "p99"},
        {"weight_cost": 2},
        {"earliest_start": "2026-12-01T18:00:00"},  # no offset
        {"contiguous": False},
    ],
)
def test_recommend_validation_is_422(client: TestClient, change: dict[str, Any]) -> None:
    r = client.post("/api/v1/recommend", json={**EXAMPLE, **change})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)


def test_recommend_requires_key_when_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deps.settings, "gridsense_api_key", "s3cret")
    assert client.post("/api/v1/recommend", json=EXAMPLE).status_code == 401
    ok = client.post("/api/v1/recommend", json=EXAMPLE, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200


# ---------------------------------------------------------------------------- metrics, model


def test_metrics_backtest_source(client: TestClient) -> None:
    r = client.get("/api/v1/metrics/daily", params={"days": 7, "source": "backtest"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "backtest" and len(body["days"]) == 7
    day = body["days"][-1]
    assert day["delivery_date"] == "2026-11-28"
    assert day["skill"] == pytest.approx(0.5) and day["saving_eur"] == 2.5
    assert day["model_version"] == "gridsense-price:7"


def test_metrics_live_source(client: TestClient, store: FakeStore) -> None:
    assert client.get("/api/v1/metrics/daily").json()["days"] == []
    store.evaluation = pd.DataFrame(
        {"delivery_date": [date(2026, 11, 30)], "target": ["price"],
         "model_version": ["gridsense-price:7"], "mae": [25.0], "rmse": [30.0],
         "pinball_p10": [np.nan], "coverage_p10_p90": [0.75], "baseline_mae": [50.0],
         "n_slots": [96], "created_at": [pd.Timestamp("2026-12-01", tz="UTC")]}
    )  # fmt: skip
    body = client.get("/api/v1/metrics/daily", params={"days": 30}).json()
    day = body["days"][0]
    assert day["mae"] == 25.0 and day["skill"] == 0.5 and day["pinball_p10"] is None
    # rolling monitor: 25 / backtest 27.86 = 0.90 -> ok
    assert day["mae_7d"] == 25.0 and day["ratio"] == pytest.approx(25 / 27.86)
    assert day["status"] == "ok"
    assert body["monitoring"] == {"backtest_mae": 27.86, "alert_ratio": 1.3,
                                  "consecutive_days": 3, "status": "ok", "streak": 0}  # fmt: skip


def test_metrics_live_alert_after_three_bad_days(client: TestClient, store: FakeStore) -> None:
    days = [date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30)]
    store.evaluation = pd.DataFrame(
        {"delivery_date": days, "target": "price", "model_version": "gridsense-price:7",
         "mae": 40.0, "baseline_mae": 50.0, "coverage_p10_p90": 0.5, "n_slots": 96,
         "created_at": pd.Timestamp("2026-12-01", tz="UTC")}
    )  # fmt: skip
    body = client.get("/api/v1/metrics/daily", params={"days": 30}).json()
    assert [d["status"] for d in body["days"]] == ["degraded", "degraded", "alert"]
    assert body["monitoring"]["status"] == "alert" and body["monitoring"]["streak"] == 3
    backtest = client.get("/api/v1/metrics/daily", params={"source": "backtest"}).json()
    assert backtest["monitoring"] is None


def test_metrics_errors(client: TestClient, registry: FakeRegistry) -> None:
    assert client.get("/api/v1/metrics/daily", params={"days": 0}).status_code == 422
    assert client.get("/api/v1/metrics/daily", params={"source": "x"}).status_code == 422
    r = client.get("/api/v1/metrics/daily", params={"source": "backtest", "target": "ren_share"})
    assert r.status_code == 404


def test_model_info(client: TestClient) -> None:
    r = client.get("/api/v1/model")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "gridsense-price:7"
    assert body["backtest_metrics"]["mae"] == 27.86
    assert body["features"] == ["price_lag_1d", "dow"]
    assert body["top_drivers"][0]["feature"] == "price_lag_1d"
    assert body["trained_at"].startswith("2026-11-28T20:00:00")
    assert client.get("/api/v1/model", params={"target": "ren_share"}).status_code == 404
    assert body["drift"] is None  # no drift check yet


DRIFT = {"checked_at": datetime(2026, 12, 7, 16, 30, tzinfo=UTC), "drift_share": 0.68,
         "threshold": 0.5, "retrain_suggested": True, "n_drifted": 21, "n_columns": 31,
         "drifted_columns": ["load_fc_mw", "temp_fc"], "empty_columns": ["load_fc_mw"],
         "unused_columns": ["wind_fc_mw"], "report_url": "https://ramrachai-marma.github.io/Gridsense/drift/latest.html",
         "current_days": ["2026-12-02"]}  # fmt: skip


def test_model_info_and_health_link_the_latest_drift_report(
    client: TestClient, store: FakeStore
) -> None:
    store.drift = DRIFT
    drift = client.get("/api/v1/model").json()["drift"]
    assert drift["drift_share"] == 0.68 and drift["retrain_suggested"] is True
    assert drift["empty_columns"] == ["load_fc_mw"] and drift["unused_columns"] == ["wind_fc_mw"]
    assert drift["report_url"].endswith("/drift/latest.html")
    assert drift["checked_at"] == "2026-12-07T16:30:00Z"
    health = client.get("/api/v1/health").json()
    assert health["drift_report"] == DRIFT["report_url"]


# ----------------------------------------------------------------------------- dependencies


def test_api_key_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(deps.settings, "gridsense_api_key", "")
    deps.require_api_key(None)  # no key configured -> open
    monkeypatch.setattr(deps.settings, "gridsense_api_key", "s3cret")
    deps.require_api_key("s3cret")
    with pytest.raises(HTTPException) as err:
        deps.require_api_key("wrong")
    assert err.value.status_code == 401


def test_registry_survives_mlflow_down(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import mlflow

    calls = []

    class Down:
        def get_model_version_by_alias(self, name: str, alias: str) -> None:
            calls.append(name)
            raise ConnectionError("read timed out")

    monkeypatch.setattr(mlflow, "MlflowClient", Down)
    monkeypatch.setattr("gridsense.models.registry.setup_mlflow", lambda name: None)
    reg = deps.Registry()
    # alembic's fileConfig (migration tests) disables existing loggers in the same session
    monkeypatch.setattr(deps.log, "disabled", False)
    monkeypatch.setattr(deps.log, "propagate", True)
    with caplog.at_level("WARNING", logger="gridsense.api.deps"):
        assert reg.champion("price") is None
    # the reason reaches the platform logs (Render)
    assert "champion lookup for price failed: ConnectionError: read timed out" in caplog.text
    assert reg.info("price") is None and reg.backtest_daily("price") is None
    assert len(calls) == 1  # a failure is cached briefly ...
    now = deps.time.monotonic()
    monkeypatch.setattr(deps.time, "monotonic", lambda: now + deps.FAILURE_TTL_S + 1)
    reg.champion("price")
    assert len(calls) == 2  # ... and retried after FAILURE_TTL_S, not CACHE_TTL_S


def test_registry_reads_champion_run(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Against a real (SQLite) MLflow: version, info, backtest daily + business saving."""
    import json

    import mlflow

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path.as_posix()}/m.db")
    monkeypatch.setattr("gridsense.models.registry.setup_mlflow", lambda name: None)
    (tmp_path / "features.json").write_text(json.dumps(["price_lag_1d"]))
    pd.DataFrame({"mean_abs_shap": [3.0]}, index=["price_lag_1d"]).to_csv(
        tmp_path / "shap_importance_p50.csv"
    )
    pd.DataFrame({"delivery_date": ["2026-11-27", "2026-11-28"], "mae": [10.0, 12.0],
                  "baseline_mae": [20.0, 24.0]}).to_csv(tmp_path / "backtest_daily.csv",
                                                       index=False)  # fmt: skip

    class Echo(mlflow.pyfunc.PythonModel):  # type: ignore[misc]
        def predict(self, context: object, model_input: pd.DataFrame) -> pd.DataFrame:
            return model_input

    mlflow.set_experiment("gridsense-price")
    with mlflow.start_run() as run:
        for name in ("features.json", "shap_importance_p50.csv", "backtest_daily.csv"):
            mlflow.log_artifact(str(tmp_path / name), artifact_path="training")
        mlflow.log_metrics({"backtest_mae": 11.0})
        mlflow.log_params({"test_start": "2026-11-27", "test_end": "2026-11-28"})
        mlflow.set_tags({"feature_version": "2", "git_sha": "abc"})
        mlflow.pyfunc.log_model(name="model", python_model=Echo(),
                                registered_model_name="gridsense-price")  # fmt: skip
    mlflow.MlflowClient().set_registered_model_alias("gridsense-price", "champion", "1")
    mlflow.set_experiment("gridsense-backtests")
    with mlflow.start_run():
        mlflow.set_tags({"kind": "business", "model": "gridsense-price:1"})
        pd.DataFrame({"delivery_date": ["2026-11-28"], "saving_eur": [3.0]}).to_csv(
            tmp_path / "business_daily.csv", index=False
        )
        mlflow.log_artifact(str(tmp_path / "business_daily.csv"), artifact_path="business")

    reg = deps.Registry()
    assert reg.champion("price") == "gridsense-price:1"
    info = reg.info("price")
    assert info is not None
    assert info["run_id"] == run.info.run_id and info["features"] == ["price_lag_1d"]
    assert info["backtest_metrics"] == {"mae": 11.0}
    assert info["top_drivers"] == [{"feature": "price_lag_1d", "mean_abs_shap": 3.0}]
    found = reg.backtest_daily("price")
    assert found is not None
    daily, version = found
    assert version == "gridsense-price:1"
    assert daily["saving_eur"].tolist()[1] == 3.0 and np.isnan(daily["saving_eur"].iloc[0])
    assert reg.champion("ren_share") is None


def test_store_ping_false_on_error() -> None:
    from sqlalchemy import create_engine

    engine = create_engine("postgresql+psycopg://x:y@127.0.0.1:1/none",
                           connect_args={"connect_timeout": 1})  # fmt: skip
    assert deps.Store(engine).ping() is False


def test_recommend_window_wholly_beyond_forecast_names_latest_slot(client: TestClient) -> None:
    later = {**EXAMPLE, "earliest_start": "2026-12-05T18:00:00+01:00",
             "latest_end": "2026-12-06T07:00:00+01:00", "weight_cost": 1.0}  # fmt: skip
    r = client.post("/api/v1/recommend", json=later)
    assert r.status_code == 422
    assert "latest available slot starts 2026-12-02T23:45:00+01:00" in r.json()["detail"]


def test_recommend_nothing_stored(client: TestClient, store: FakeStore) -> None:
    store.prices = store.prices.iloc[:0]
    r = client.post("/api/v1/recommend", json={**EXAMPLE, "weight_cost": 1.0})
    assert r.status_code == 422 and "no forecast stored yet" in r.json()["detail"]


# -------------------------------------------------------------------- start-up (Step 7.4)


def test_startup_loads_champions_in_background(client: TestClient) -> None:
    import time

    for _ in range(50):
        if app.state.warmup.get("status") == "done":
            break
        time.sleep(0.1)
    assert app.state.warmup["status"] == "done"
    assert app.state.warmup["loaded"] == {"price": "gridsense-price:7", "ren_share": None}


def test_warm_up_never_raises() -> None:
    class Broken:
        def info(self, target: str) -> None:
            raise ConnectionError("registry asleep")

        def backtest_daily(self, target: str) -> None:
            return None

    loaded = deps.warm_up(Broken())  # type: ignore[arg-type]
    assert loaded == {"price": "error: ConnectionError", "ren_share": "error: ConnectionError"}


def test_startup_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIDSENSE_WARMUP", "0")
    app.dependency_overrides[deps.get_store] = FakeStore
    with TestClient(app):
        assert app.state.warmup == {"status": "disabled"}
    app.dependency_overrides.clear()
