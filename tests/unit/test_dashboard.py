"""Dashboard pages rendered with Streamlit's AppTest against the real API app (fake data).

The dashboard talks HTTP to the API only; here its client is wired to FastAPI's TestClient
transport, with the store/registry fakes from ``test_api``.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))

import app as dashboard  # noqa: E402

PAGE = """
import sys
sys.path[:0] = [{root!r}, {dash!r}]
from fastapi.testclient import TestClient
import app
from gridsense.api import deps
from gridsense.api.main import app as api_app
from tests.unit.test_api import DAY, FakeRegistry, FakeStore

store = FakeStore()
{setup}
api_app.dependency_overrides[deps.get_store] = lambda: store
api_app.dependency_overrides[deps.get_registry] = lambda: FakeRegistry()
transport = TestClient(api_app)._transport
client = app.Api("http://testserver", transport=transport)
app.datetime = type("D", (app.datetime,), {{"now": staticmethod(
    lambda tz=None: app.datetime({now}, 12, tzinfo=app.TZ))}})
app.{page}(client)
"""


def source(page: str, setup: str = "", now: str = "2026, 11, 30") -> str:
    """Script for one page; ``now`` is the (local, noon) day the dashboard believes it is."""
    return PAGE.format(root=str(ROOT), dash=str(ROOT / "dashboard"), page=page, setup=setup,
                       now=now)  # fmt: skip


def run_page(
    page: str, setup: str = "", submit: bool = False, now: str = "2026, 11, 30"
) -> AppTest:
    src = source(page, setup, now)
    at = AppTest.from_string(src, default_timeout=60).run()
    if submit:
        at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def captions(at: AppTest) -> str:
    return " ".join(c.value for c in at.caption)


def test_tomorrow_page() -> None:
    at = run_page("tomorrow_page")
    assert at.title[0].value == "Day-ahead electricity forecast"
    assert any("cheapest and greenest hours" in m.value for m in at.markdown)
    assert at.expander[0].label == "How it works"
    assert "8 times out of 10" in at.expander[0].markdown[0].value
    labels = [m.label for m in at.metric]
    assert labels == [
        "Average price",
        "Lowest 15-min slot",
        "Highest 15-min slot",
        "Cheapest 4-hour window",
    ]
    assert at.metric[3].value == "00:00–04:00"  # the fake curve rises over the day
    assert len(at.get("plotly_chart")) == 2
    assert "price model v7" in captions(at) and "issued Mon 30 Nov, 10:00" in captions(at)
    assert "before the 12:00 auction" in captions(at)
    assert all(m.delta is None or "at " in m.delta or "avg" in m.delta or "P50" in m.delta
               for m in at.metric)  # fmt: skip
    assert "SMARD.de" in captions(at) and "Open-Meteo" in captions(at)


def test_tomorrow_page_without_forecast() -> None:
    at = run_page("tomorrow_page", setup="store.latest_forecast = lambda t, d: (_ for _ in ())"
                  ".throw(LookupError('no price forecast stored for 2026-12-01'))")  # fmt: skip
    assert at.info[0].value == "no price forecast stored for 2026-12-01"
    assert "SMARD.de" in captions(at)


def test_plan_page_shows_recommendation() -> None:
    at = run_page("plan_page", submit=True, now="2026, 12, 1")  # the spec example window
    assert "Start at **Wed 01:15**" in at.success[0].value
    values = {m.label: m.value for m in at.metric}
    assert values["Expected cost"] == "€1.76"
    assert values["Saving vs. starting now"] == "€3.52"
    assert values["Cost range P10–P90"] == "€1.32 – €2.42"
    assert len(at.get("plotly_chart")) == 1


def test_plan_page_shows_api_error() -> None:
    src = source("plan_page", "store.prices = store.prices.iloc[:0]", now="2026, 12, 1")
    at = AppTest.from_string(src, default_timeout=60).run()
    at.button[0].click().run()
    assert "no forecast stored yet" in at.error[0].value


def test_performance_page_falls_back_to_backtest() -> None:
    at = run_page("performance_page")
    assert "walk-forward backtest" in at.info[0].value
    values = {m.label: m.value for m in at.metric}
    assert values["Skill"] == "0.50" and values["Coverage P10–P90"] == "80.0%"
    assert len(at.get("plotly_chart")) == 3  # MAE, coverage, cumulative saving
    assert "€70.00 over 28 days" in captions(at)


LIVE = """
import pandas as pd
from datetime import date, timedelta
days = [date(2026, 11, 25) + timedelta(days=i) for i in range(5)]
store.evaluation = pd.DataFrame({"delivery_date": days, "target": "price",
    "model_version": "gridsense-price:7", "mae": [20.0, 20.0, 60.0, 60.0, 60.0],
    "baseline_mae": 50.0, "coverage_p10_p90": 0.8, "n_slots": 96,
    "created_at": pd.Timestamp("2026-11-30", tz="UTC")})
"""


def test_performance_page_live_with_monitoring_badge() -> None:
    at = run_page("performance_page", setup=LIVE, now="2026, 11, 30")
    assert not at.info  # live data, no backtest fallback
    # 7-day MAE 33.3 / 27.86 = 1.20 (ok), then 40.0 (1.44) and 44.0 (1.58): degraded 2 days
    assert "Monitoring: **degraded** for 2 day(s) in a row" in at.warning[0].value
    assert "1.3 × backtest MAE (27.86 EUR/MWh) on 3 days in a row" in at.warning[0].value
    assert len(at.get("plotly_chart")) == 2  # MAE (+ 7-day line, alert limit), coverage


def test_model_page() -> None:
    at = run_page("model_page")
    values = [m.value for m in at.metric]
    assert "v7" in values
    assert any("no ren_share champion" in i.value for i in at.info)
    assert len(at.dataframe) == 1  # pipeline runs
    assert any("drift.html" in m.value for m in at.markdown)
    assert "SMARD.de" in captions(at)


def test_model_page_drift_section() -> None:
    setup = "from tests.unit.test_api import DRIFT; store.drift = DRIFT"
    at = run_page("model_page", setup=setup)
    values = {m.label: m.value for m in at.metric}
    assert values["Drifted features"] == "21 / 31" and values["Drift share"] == "68%"
    assert "retraining is suggested" in at.warning[0].value
    assert "`load_fc_mw`" in at.error[0].value
    assert any("never used" in c.value and "`wind_fc_mw`" in c.value for c in at.caption)
    assert any("Open the latest drift report" in m.value and "latest.html" in m.value
               for m in at.markdown)  # fmt: skip


def test_default_plan_window() -> None:
    tz = dashboard.TZ
    start, end = dashboard.default_plan(datetime(2026, 11, 30, 12, tzinfo=tz))
    assert start.isoformat() == "2026-11-30T18:00:00+01:00"
    assert end.isoformat() == "2026-12-01T07:00:00+01:00"
    late, _ = dashboard.default_plan(datetime(2026, 11, 30, 20, 5, tzinfo=tz))
    assert late.isoformat() == "2026-11-30T20:15:00+01:00"


def test_every_model_input_has_a_readable_label() -> None:
    from gridsense.features.build import FEATURE_COLUMNS, MISSING_FLAGS

    missing = [f for f in FEATURE_COLUMNS if f not in MISSING_FLAGS
               and f not in dashboard.FEATURE_LABELS]  # fmt: skip
    assert not missing


def test_short_version() -> None:
    assert dashboard.short_version("gridsense-price:3") == "v3"
    assert dashboard.short_version("published day-ahead prices") == "published day-ahead prices"


def test_cheapest_window_request_is_dst_aware() -> None:
    req = dashboard.cheapest_window_request(date(2026, 10, 25))  # 25-hour day
    assert req["earliest_start"] == "2026-10-25T00:00:00+02:00"
    assert req["latest_end"] == "2026-10-26T00:00:00+01:00"


def test_api_client_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(500, text="down")
        return httpx.Response(422, json={"detail": [{"msg": "bad"}]})

    client = dashboard.Api("http://x", api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(dashboard.ApiError) as err:
        client.health()
    assert err.value.status == 500 and err.value.detail == "down"
    with pytest.raises(dashboard.ApiError, match="bad"):
        client.metrics(7, "price", "live")

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(dashboard.ApiError, match="not reachable"):
        dashboard.Api("http://x", transport=httpx.MockTransport(broken)).model("price")


def test_api_reads_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIDSENSE_API_URL", "http://api:8000")
    assert dashboard.api().base_url == "http://api:8000"
    monkeypatch.delenv("GRIDSENSE_API_URL")
    assert dashboard.api().base_url == "http://localhost:8000"
    assert datetime.now(UTC)  # module imports cleanly outside Streamlit


# ------------------------------------------------------ Streamlit Community Cloud (Step 7.5)


def test_requirements_match_uv_lock() -> None:
    import tomllib

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"]: p["version"] for p in lock["package"]}
    lines = (ROOT / "dashboard" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert set(pins) == {"streamlit", "plotly", "httpx", "pandas"}
    assert pins == {name: locked[name] for name in pins}


def test_setting_prefers_streamlit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIDSENSE_API_URL", "http://from-env:8000")
    assert dashboard.setting("GRIDSENSE_API_URL") == "http://from-env:8000"  # no secrets file
    monkeypatch.setattr(dashboard.st, "secrets", {"GRIDSENSE_API_URL": "https://x.onrender.com"})
    assert dashboard.setting("GRIDSENSE_API_URL") == "https://x.onrender.com"
    monkeypatch.delenv("GRIDSENSE_API_URL")
    monkeypatch.setattr(dashboard.st, "secrets", {})
    assert (
        dashboard.setting("GRIDSENSE_API_URL", "http://localhost:8000") == "http://localhost:8000"
    )


def sleepy_api(cold_answers: list[httpx.Response | Exception]) -> tuple[dashboard.Api, list]:
    """Client whose first answers come from ``cold_answers``, then the real health JSON."""
    events: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if cold_answers:
            answer = cold_answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return httpx.Response(200, json={"status": "ok"})

    client = dashboard.Api("http://x", transport=httpx.MockTransport(handler), retry_s=0.01,
                           wake_timeout_s=5, on_wait=lambda s: events.append("wait"),
                           on_ready=lambda: events.append("ready"))  # fmt: skip
    return client, events


def test_cold_api_is_retried_with_notice() -> None:
    client, events = sleepy_api([
        httpx.ConnectError("refused"),
        httpx.Response(502, text="<html>Bad gateway</html>"),
        httpx.Response(503, text="Service Unavailable"),
    ])  # fmt: skip
    assert client.health() == {"status": "ok"}
    assert events == ["wait", "wait", "wait", "ready"]


def test_api_own_503_is_not_mistaken_for_a_cold_start() -> None:
    body = {"status": "degraded", "database": "unreachable"}
    client, events = sleepy_api([httpx.Response(503, json=body)])
    with pytest.raises(dashboard.ApiError) as err:
        client.health()
    assert err.value.status == 503 and events == []


def test_gives_up_after_the_wake_timeout() -> None:
    client, events = sleepy_api([httpx.ConnectError("refused")] * 1000)
    client.wake_timeout_s = 0.05
    with pytest.raises(dashboard.ApiError, match="not reachable .* after"):
        client.health()
    assert events and events[-1] == "wait"


def test_footer_has_attribution_and_hosting_note() -> None:
    at = run_page("tomorrow_page")
    text = captions(at)
    for source in ("SMARD.de", "energy-charts.info", "Open-Meteo"):
        assert source in text
    assert "free tiers" in text and "Developed by **Ramrachai Marma**" in text


def test_brand_assets_exist() -> None:
    """Logo, icon and theme ship with the app (Streamlit Cloud and the Docker image)."""
    root = Path(dashboard.__file__).resolve().parent
    assert (root / "logo.svg").exists() and (root / "icon.svg").exists()
    assert (root / "style.css").exists() and (root / "hero.svg").exists()
    assert "<" not in (root / "style.css").read_text(encoding="utf-8")  # the sanitizer drops it
    docker = (root.parent / "docker" / "dashboard.Dockerfile").read_text(encoding="utf-8")
    assert "dashboard/style.css dashboard/hero.svg" in docker
    config = (root.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'primaryColor = "#1f6feb"' in config and 'toolbarMode = "viewer"' in config


def test_dashboard_uses_material_icons_not_emoji() -> None:
    """Professional, theme-coloured icons (Material Symbols) instead of emoji."""
    source = Path(dashboard.__file__).read_text(encoding="utf-8")
    emoji = [ch for ch in source if 0x1F300 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF]
    assert emoji == []
    assert source.count('icon=":material/') == 10 and 'page_icon=":material/bolt:"' in source


def test_pipeline_status_colours() -> None:
    assert dashboard.status_style("success").startswith("color: #1a7f37")
    assert dashboard.status_style("failed").startswith("color: #cf222e")
    assert dashboard.status_style("skipped").startswith("color: #6e7781")
