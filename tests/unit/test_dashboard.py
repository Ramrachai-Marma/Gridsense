"""Dashboard pages rendered with Streamlit's AppTest against the real API app (fake data).

The dashboard talks HTTP to the API only; here its client is wired to FastAPI's TestClient
transport, with the store/registry fakes from ``test_api``.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime
from pathlib import Path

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
    assert at.title[0].value == "Tomorrow"
    labels = [m.label for m in at.metric]
    assert labels == ["Average price", "Lowest slot", "Highest slot", "Cheapest 4 h"]
    assert at.metric[3].value == "00:00–04:00"  # the fake curve rises over the day
    assert len(at.get("plotly_chart")) == 2
    assert "gridsense-price:7" in captions(at) and "Last updated 2026-11-30 10:00" in captions(at)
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


def test_model_page() -> None:
    at = run_page("model_page")
    values = [m.value for m in at.metric]
    assert "gridsense-price:7" in values
    assert any("no ren_share champion" in i.value for i in at.info)
    assert len(at.dataframe) == 1  # pipeline runs
    assert any("drift.html" in m.value for m in at.markdown)
    assert "SMARD.de" in captions(at)


def test_default_plan_window() -> None:
    tz = dashboard.TZ
    start, end = dashboard.default_plan(datetime(2026, 11, 30, 12, tzinfo=tz))
    assert start.isoformat() == "2026-11-30T18:00:00+01:00"
    assert end.isoformat() == "2026-12-01T07:00:00+01:00"
    late, _ = dashboard.default_plan(datetime(2026, 11, 30, 20, 5, tzinfo=tz))
    assert late.isoformat() == "2026-11-30T20:15:00+01:00"


def test_cheapest_window_request_is_dst_aware() -> None:
    req = dashboard.cheapest_window_request(date(2026, 10, 25))  # 25-hour day
    assert req["earliest_start"] == "2026-10-25T00:00:00+02:00"
    assert req["latest_end"] == "2026-10-26T00:00:00+01:00"


def test_api_client_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(503, text="down")
        return httpx.Response(422, json={"detail": [{"msg": "bad"}]})

    client = dashboard.Api("http://x", api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(dashboard.ApiError) as err:
        client.health()
    assert err.value.status == 503 and err.value.detail == "down"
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
