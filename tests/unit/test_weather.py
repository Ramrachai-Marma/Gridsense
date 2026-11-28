"""Open-Meteo parser and client tests against recorded responses (no network)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from gridsense.config import settings
from gridsense.ingestion.base import ApiClient, RateLimiter
from gridsense.ingestion.weather import (
    OpenMeteoClient,
    WeatherResponseError,
    history_issue_time,
    parse_minutely,
)
from gridsense.timeutils import forecast_cutoff, local_day_of, slots_for_local_day
from gridsense.validation.schemas import drop_past_slots, weather_forecast_schema

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "open_meteo"
LIVE = "live_2026-11-28_2026-11-29.json"
HIST = "previous_day2_2026-11-19_2026-11-22.json"
LOCS = list(settings.weather.locations)
VARS = settings.weather.variables


def load(name: str) -> Any:
    """Recorded response body."""
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def make_client(tmp_path: Path, seen: list[httpx.Request]) -> OpenMeteoClient:
    """Client whose two APIs answer with the recorded fixtures."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        name = HIST if "previous-runs" in request.url.host else LIVE
        return httpx.Response(200, json=load(name))

    def api(base: str) -> ApiClient:
        return ApiClient(
            "open_meteo",
            base,
            100,
            tmp_path,
            http=httpx.Client(transport=httpx.MockTransport(handler)),
            limiter=RateLimiter(100, sleep=lambda s: None),
        )

    return OpenMeteoClient(
        api("https://api.open-meteo.com"), api("https://previous-runs-api.open-meteo.com")
    )


def test_parse_live_all_locations_and_variables() -> None:
    """6 locations x 6 variables x 192 quarter hours, all in UTC."""
    df = parse_minutely(load(LIVE), LOCS, VARS)
    assert len(df) == 6 * 6 * 192
    assert set(df["location"]) == set(LOCS)
    assert set(df["variable"]) == set(VARS)
    assert str(df["ts_utc"].dt.tz) == "UTC"
    assert df["ts_utc"].min() == datetime(2026, 11, 28, 0, tzinfo=UTC)
    # every location/variable has one value per slot
    assert df.groupby(["location", "variable"]).size().eq(192).all()


def test_values_are_plausible() -> None:
    """Units are m/s, W/m2, %, degC with realistic ranges."""
    df = parse_minutely(load(LIVE), LOCS, VARS)
    by_var = df.groupby("variable")["value"]
    assert by_var.min()["cloud_cover"] >= 0 and by_var.max()["cloud_cover"] <= 100
    assert by_var.min()["shortwave_radiation"] >= 0
    assert by_var.max()["wind_speed_100m"] < 60  # m/s
    assert -30 < by_var.mean()["temperature_2m"] < 30


def test_parse_history_strips_suffix() -> None:
    """previous_day2 columns are stored under the plain variable name."""
    df = parse_minutely(load(HIST), LOCS, VARS, suffix="_previous_day2")
    assert set(df["variable"]) == set(VARS)
    assert len(df) == 6 * 6 * 384


def test_history_issue_time_is_before_cutoff() -> None:
    """With lead 2 days + 6 h lag every slot of D was issued before the D-1 10:00 cutoff."""
    df = parse_minutely(load(HIST), LOCS, VARS, suffix="_previous_day2")
    issue = history_issue_time(df["ts_utc"], lead_days=2, lag_hours=6)
    for ts, iss in zip(df["ts_utc"], issue, strict=True):
        assert iss <= forecast_cutoff(local_day_of(ts.to_pydatetime()))
    # the latest slot of a local day is the tightest case
    last = pd.Timestamp(slots_for_local_day(date(2026, 11, 21))[-1])
    assert history_issue_time(pd.Series([last]), 2, 6)[0] == pd.Timestamp("2026-11-20T04:45Z")


def test_history_lead_1_would_leak() -> None:
    """Documented reason for lead 2: with lead 1 a 20:00 slot is issued after the cutoff."""
    slot = pd.Timestamp("2026-11-21T19:00Z")  # 20:00 CET on D
    issue = history_issue_time(pd.Series([slot]), lead_days=1, lag_hours=6)[0]
    assert issue > forecast_cutoff(date(2026, 11, 21))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop(),  # one location missing
        lambda b: b[0].pop("minutely_15"),
        lambda b: b[0]["minutely_15"].pop("cloud_cover"),
        lambda b: b[0].update(timezone="Europe/Berlin"),
        lambda b: b[0].update(error=True, reason="bad"),
    ],
)
def test_bad_responses_rejected(mutate: Any) -> None:
    """Shape changes fail loudly."""
    body = load(LIVE)
    mutate(body)
    with pytest.raises(WeatherResponseError):
        parse_minutely(body, LOCS, VARS)


def test_client_live_and_history(tmp_path: Path) -> None:
    """Client sends one call for all locations and stamps issue times correctly."""
    seen: list[httpx.Request] = []
    client = make_client(tmp_path, seen)

    live = client.fetch_live(date(2026, 11, 28), date(2026, 11, 29))
    req = seen[-1]
    assert req.url.host == "api.open-meteo.com" and req.url.path == "/v1/forecast"
    assert req.url.params["latitude"].count(",") == 5
    assert req.url.params["timezone"] == "UTC"
    assert live["issue_time_utc"].nunique() == 1
    weather_forecast_schema().validate(drop_past_slots(live))

    hist = client.fetch_history(date(2026, 11, 20), date(2026, 11, 21))
    req = seen[-1]
    assert req.url.host == "previous-runs-api.open-meteo.com"
    assert "wind_speed_100m_previous_day2" in req.url.params["minutely_15"]
    assert (req.url.params["start_date"], req.url.params["end_date"]) == (
        "2026-11-19",
        "2026-11-22",
    )
    assert (hist["ts_utc"] - hist["issue_time_utc"] == pd.Timedelta(hours=42)).all()
    weather_forecast_schema().validate(hist)
