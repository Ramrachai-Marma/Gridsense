"""Parser tests against recorded Energy-Charts /v2/price responses (no network)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from gridsense.ingestion.base import ApiClient, RateLimiter
from gridsense.ingestion.energy_charts import (
    EnergyChartsClient,
    EnvelopeError,
    parse_price,
)
from gridsense.timeutils import slots_for_local_day

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"
WEEK = FIXTURES / "price_DE-LU_2026-11-20_2026-11-26.json"
HOURLY_DST = FIXTURES / "price_DE-LU_2025-03-30.json"


def load(path: Path) -> Any:
    """Read a recorded response body."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_week_parses_to_expected_slots() -> None:
    """One week of 15-minute prices = 7 x 96 unique UTC slots, matching timeutils."""
    df = parse_price(load(WEEK))
    expected = [
        s for d in pd.date_range("2026-11-20", "2026-11-26") for s in slots_for_local_day(d.date())
    ]
    assert len(df) == 672
    assert df["ts_utc"].is_unique
    assert df["ts_utc"].is_monotonic_increasing
    assert list(df["ts_utc"].dt.to_pydatetime()) == expected


def test_week_columns_and_values() -> None:
    """Columns match the prices table; values are realistic floats."""
    df = parse_price(load(WEEK))
    assert list(df.columns) == ["ts_utc", "bzn", "price_eur_mwh", "resolution_min", "source"]
    assert str(df["ts_utc"].dt.tz) == "UTC"
    assert (df["bzn"] == "DE-LU").all()
    assert (df["resolution_min"] == 15).all()
    assert (df["source"] == "energy_charts").all()
    assert df["price_eur_mwh"].notna().all()
    assert df["price_eur_mwh"].between(-500, 4000).all()


def test_first_record_converted_to_utc() -> None:
    """2026-11-20T00:00+01:00 becomes 2026-11-19T23:00Z with price 171.1."""
    df = parse_price(load(WEEK))
    first = df.iloc[0]
    assert first["ts_utc"] == datetime(2026, 11, 19, 23, 0, tzinfo=UTC)
    assert first["price_eur_mwh"] == pytest.approx(171.1)


def test_hourly_dst_day() -> None:
    """Hourly history on the spring DST day has 23 hourly slots and resolution 60."""
    df = parse_price(load(HOURLY_DST))
    assert len(df) == 23
    assert (df["resolution_min"] == 60).all()
    assert df["ts_utc"].is_unique
    assert list(df["ts_utc"].dt.to_pydatetime()) == slots_for_local_day(date(2025, 3, 30), 60)


def test_null_values_kept_as_nan() -> None:
    """null means 'not available yet' and must not be dropped or filled."""
    body = load(WEEK)
    body["data"][5]["values"]["day_ahead_price"] = None
    df = parse_price(body)
    assert len(df) == 672
    assert df["price_eur_mwh"].isna().sum() == 1


def test_negative_prices_kept() -> None:
    """Negative prices are valid and not clipped."""
    body = load(WEEK)
    body["data"][0]["values"]["day_ahead_price"] = -135.45
    assert parse_price(body)["price_eur_mwh"].iloc[0] == pytest.approx(-135.45)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("data"),
        lambda b: b.update(schema_version="1.0"),
        lambda b: b.update(unit="EUR / kWh"),
        lambda b: b.update(series=[{"id": "something_else"}]),
    ],
)
def test_bad_envelope_rejected(mutate: Any) -> None:
    """Schema changes fail loudly instead of producing wrong data."""
    body = load(WEEK)
    mutate(body)
    with pytest.raises(EnvelopeError):
        parse_price(body)


def test_client_sends_expected_params(tmp_path: Path) -> None:
    """fetch_price calls /v2/price with bzn and local-date start/end."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=load(WEEK))

    api = ApiClient(
        "energy_charts",
        "https://api.example.test",
        2,
        tmp_path,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        limiter=RateLimiter(2, sleep=lambda s: None),
    )
    df = EnergyChartsClient(api).fetch_price(date(2026, 11, 20), date(2026, 11, 26))
    assert len(df) == 672
    assert seen[0].url.path == "/v2/price"
    assert dict(seen[0].url.params) == {"bzn": "DE-LU", "start": "2026-11-20", "end": "2026-11-26"}
