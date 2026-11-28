"""Data test: Energy-Charts prices equal official SMARD prices on 5 sample days (spec 6.2).

Sample days cover hourly history (2022, 2023), the spring DST day (23 h, hourly), the autumn
DST day after the switch to 15-minute products (100 slots) and a recent normal day.
Both sides are recorded fixtures; no network.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from gridsense.ingestion.energy_charts import parse_price
from gridsense.ingestion.smard import SmardResponseError, parse_series
from gridsense.timeutils import slots_for_local_day

FIX = Path(__file__).resolve().parents[1] / "fixtures"
TOLERANCE_EUR_MWH = 0.01  # both publish the same EPEX/SDAC result with 2 decimals

CASES = [
    (date(2022, 6, 15), "price_DE-LU_2022-06-15.json", "price_DE-LU_hour_1655071200000.json", 60),
    (date(2023, 12, 24), "price_DE-LU_2023-12-24.json", "price_DE-LU_hour_1702854000000.json", 60),
    (date(2025, 3, 30), "price_DE-LU_2025-03-30.json", "price_DE-LU_hour_1742770800000.json", 60),
    (
        date(2025, 10, 26),
        "price_DE-LU_2025-10-26.json",
        "price_DE-LU_quarterhour_1760911200000.json",
        15,
    ),
    (
        date(2026, 11, 20),
        "price_DE-LU_2026-11-20_2026-11-26.json",
        "price_DE-LU_quarterhour_1794783600000.json",
        15,
    ),
]


def day_slice(df: pd.DataFrame, day: date, resolution: int) -> pd.DataFrame:
    """Rows of one local day, indexed by ts_utc."""
    slots = pd.DatetimeIndex(slots_for_local_day(day, resolution)).as_unit("us")
    return df.set_index("ts_utc").reindex(slots)


@pytest.mark.parametrize(("day", "ec_file", "smard_file", "resolution"), CASES)
def test_energy_charts_matches_smard(
    day: date, ec_file: str, smard_file: str, resolution: int
) -> None:
    """Every slot of the day exists in both sources with the same price."""
    ec = parse_price(json.loads((FIX / "energy_charts" / ec_file).read_text()))
    smard = parse_series(json.loads((FIX / "smard" / smard_file).read_text()))
    assert (ec["resolution_min"] == resolution).all()
    ec_day = day_slice(ec, day, resolution)["price_eur_mwh"]
    smard_day = day_slice(smard, day, resolution)["value"]
    n_expected = len(slots_for_local_day(day, resolution))
    assert ec_day.notna().sum() == n_expected
    assert smard_day.notna().sum() == n_expected
    diff = (ec_day - smard_day).abs()
    assert diff.max() <= TOLERANCE_EUR_MWH, diff[diff > TOLERANCE_EUR_MWH].head()


def test_sample_days_cover_both_resolutions_and_dst() -> None:
    """The sample is diverse: hourly + 15-min, 92/100-slot days included."""
    resolutions = {c[3] for c in CASES}
    n_slots = {len(slots_for_local_day(c[0])) for c in CASES}
    assert resolutions == {15, 60}
    assert {92, 96, 100} <= n_slots


def test_parse_series_rejects_bad_body() -> None:
    """A body without 'series' fails loudly."""
    with pytest.raises(SmardResponseError):
        parse_series({"meta_data": {}})


def test_smard_client_picks_the_right_week(tmp_path: Path) -> None:
    """SmardClient finds the weekly file containing the day and cuts out that local day."""
    import httpx

    from gridsense.ingestion.base import ApiClient, RateLimiter
    from gridsense.ingestion.smard import SmardClient

    week = json.loads((FIX / "smard" / "price_DE-LU_hour_1742770800000.json").read_text())
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("index_hour.json"):
            return httpx.Response(200, json={"timestamps": [1742166000000, 1742770800000]})
        return httpx.Response(200, json=week)

    api = ApiClient(
        "smard",
        "https://www.smard.de",
        100,
        tmp_path,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        limiter=RateLimiter(100, sleep=lambda s: None),
    )
    client = SmardClient(api, region="DE-LU")
    starts = client.week_starts("hour")
    day = client.fetch_prices(date(2025, 3, 30), "hour", starts)
    assert len(day) == 23
    assert seen[-1] == "/app/chart_data/4169/DE-LU/4169_DE-LU_hour_1742770800000.json"
    with pytest.raises(SmardResponseError):
        client.fetch_prices(date(2020, 1, 1), "hour", starts)
