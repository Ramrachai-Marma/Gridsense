"""SMARD.de (Bundesnetzagentur) client used to cross-check Energy-Charts prices (Section 6.2).

SMARD serves weekly JSON files::

    /app/chart_data/{filter}/{region}/index_{resolution}.json          -> {"timestamps": [ms]}
    /app/chart_data/{filter}/{region}/{filter}_{region}_{resolution}_{ms}.json
                                                                       -> {"series": [[ms, v]]}

Each weekly file starts on Monday 00:00 local time; timestamps are UTC milliseconds and mark
the start of the period. Filter 4169 = day-ahead price, EUR/MWh.
License: CC BY 4.0, attribution "Bundesnetzagentur | SMARD.de".
"""

from __future__ import annotations

import bisect
from datetime import date, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from gridsense.config import settings
from gridsense.ingestion.base import ApiClient
from gridsense.timeutils import local_midnight_utc
from gridsense.validation.schemas import TS_UNIT

SOURCE = "smard"
BASE_URL = "https://www.smard.de"
PRICE_FILTER = 4169
ATTRIBUTION = "CC BY 4.0, Bundesnetzagentur | SMARD.de"


class SmardResponseError(ValueError):
    """The SMARD response is not in the expected shape."""


def parse_series(body: Any) -> pd.DataFrame:
    """Parse a weekly SMARD file into ts_utc, value (nulls dropped)."""
    if not isinstance(body, dict) or not isinstance(body.get("series"), list):
        raise SmardResponseError("no 'series' list in SMARD response")
    frame = pd.DataFrame(body["series"], columns=["ms", "value"])
    frame["ts_utc"] = pd.to_datetime(frame["ms"], unit="ms", utc=True).dt.as_unit(TS_UNIT)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["value"])[["ts_utc", "value"]].reset_index(drop=True)


class SmardClient:
    """Read SMARD chart data (day-ahead prices for the configured bidding zone)."""

    def __init__(self, api: ApiClient, region: str | None = None) -> None:
        self.api = api
        self.region = region or settings.market.bzn

    @classmethod
    def from_settings(cls, engine: Engine | None = None) -> SmardClient:
        """Client with the configured data folder; SMARD has no documented rate limit,
        so the Energy-Charts limit is reused as a polite default."""
        api = ApiClient(
            source=SOURCE,
            base_url=BASE_URL,
            max_calls_per_minute=settings.ingestion.max_calls_per_minute,
            data_dir=settings.gridsense_data_dir,
            engine=engine,
            default_license=ATTRIBUTION,
        )
        return cls(api)

    def _path(self, name: str) -> str:
        return f"/app/chart_data/{PRICE_FILTER}/{self.region}/{name}"

    def week_starts(self, resolution: str) -> list[int]:
        """Start (UTC ms) of every available weekly file."""
        body = self.api.get(self._path(f"index_{resolution}.json"), {}, refresh=True).data
        if not isinstance(body, dict) or "timestamps" not in body:
            raise SmardResponseError("no 'timestamps' in SMARD index")
        return sorted(int(t) for t in body["timestamps"])

    def fetch_prices(self, day: date, resolution: str, starts: list[int]) -> pd.DataFrame:
        """Prices of one local day (``resolution`` = 'hour' or 'quarterhour')."""
        day_start = local_midnight_utc(day)
        day_end = local_midnight_utc(day + timedelta(days=1))
        key = int(day_start.timestamp() * 1000)
        i = bisect.bisect_right(starts, key) - 1
        if i < 0:
            raise SmardResponseError(f"no SMARD data before {day}")
        name = f"{PRICE_FILTER}_{self.region}_{resolution}_{starts[i]}.json"
        df = parse_series(self.api.get(self._path(name), {}).data)
        mask = (df["ts_utc"] >= pd.Timestamp(day_start)) & (df["ts_utc"] < pd.Timestamp(day_end))
        out = df[mask].rename(columns={"value": "price_eur_mwh"})
        return out.reset_index(drop=True)
