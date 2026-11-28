"""Energy-Charts API client (Fraunhofer ISE), spec Section 6.1.

All endpoints use the ``/v2`` envelope::

    {schema_version, endpoint, timezone, resolution, interval_minutes, unit, series: [{id,..}],
     data: [{timestamp: ISO 8601 with offset, values: {series_id: value | null}}], license, ...}

Timestamps mark the START of the period. ``null`` means "not available yet" and is kept as NaN.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from gridsense.config import settings
from gridsense.db import upsert
from gridsense.ingestion.base import ApiClient
from gridsense.validation.schemas import TS_UNIT, validate_prices

SOURCE = "energy_charts"
PRICE_SERIES = "day_ahead_price"


class EnvelopeError(ValueError):
    """The response does not look like a v2 envelope."""


def check_envelope(body: Any, endpoint: str) -> dict[str, Any]:
    """Validate the basic v2 envelope fields and return the body as a dict."""
    if not isinstance(body, dict) or "data" not in body or "series" not in body:
        raise EnvelopeError(f"not a v2 envelope for {endpoint}")
    if not str(body.get("schema_version", "")).startswith("2"):
        raise EnvelopeError(f"unsupported schema_version {body.get('schema_version')!r}")
    return body


def parse_v2_records(body: dict[str, Any]) -> pd.DataFrame:
    """Turn ``data`` records into a frame with ``ts_utc`` and one column per series id."""
    series_ids = [s["id"] for s in body["series"]]
    rows = []
    for rec in body["data"]:
        row: dict[str, Any] = {"timestamp": rec["timestamp"]}
        values = rec.get("values") or {}
        for sid in series_ids:
            row[sid] = values.get(sid)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=["timestamp", *series_ids])
    frame["ts_utc"] = pd.to_datetime(frame.pop("timestamp"), utc=True).dt.as_unit(TS_UNIT)
    for sid in series_ids:
        frame[sid] = pd.to_numeric(frame[sid], errors="coerce").astype("float64")
    return frame[["ts_utc", *series_ids]]


def parse_price(body: Any) -> pd.DataFrame:
    """Parse a ``/v2/price`` response into rows for the ``prices`` table.

    Columns: ts_utc, bzn, price_eur_mwh, resolution_min, source (spec Section 8). Hourly
    products are kept at 60 minutes here; up-sampling happens before storage (Step 2.3).
    """
    body = check_envelope(body, "price")
    unit = str(body.get("unit", "")).replace(" ", "").upper()
    if unit and unit != "EUR/MWH":
        raise EnvelopeError(f"unexpected price unit {body.get('unit')!r}")
    frame = parse_v2_records(body)
    if PRICE_SERIES not in frame:
        raise EnvelopeError(f"series {PRICE_SERIES!r} missing")
    out = pd.DataFrame(
        {
            "ts_utc": frame["ts_utc"],
            "bzn": body.get("bidding_zone") or settings.market.bzn,
            "price_eur_mwh": frame[PRICE_SERIES],
            "resolution_min": int(body["interval_minutes"]),
            "source": SOURCE,
        }
    )
    return out.sort_values("ts_utc").reset_index(drop=True)


def _param(value: date | datetime) -> str:
    """Format a start/end parameter: a date is read by the API as a local date, a datetime
    must be time-zone aware (ISO 8601 with offset)."""
    if isinstance(value, datetime) and value.tzinfo is None:
        raise ValueError("start/end datetimes must be time-zone aware")
    return value.isoformat()


class EnergyChartsClient:
    """Typed access to the Energy-Charts endpoints GridSense uses."""

    def __init__(self, api: ApiClient) -> None:
        self.api = api

    @classmethod
    def from_settings(cls, engine: Engine | None = None) -> EnergyChartsClient:
        """Build a client from configuration (base URL, rate limit, data folder)."""
        api = ApiClient(
            source=SOURCE,
            base_url=settings.ingestion.energy_charts_base_url,
            max_calls_per_minute=settings.ingestion.max_calls_per_minute,
            data_dir=settings.gridsense_data_dir,
            engine=engine,
        )
        return cls(api)

    def fetch_price(
        self,
        start: date | datetime,
        end: date | datetime,
        bzn: str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Day-ahead prices for ``bzn`` from ``start`` to ``end`` (dates are local, inclusive)."""
        params = {"bzn": bzn or settings.market.bzn, "start": _param(start), "end": _param(end)}
        resp = self.api.get("/v2/price", params, refresh=refresh)
        return parse_price(resp.data)


# ------------------------------------------------------------------ prices -> database
def upsample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Split each 60-minute price into four equal 15-minute slots (spec Section 6.4).

    Up-sampled rows keep ``resolution_min = 60`` (the original product) and get
    ``is_upsampled = True``; 15-minute rows get ``is_upsampled = False``.
    """
    quarter = df[df["resolution_min"] == 15].assign(is_upsampled=False)
    hourly = df[df["resolution_min"] == 60]
    parts = [quarter]
    for k in range(4):
        shifted = hourly.assign(
            ts_utc=hourly["ts_utc"] + pd.Timedelta(minutes=15 * k), is_upsampled=True
        )
        parts.append(shifted)
    out = pd.concat(parts, ignore_index=True)
    other = set(df["resolution_min"]) - {15, 60}
    if other:
        raise ValueError(f"unsupported price resolution(s): {sorted(other)}")
    return out.sort_values("ts_utc").reset_index(drop=True)


def store_prices(engine: Engine, df: pd.DataFrame) -> int:
    """Up-sample, validate and upsert price rows; safe to run repeatedly (no duplicates)."""
    rows = validate_prices(upsample_hourly(df))
    rows = rows.assign(ingested_at=pd.Timestamp.now(tz="UTC"))
    return upsert(engine, "prices", rows, key_columns=["ts_utc", "bzn"])


def load_prices(
    client: EnergyChartsClient,
    engine: Engine,
    start: date,
    end: date,
    refresh: bool = False,
) -> int:
    """Fetch prices for local dates ``start``..``end`` and store them."""
    return store_prices(engine, client.fetch_price(start, end, refresh=refresh))
