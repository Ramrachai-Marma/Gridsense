"""Energy-Charts API client (Fraunhofer ISE), spec Section 6.1.

All endpoints use the ``/v2`` envelope::

    {schema_version, endpoint, timezone, resolution, interval_minutes, unit, series: [{id,..}],
     data: [{timestamp: ISO 8601 with offset, values: {series_id: value | null}}], license, ...}

Timestamps mark the START of the period. ``null`` means "not available yet" and is kept as NaN.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from gridsense.config import settings
from gridsense.db import upsert
from gridsense.ingestion.base import ApiClient
from gridsense.validation.schemas import (
    TS_UNIT,
    drop_past_slots,
    generation_actual_schema,
    generation_forecast_schema,
    renewable_share_schema,
    validate_prices,
)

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

    def fetch_public_power(
        self, start: date, end: date, refresh: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Actual generation per type and actual renewable share for local dates."""
        params = {"country": settings.market.country, "start": _param(start), "end": _param(end)}
        resp = self.api.get("/v2/public_power", params, refresh=refresh)
        return parse_public_power(resp.data)

    def fetch_power_forecast(
        self,
        production_type: str,
        forecast_type: str,
        start: date,
        end: date,
        live: bool = False,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Provider forecast for one production type.

        ``live=True`` stamps the real fetch time as issue time; otherwise the conservative
        back-fill publication deadline is used.
        """
        params = {
            "country": settings.market.country,
            "production_type": production_type,
            "forecast_type": forecast_type,
            "start": _param(start),
            "end": _param(end),
        }
        resp = self.api.get("/v2/public_power_forecast", params, refresh=refresh)
        return parse_power_forecast(resp.data, resp.fetched_at if live else None)

    def fetch_ren_share_forecast(self) -> pd.DataFrame:
        """Live renewable-share forecast (today until the end of the available forecast)."""
        # Same parameters every day, so always refresh; the raw cache keeps every snapshot.
        params = {"country": settings.market.country}
        resp = self.api.get("/ren_share_forecast", params, refresh=True)
        return parse_ren_share_forecast_v1(resp.data, resp.fetched_at)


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


# --------------------------------------------------------- generation / forecasts / shares
PERCENT_SERIES = {"renewable_share_of_load", "renewable_share_of_generation"}
REN_SHARE_ACTUAL = "renewable_share_of_load"


def parse_public_power(body: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse ``/v2/public_power`` into (generation_actual rows, renewable_share actual rows).

    Every MW series becomes one ``production_type`` (wind_onshore, solar, load, ...). The
    renewable share of load is stored in ``renewable_share`` with ``kind='actual'``.
    """
    body = check_envelope(body, "public_power")
    frame = parse_v2_records(body)
    mw_cols = [c for c in frame.columns if c != "ts_utc" and c not in PERCENT_SERIES]
    gen = frame.melt(
        id_vars="ts_utc", value_vars=mw_cols, var_name="production_type", value_name="mw"
    )
    gen = gen.assign(source=SOURCE).sort_values(["ts_utc", "production_type"])
    if REN_SHARE_ACTUAL in frame:
        share_pct = frame[REN_SHARE_ACTUAL]
    else:
        share_pct = pd.Series(float("nan"), index=frame.index)
    share = pd.DataFrame(
        {
            "ts_utc": frame["ts_utc"],
            "kind": "actual",
            "issue_time_utc": pd.Series(pd.NaT, index=frame.index, dtype=frame["ts_utc"].dtype),
            "share_pct": share_pct,
        }
    )
    return gen.reset_index(drop=True), share.reset_index(drop=True)


def backfill_issue_time(ts_utc: pd.Series, production_type: str) -> pd.Series:
    """Assumed publication time of back-filled day-ahead forecasts, in UTC.

    D-1 (local day of the target slot minus one) at the configured local time from
    ``ingestion.backfill_forecast_issue_local``.
    """
    issue_local = settings.ingestion.backfill_forecast_issue_local[production_type]
    tz = settings.market.timezone
    local_day = ts_utc.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    issue = local_day - pd.Timedelta(days=1)
    issue = issue + pd.Timedelta(hours=issue_local.hour, minutes=issue_local.minute)
    out: pd.Series = issue.dt.tz_localize(tz).dt.tz_convert("UTC").dt.as_unit(TS_UNIT)
    return out


def parse_power_forecast(body: Any, issue_time_utc: datetime | None = None) -> pd.DataFrame:
    """Parse ``/v2/public_power_forecast`` into ``generation_forecast`` rows.

    ``issue_time_utc`` is the real fetch time for live snapshots. When it is None (history),
    the conservative publication deadline from :func:`backfill_issue_time` is used.
    Null values are dropped: a forecast that does not exist yet is not stored.
    """
    body = check_envelope(body, "public_power_forecast")
    attrs = body.get("attributes") or {}
    series_id = body["series"][0]["id"]
    ptype = attrs.get("production_type") or series_id
    ftype = attrs.get("forecast_type", "unknown")
    frame = parse_v2_records(body)
    out = pd.DataFrame(
        {
            "ts_utc": frame["ts_utc"],
            "production_type": ptype,
            "mw": frame[series_id],
            "source": f"{SOURCE}:{ftype}",
        }
    ).dropna(subset=["mw"])
    if issue_time_utc is None:
        issue = backfill_issue_time(out["ts_utc"], ptype)
    else:
        stamp = pd.Timestamp(issue_time_utc).tz_convert("UTC").as_unit(TS_UNIT)
        issue = pd.Series(stamp, index=out.index)
    out.insert(0, "issue_time_utc", issue)
    return out.reset_index(drop=True)


def parse_ren_share_forecast_v1(body: Any, issue_time_utc: datetime) -> pd.DataFrame:
    """Parse the v1 ``/ren_share_forecast`` (columnar) into ``renewable_share`` rows.

    v1 is used because ``/v2/ren_share_forecast`` returned HTTP 500 (decision log #19).
    """
    if not isinstance(body, dict) or "unix_seconds" not in body or "ren_share" not in body:
        raise EnvelopeError("not a v1 ren_share_forecast response")
    ts = pd.to_datetime(pd.Series(body["unix_seconds"]), unit="s", utc=True).dt.as_unit(TS_UNIT)
    stamp = pd.Timestamp(issue_time_utc).tz_convert("UTC").as_unit(TS_UNIT)
    out = pd.DataFrame(
        {
            "ts_utc": ts,
            "kind": "provider_forecast",
            "issue_time_utc": pd.Series(stamp, index=ts.index),
            "share_pct": pd.to_numeric(pd.Series(body["ren_share"]), errors="coerce"),
        }
    ).dropna(subset=["share_pct"])
    return out.reset_index(drop=True)


def store_generation_actual(engine: Engine, df: pd.DataFrame) -> int:
    """Validate and upsert ``generation_actual`` rows."""
    rows = generation_actual_schema().validate(df, lazy=True)
    rows = rows.assign(ingested_at=pd.Timestamp.now(tz="UTC"))
    return upsert(engine, "generation_actual", rows, key_columns=["ts_utc", "production_type"])


def store_generation_forecast(engine: Engine, df: pd.DataFrame) -> int:
    """Validate and upsert ``generation_forecast`` rows (every issue is kept)."""
    rows = generation_forecast_schema().validate(drop_past_slots(df), lazy=True)
    keys = ["issue_time_utc", "ts_utc", "production_type"]
    return upsert(engine, "generation_forecast", rows, key_columns=keys)


def store_renewable_share(engine: Engine, df: pd.DataFrame) -> int:
    """Validate and upsert ``renewable_share`` rows (actuals and provider forecasts)."""
    rows = renewable_share_schema().validate(drop_past_slots(df), lazy=True)
    return upsert(engine, "renewable_share", rows, constraint="renewable_share_key")


def load_generation(
    client: EnergyChartsClient,
    engine: Engine,
    start: date,
    end: date,
    refresh: bool = False,
    production_types: list[str] | None = None,
) -> tuple[int, int]:
    """Fetch actual generation for local dates; store generation and actual shares.

    ``production_types`` limits the stored generation rows (None = all); the renewable
    share is always stored.
    """
    gen, share = client.fetch_public_power(start, end, refresh=refresh)
    if production_types is not None:
        gen = gen[gen["production_type"].isin(production_types)].reset_index(drop=True)
    return store_generation_actual(engine, gen), store_renewable_share(engine, share)


def load_forecast_history(
    client: EnergyChartsClient, engine: Engine, start: date, end: date, refresh: bool = False
) -> int:
    """Back-fill day-ahead provider forecasts (assumed issue times) for all production types."""
    total = 0
    for ptype in settings.ingestion.forecast_production_types:
        df = client.fetch_power_forecast(ptype, "day-ahead", start, end, refresh=refresh)
        total += store_generation_forecast(engine, df)
    return total


def load_forecast_snapshot(client: EnergyChartsClient, engine: Engine, today: date) -> int:
    """Store the provider forecasts available right now for today and tomorrow.

    Wind/solar use the newest ('current') forecast; load only exists as 'day-ahead'. The
    issue time is the real fetch time, so these rows are always safe to use at the cutoff.
    """
    total = 0
    tomorrow = today + timedelta(days=1)
    for ptype in settings.ingestion.forecast_production_types:
        ftype = "day-ahead" if ptype == "load" else "current"
        df = client.fetch_power_forecast(ptype, ftype, today, tomorrow, live=True, refresh=True)
        total += store_generation_forecast(engine, df)
    total += store_renewable_share(engine, client.fetch_ren_share_forecast())
    return total
