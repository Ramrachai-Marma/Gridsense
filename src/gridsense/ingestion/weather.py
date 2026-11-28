"""Open-Meteo weather forecast client (spec Section 6.3).

Two endpoints feed ``weather_forecast`` (decision log #22):

- **Live forecast** (``/v1/forecast``): the newest forecast for the coming days, 15-minute
  steps. ``issue_time_utc`` = real fetch time.
- **History** (Previous Runs API, ``<variable>_previous_day{N}``): the value that was
  forecast N x 24 h before the valid time. ``issue_time_utc`` = valid time - N days +
  availability lag. With N = 2 every slot of day D was forecast before the D-1 10:00 cutoff.

The Historical Forecast API is *not* used: it stitches the first hours of each model run,
which is close to observed weather and would leak future information into training.
All locations are requested in one call (Open-Meteo accepts coordinate lists).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
from sqlalchemy import Engine

from gridsense.config import Location, settings
from gridsense.db import upsert
from gridsense.ingestion.base import ApiClient
from gridsense.validation.schemas import TS_UNIT, drop_past_slots, weather_forecast_schema

SOURCE = "open_meteo"
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"


class WeatherResponseError(ValueError):
    """The Open-Meteo response is not in the expected shape."""


def _split(url: str) -> tuple[str, str]:
    """Split a full URL into (base URL, path)."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}", parts.path


def _location_params(locations: dict[str, Location]) -> dict[str, str]:
    """Comma-separated coordinates for all locations (order = config order)."""
    return {
        "latitude": ",".join(f"{loc.lat}" for loc in locations.values()),
        "longitude": ",".join(f"{loc.lon}" for loc in locations.values()),
    }


def parse_minutely(
    body: Any,
    location_names: list[str],
    variables: list[str],
    suffix: str = "",
) -> pd.DataFrame:
    """Turn a (multi-location) Open-Meteo response into long rows.

    Returns columns ts_utc, location, variable, value. ``suffix`` is the previous-runs
    suffix (e.g. ``_previous_day2``) that is stripped from the variable names. Null values
    are dropped.
    """
    results = body if isinstance(body, list) else [body]
    if len(results) != len(location_names):
        raise WeatherResponseError(f"expected {len(location_names)} locations, got {len(results)}")
    frames = []
    for name, res in zip(location_names, results, strict=True):
        if not isinstance(res, dict) or res.get("error"):
            raise WeatherResponseError(f"error for {name}: {res}")
        block = res.get("minutely_15")
        if not block or "time" not in block:
            raise WeatherResponseError(f"no minutely_15 block for {name}")
        if res.get("timezone") not in (None, "GMT", "UTC"):
            raise WeatherResponseError(f"response not in UTC: {res.get('timezone')}")
        ts = pd.to_datetime(pd.Series(block["time"]), utc=True).dt.as_unit(TS_UNIT)
        for var in variables:
            key = f"{var}{suffix}"
            if key not in block:
                raise WeatherResponseError(f"variable {key} missing for {name}")
            frames.append(
                pd.DataFrame(
                    {
                        "ts_utc": ts,
                        "location": name,
                        "variable": var,
                        "value": pd.to_numeric(pd.Series(block[key]), errors="coerce"),
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    out["value"] = out["value"].astype("float64")
    return out.reset_index(drop=True)


def history_issue_time(ts_utc: pd.Series, lead_days: int, lag_hours: int) -> pd.Series:
    """Issue time of a previous-run value: valid time - lead days + availability lag."""
    out: pd.Series = ts_utc - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=lag_hours)
    return out


class OpenMeteoClient:
    """Live and historical weather forecasts for the configured locations."""

    def __init__(self, forecast_api: ApiClient, history_api: ApiClient) -> None:
        self.forecast_api = forecast_api
        self.history_api = history_api
        self.locations = settings.weather.locations
        self.variables = settings.weather.variables

    @classmethod
    def from_settings(cls, engine: Engine | None = None) -> OpenMeteoClient:
        """Build both API clients from configuration."""
        cfg = settings.weather

        def make(url: str) -> ApiClient:
            base, _ = _split(url)
            return ApiClient(
                source=SOURCE,
                base_url=base,
                max_calls_per_minute=cfg.max_calls_per_minute,
                data_dir=settings.gridsense_data_dir,
                engine=engine,
                default_license=ATTRIBUTION,
            )

        return cls(make(cfg.forecast_url), make(cfg.previous_runs_url))

    def _common(self) -> dict[str, str]:
        return {**_location_params(self.locations), "timezone": "UTC", "wind_speed_unit": "ms"}

    def fetch_live(self, start: date, end: date) -> pd.DataFrame:
        """Newest forecast for local dates ``start``..``end``; issue time = fetch time."""
        _, path = _split(settings.weather.forecast_url)
        params = {
            **self._common(),
            "minutely_15": ",".join(self.variables),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        resp = self.forecast_api.get(path, params, refresh=True)
        df = parse_minutely(resp.data, list(self.locations), self.variables)
        stamp = pd.Timestamp(resp.fetched_at).tz_convert("UTC").as_unit(TS_UNIT)
        df.insert(0, "issue_time_utc", stamp)
        return df

    def fetch_history(self, start: date, end: date, refresh: bool = False) -> pd.DataFrame:
        """Forecasts made ``history_lead_days`` before each valid time (UTC dates)."""
        cfg = settings.weather
        suffix = f"_previous_day{cfg.history_lead_days}"
        _, path = _split(cfg.previous_runs_url)
        # One extra day on each side so every local (Europe/Berlin) slot is covered.
        params = {
            **self._common(),
            "minutely_15": ",".join(f"{v}{suffix}" for v in self.variables),
            "start_date": (start - timedelta(days=1)).isoformat(),
            "end_date": (end + timedelta(days=1)).isoformat(),
        }
        resp = self.history_api.get(path, params, refresh=refresh)
        df = parse_minutely(resp.data, list(self.locations), self.variables, suffix)
        issue = history_issue_time(
            df["ts_utc"], cfg.history_lead_days, cfg.history_availability_lag_hours
        )
        df.insert(0, "issue_time_utc", issue)
        return df


def store_weather(engine: Engine, df: pd.DataFrame) -> int:
    """Validate and upsert ``weather_forecast`` rows."""
    rows = weather_forecast_schema().validate(drop_past_slots(df), lazy=True)
    keys = ["issue_time_utc", "ts_utc", "location", "variable"]
    return upsert(engine, "weather_forecast", rows, key_columns=keys)


def load_weather_snapshot(client: OpenMeteoClient, engine: Engine, today: date) -> int:
    """Store the live forecast for today .. today + forecast_days - 1."""
    end = today + timedelta(days=settings.weather.forecast_days - 1)
    return store_weather(engine, client.fetch_live(today, end))


def load_weather_history(
    client: OpenMeteoClient, engine: Engine, start: date, end: date, refresh: bool = False
) -> int:
    """Store historical (previous-run) forecasts for ``start``..``end``."""
    start = max(start, settings.weather.history_start)
    if start > end:
        return 0
    return store_weather(engine, client.fetch_history(start, end, refresh=refresh))
