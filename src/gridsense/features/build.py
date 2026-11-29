"""build_features(target_day, as_of, conn): one leakage-free feature row per slot (spec 10).

Two layers:

- :func:`build_features` loads the inputs from the database and calls :func:`compute_features`.
- :func:`compute_features` keeps only input rows that were public at ``as_of`` and computes the
  features. Training (backtest) and serving use the same function, so they cannot drift apart.

Every feature row carries ``input_max_time_utc``: the latest time at which any input used for
that row became public. :func:`assert_no_leakage` checks it is <= ``as_of`` (spec Section 20).

When does an input become public?

- prices of delivery day X: X-1 13:00 local (auction result, ``price_available_at``). The prices
  of D-1 run until D-1 23:45, after the 10:00 cutoff, but they were fixed and published on D-2,
  so they are known at the cutoff and allowed.
- provider and weather forecasts: their ``issue_time_utc``; always the latest issue <= as_of.
- actual generation: slot end + ``ingestion.actual_generation_lag_minutes``.

Fallback rule: a provider forecast that is not issued at ``as_of`` stays NaN and its
``*_missing`` flag is 1; the model then relies on the weather forecasts. Nothing is ever filled
with later data. Wind and solar day-ahead forecasts are published D-1 18:00, after the cutoff,
so in practice they are missing and the weather features carry that information.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any

import holidays
import numpy as np
import numpy.typing as npt
import pandas as pd
from sqlalchemy import Connection, Engine, text

from gridsense.config import settings
from gridsense.models.baselines import day_index, same_slot_reference
from gridsense.timeutils import (
    forecast_cutoff,
    local_midnight_utc,
    local_tz,
    price_available_at,
)
from gridsense.validation.schemas import TS_UNIT

FEATURE_VERSION = "2"
CALENDAR_FEATURES = [
    "slot_of_day",
    "hour_local",
    "quarter",
    "dow",
    "is_weekend",
    "month",
    "is_holiday_de",
    "is_bridge_day",
]
PRICE_FEATURES = [
    "price_lag_1d",
    "price_lag_7d",
    "price_mean_7d_slot",
    "price_mean_1d",
    "price_std_1d",
    "price_min_1d",
    "price_max_1d",
    "is_upsampled_history",
]
# feature name -> stored Open-Meteo variable (national weighted average over locations)
WEATHER_FEATURES = {
    "wind_speed_100m_fc": "wind_speed_100m",
    "radiation_fc": "shortwave_radiation",
    "temp_fc": "temperature_2m",
    "cloud_fc": "cloud_cover",
}
FORECAST_FEATURES = [
    "wind_fc_mw",
    "solar_fc_mw",
    "load_fc_mw",
    "residual_load_fc",
    "ren_share_fc_provider",
    *WEATHER_FEATURES,
    "wind_fc_change_1d",
]
MISSING_FLAGS = [
    "wind_fc_missing",
    "solar_fc_missing",
    "load_fc_missing",
    "ren_share_fc_missing",
    "weather_missing",
]
FEATURE_COLUMNS = CALENDAR_FEATURES + PRICE_FEATURES + FORECAST_FEATURES + MISSING_FLAGS
LOOKBACK_DAYS = 7  # price_lag_7d / price_mean_7d_slot need D-7 .. D-1
FloatArray = npt.NDArray[np.float64]  # one value per slot (feature values or ns timestamps)
ACTUAL_LOOKBACK_DAYS = 2  # wind_fc_change_1d: same slot on D-1, else D-2 if D-1 is not public


class LeakageError(AssertionError):
    """A feature row used an input that was not public at ``as_of``."""


def _frame(columns: dict[str, str]) -> pd.DataFrame:
    """Empty frame with the given dtypes and a UTC ``ts_utc`` index."""
    index = pd.DatetimeIndex([], tz="UTC", name="ts_utc").as_unit(TS_UNIT)
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in columns.items()}, index=index)


_TS = f"datetime64[{TS_UNIT}, UTC]"


def empty_gen_forecast() -> pd.DataFrame:
    """No provider generation forecasts."""
    return _frame({"issue_time_utc": _TS, "production_type": "object", "mw": "float64"})


def empty_weather() -> pd.DataFrame:
    """No weather forecasts."""
    return _frame(
        {"issue_time_utc": _TS, "location": "object", "variable": "object", "value": "float64"}
    )


def empty_ren_forecast() -> pd.DataFrame:
    """No provider renewable-share forecasts."""
    return _frame({"issue_time_utc": _TS, "share_pct": "float64"})


def empty_wind_actual() -> pd.DataFrame:
    """No actual wind generation."""
    return _frame({"mw": "float64", "available_at": _TS})


@dataclass(frozen=True)
class FeatureInputs:
    """Raw inputs indexed by UTC slot (sorted); every row says when it became public."""

    prices: pd.DataFrame  # price, is_upsampled, available_at
    gen_forecast: pd.DataFrame = field(default_factory=empty_gen_forecast)
    weather: pd.DataFrame = field(default_factory=empty_weather)
    ren_forecast: pd.DataFrame = field(default_factory=empty_ren_forecast)
    wind_actual: pd.DataFrame = field(default_factory=empty_wind_actual)


# ------------------------------------------------------------------------------------ calendar
@lru_cache(maxsize=64)
def _holidays(year: int) -> frozenset[date]:
    """Nationwide German public holidays of ``year``."""
    return frozenset(holidays.country_holidays(settings.market.country.upper(), years=year))


def is_holiday(day: date) -> bool:
    """True on a nationwide German public holiday."""
    return day in _holidays(day.year)


def is_bridge_day(day: date) -> bool:
    """Working day squeezed between a holiday and the weekend (Mon before / Fri after)."""
    if day.weekday() >= 5 or is_holiday(day):
        return False
    return (day.weekday() == 0 and is_holiday(day + timedelta(days=1))) or (
        day.weekday() == 4 and is_holiday(day - timedelta(days=1))
    )


def calendar_features(target_day: date) -> pd.DataFrame:
    """Calendar columns for every slot of the local day (no data inputs)."""
    slots = day_index(target_day)
    local = slots.tz_convert(local_tz())
    n = len(slots)
    return pd.DataFrame(
        {
            "slot_of_day": np.arange(n),
            "hour_local": local.hour,
            "quarter": local.minute // 15,
            "dow": target_day.weekday(),
            "is_weekend": int(target_day.weekday() >= 5),
            "month": target_day.month,
            "is_holiday_de": int(is_holiday(target_day)),
            "is_bridge_day": int(is_bridge_day(target_day)),
        },
        index=slots,
    )


# -------------------------------------------------------------------------------------- inputs
def price_inputs(prices: pd.DataFrame) -> pd.DataFrame:
    """Add ``available_at`` (auction publication of the delivery day) to price rows."""
    index = pd.DatetimeIndex(prices.index).as_unit(TS_UNIT)
    delivery = pd.Series(index.tz_convert(local_tz()).date, index=index)
    known = {d: pd.Timestamp(price_available_at(d)).as_unit(TS_UNIT) for d in delivery.unique()}
    out = pd.DataFrame(
        {
            "price": prices["price"].to_numpy(dtype=float),
            "is_upsampled": prices["is_upsampled"].to_numpy(dtype=bool),
            "available_at": delivery.map(known).to_numpy(),
        },
        index=index,
    )
    # utc=True: an empty table would otherwise give a tz-naive column
    out["available_at"] = pd.DatetimeIndex(pd.to_datetime(out["available_at"], utc=True)).as_unit(
        TS_UNIT
    )
    return out.rename_axis("ts_utc").sort_index()


def wind_actual_inputs(actual: pd.DataFrame) -> pd.DataFrame:
    """Onshore + offshore actual wind per slot (both required) with its publication time."""
    wide = actual.pivot_table(
        index="ts_utc", columns="production_type", values="mw", aggfunc="first"
    )
    mw = wide.reindex(columns=["wind_onshore", "wind_offshore"]).sum(axis=1, min_count=2)
    index = pd.DatetimeIndex(mw.index).tz_convert("UTC").as_unit(TS_UNIT)
    lag = pd.Timedelta(minutes=15 + settings.ingestion.actual_generation_lag_minutes)
    return (
        pd.DataFrame({"mw": mw.to_numpy(dtype=float), "available_at": index + lag}, index=index)
        .rename_axis("ts_utc")
        .dropna(subset=["mw"])
    )


def _indexed(df: pd.DataFrame) -> pd.DataFrame:
    """Use ``ts_utc`` as a sorted UTC index; timestamp columns in the common unit."""
    df = df.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts_utc"), utc=True)).as_unit(TS_UNIT)
    if "issue_time_utc" in df:
        df["issue_time_utc"] = pd.to_datetime(df["issue_time_utc"], utc=True).dt.as_unit(TS_UNIT)
    return df.rename_axis("ts_utc").sort_index(kind="stable")


def load_inputs(conn: Engine | Connection, first_day: date, last_day: date) -> FeatureInputs:
    """Read everything needed to build features for ``first_day`` .. ``last_day``."""
    start = local_midnight_utc(first_day)
    end = local_midnight_utc(last_day + timedelta(days=1))
    price_start = local_midnight_utc(first_day - timedelta(days=LOOKBACK_DAYS))
    actual_start = local_midnight_utc(first_day - timedelta(days=ACTUAL_LOOKBACK_DAYS))
    window = {"start": start, "end": end}

    def read(sql: str, **params: Any) -> pd.DataFrame:
        return pd.read_sql(text(sql), conn, params=params)

    prices = read(
        "SELECT ts_utc, price_eur_mwh AS price, is_upsampled FROM prices "
        "WHERE bzn = :bzn AND ts_utc >= :start AND ts_utc < :end ORDER BY ts_utc",
        bzn=settings.market.bzn, start=price_start, end=local_midnight_utc(last_day),
    )  # fmt: skip
    gen_fc = read(
        "SELECT ts_utc, issue_time_utc, production_type, mw FROM generation_forecast "
        "WHERE ts_utc >= :start AND ts_utc < :end",
        **window,
    )
    weather = read(
        "SELECT ts_utc, issue_time_utc, location, variable, value FROM weather_forecast "
        "WHERE ts_utc >= :start AND ts_utc < :end AND variable = ANY(:variables)",
        **window, variables=list(WEATHER_FEATURES.values()),
    )  # fmt: skip
    ren_fc = read(
        "SELECT ts_utc, issue_time_utc, share_pct FROM renewable_share "
        "WHERE kind = 'provider_forecast' AND ts_utc >= :start AND ts_utc < :end",
        **window,
    )
    actual = read(
        "SELECT ts_utc, production_type, mw FROM generation_actual "
        "WHERE production_type IN ('wind_onshore', 'wind_offshore') "
        "AND ts_utc >= :start AND ts_utc < :end",
        start=actual_start, end=local_midnight_utc(last_day),
    )  # fmt: skip
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.pop("ts_utc"), utc=True))
    actual["ts_utc"] = pd.to_datetime(actual["ts_utc"], utc=True)
    return FeatureInputs(
        prices=price_inputs(prices),
        gen_forecast=_indexed(gen_fc) if len(gen_fc) else empty_gen_forecast(),
        weather=_indexed(weather) if len(weather) else empty_weather(),
        ren_forecast=_indexed(ren_fc) if len(ren_fc) else empty_ren_forecast(),
        wind_actual=wind_actual_inputs(actual) if len(actual) else empty_wind_actual(),
    )


def _between(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """Rows with start <= ts_utc < end (index must be sorted)."""
    index = pd.DatetimeIndex(df.index)
    lo = index.searchsorted(pd.Timestamp(start), side="left")
    hi = index.searchsorted(pd.Timestamp(end), side="left")
    return df.iloc[lo:hi]


def window_inputs(inputs: FeatureInputs, target_day: date) -> FeatureInputs:
    """Only the rows that features for ``target_day`` can need (speed; no leakage logic)."""
    start = local_midnight_utc(target_day)
    end = local_midnight_utc(target_day + timedelta(days=1))
    return FeatureInputs(
        prices=_between(
            inputs.prices, local_midnight_utc(target_day - timedelta(days=LOOKBACK_DAYS)), start
        ),
        gen_forecast=_between(inputs.gen_forecast, start, end),
        weather=_between(inputs.weather, start, end),
        ren_forecast=_between(inputs.ren_forecast, start, end),
        wind_actual=_between(
            inputs.wind_actual,
            local_midnight_utc(target_day - timedelta(days=ACTUAL_LOOKBACK_DAYS)),
            start,
        ),
    )


def known_inputs(inputs: FeatureInputs, as_of: datetime) -> FeatureInputs:
    """Only rows that were public at ``as_of``."""
    t = pd.Timestamp(as_of)
    return replace(
        inputs,
        prices=inputs.prices.loc[inputs.prices["available_at"] <= t],
        gen_forecast=inputs.gen_forecast.loc[inputs.gen_forecast["issue_time_utc"] <= t],
        weather=inputs.weather.loc[inputs.weather["issue_time_utc"] <= t],
        ren_forecast=inputs.ren_forecast.loc[inputs.ren_forecast["issue_time_utc"] <= t],
        wind_actual=inputs.wind_actual.loc[inputs.wind_actual["available_at"] <= t],
    )


# ------------------------------------------------------------------------------------ features
def _ns(ts: pd.Series) -> pd.Series:
    """Timestamps as float nanoseconds (NaN for NaT), so they can go through numeric helpers."""
    values = pd.DatetimeIndex(ts).as_unit("ns").asi8.astype(float)
    values[pd.isna(ts).to_numpy()] = np.nan
    return pd.Series(values, index=ts.index)


def _latest(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per slot and key, the row with the latest issue time (input already cut at as_of)."""
    flat = df.reset_index().sort_values("issue_time_utc", kind="stable")
    return flat.drop_duplicates(["ts_utc", *keys], keep="last")


def _price_features(out: pd.DataFrame, target_day: date, prices: pd.DataFrame) -> FloatArray:
    """Add the price-lag features; return the per-slot lineage (ns)."""
    y = prices["price"]
    lags = {k: same_slot_reference(y, target_day, k) for k in range(1, LOOKBACK_DAYS + 1)}
    out["price_lag_1d"] = lags[1]
    out["price_lag_7d"] = lags[LOOKBACK_DAYS]
    out["price_mean_7d_slot"] = pd.concat(lags.values(), axis=1).mean(axis=1)

    prev_slots = day_index(target_day - timedelta(days=1))
    prev = y.reindex(prev_slots).dropna()
    out["price_mean_1d"] = prev.mean() if len(prev) else np.nan
    out["price_std_1d"] = prev.std() if len(prev) > 1 else np.nan
    out["price_min_1d"] = prev.min() if len(prev) else np.nan
    out["price_max_1d"] = prev.max() if len(prev) else np.nan

    upsampled = prices["is_upsampled"].astype(float).where(y.notna())
    ups = pd.concat(
        [same_slot_reference(upsampled, target_day, k) for k in range(1, LOOKBACK_DAYS + 1)],
        axis=1,
    )
    out["is_upsampled_history"] = (ups.max(axis=1).fillna(0) > 0).astype(int)

    avail = _ns(prices["available_at"].where(y.notna()))
    slot_avail = pd.concat(
        [same_slot_reference(avail, target_day, k) for k in range(1, LOOKBACK_DAYS + 1)], axis=1
    ).max(axis=1)
    lineage: FloatArray = np.fmax(slot_avail.to_numpy(dtype=float), avail.reindex(prev_slots).max())
    return lineage


def _provider_features(out: pd.DataFrame, inputs: FeatureInputs) -> FloatArray:
    """Provider wind/solar/load and renewable-share forecasts; return lineage (ns)."""
    slots = out.index
    lineage = np.full(len(slots), np.nan)
    gen = _latest(inputs.gen_forecast, ["production_type"])
    by_type = {}
    for ptype in ["wind_onshore", "wind_offshore", "solar", "load"]:
        rows = gen[gen["production_type"] == ptype].set_index("ts_utc").reindex(slots)
        by_type[ptype] = rows["mw"].to_numpy(dtype=float)
        lineage = np.fmax(lineage, _ns(rows["issue_time_utc"]).to_numpy())
    out["wind_fc_mw"] = by_type["wind_onshore"] + by_type["wind_offshore"]  # NaN if either
    out["solar_fc_mw"] = by_type["solar"]
    out["load_fc_mw"] = by_type["load"]
    out["residual_load_fc"] = out["load_fc_mw"] - out["wind_fc_mw"] - out["solar_fc_mw"]

    ren = _latest(inputs.ren_forecast, []).set_index("ts_utc").reindex(slots)
    out["ren_share_fc_provider"] = ren["share_pct"].to_numpy(dtype=float)
    lineage = np.fmax(lineage, _ns(ren["issue_time_utc"]).to_numpy())

    out["wind_fc_missing"] = out["wind_fc_mw"].isna().astype(int)
    out["solar_fc_missing"] = out["solar_fc_mw"].isna().astype(int)
    out["load_fc_missing"] = out["load_fc_mw"].isna().astype(int)
    out["ren_share_fc_missing"] = out["ren_share_fc_provider"].isna().astype(int)
    result: FloatArray = lineage
    return result


def _weather_features(out: pd.DataFrame, inputs: FeatureInputs) -> FloatArray:
    """Weighted national weather forecast (latest issue per location); return lineage (ns)."""
    slots = out.index
    latest = _latest(inputs.weather, ["location", "variable"])
    weights = {name: loc.weight for name, loc in settings.weather.locations.items()}
    # astype(float): an empty slice (days before weather history) keeps string dtypes
    w = latest["location"].map(weights).astype(float)
    latest = latest.assign(w=w).dropna(subset=["w"])
    latest = latest.assign(wv=latest["w"] * latest["value"].astype(float))
    grouped = latest.groupby(["ts_utc", "variable"])
    avg = (grouped["wv"].sum() / grouped["w"].sum()).unstack("variable")
    issue = latest.groupby("ts_utc")["issue_time_utc"].max()
    for feature, variable in WEATHER_FEATURES.items():
        col = avg[variable] if variable in avg else pd.Series(dtype=float)
        out[feature] = col.reindex(slots).to_numpy(dtype=float)
    out["weather_missing"] = out[list(WEATHER_FEATURES)].isna().any(axis=1).astype(int)
    return _ns(issue.reindex(slots)).to_numpy()


def _wind_change(out: pd.DataFrame, target_day: date, inputs: FeatureInputs) -> FloatArray:
    """Wind forecast for D minus actual wind at the same slot on D-1 (D-2 if not public)."""
    actual = inputs.wind_actual
    ref = same_slot_reference(actual["mw"], target_day, 1)
    ref_avail = same_slot_reference(_ns(actual["available_at"]), target_day, 1)
    older = same_slot_reference(actual["mw"], target_day, 2)
    older_avail = same_slot_reference(_ns(actual["available_at"]), target_day, 2)
    use_older = ref.isna()
    ref = ref.where(~use_older, older)
    ref_avail = ref_avail.where(~use_older, older_avail)
    change = out["wind_fc_mw"].to_numpy(dtype=float) - ref.to_numpy()
    out["wind_fc_change_1d"] = change
    return np.where(np.isnan(change), np.nan, ref_avail.to_numpy())  # lineage only if used


def features_from(target_day: date, as_of: datetime, inputs: FeatureInputs) -> pd.DataFrame:
    """Compute the features from ``inputs`` exactly as given (no filtering - see module doc)."""
    out = calendar_features(target_day)
    lineage = _price_features(out, target_day, inputs.prices)
    lineage = np.fmax(lineage, _provider_features(out, inputs))
    lineage = np.fmax(lineage, _weather_features(out, inputs))
    lineage = np.fmax(lineage, _wind_change(out, target_day, inputs))
    out["input_max_time_utc"] = pd.to_datetime(lineage, utc=True).as_unit(TS_UNIT)
    out.insert(0, "as_of_utc", pd.Timestamp(as_of).tz_convert("UTC").as_unit(TS_UNIT))
    out.insert(0, "delivery_date", target_day)
    return out.rename_axis("ts_utc").reset_index()


def assert_no_leakage(features: pd.DataFrame, as_of: datetime | None = None) -> None:
    """Raise :class:`LeakageError` if any row used an input published after its ``as_of``."""
    limit = (
        pd.Series(pd.Timestamp(as_of), index=features.index)
        if as_of is not None
        else features["as_of_utc"]
    )
    used = features["input_max_time_utc"]
    late = used.notna() & (used > limit)
    if late.any():
        first = features.loc[late].iloc[0]
        raise LeakageError(
            f"{int(late.sum())} feature row(s) use data published after as_of, e.g. slot "
            f"{first['ts_utc']} used data from {first['input_max_time_utc']} "
            f"> {limit[late].iloc[0]}"
        )


def compute_features(target_day: date, as_of: datetime, inputs: FeatureInputs) -> pd.DataFrame:
    """Leakage-safe features for one delivery day: filter by ``as_of``, compute, verify."""
    known = known_inputs(window_inputs(inputs, target_day), as_of)
    features = features_from(target_day, as_of, known)
    assert_no_leakage(features, as_of)
    return features


def build_features(target_day: date, as_of: datetime, conn: Engine | Connection) -> pd.DataFrame:
    """Return one row per slot of ``target_day`` using only data available at ``as_of`` (UTC)."""
    return compute_features(target_day, as_of, load_inputs(conn, target_day, target_day))


def build_feature_table(conn: Engine | Connection, first_day: date, last_day: date) -> pd.DataFrame:
    """Features for every day, each built as of its own forecast cutoff (training data).

    Inputs are read once; every day goes through :func:`compute_features`, so each row is
    exactly what the live forecast would have seen at that day's cutoff.
    """
    inputs = load_inputs(conn, first_day, last_day)
    days = [first_day + timedelta(days=i) for i in range((last_day - first_day).days + 1)]
    frames = [compute_features(d, forecast_cutoff(d), inputs) for d in days]
    return pd.concat(frames, ignore_index=True)
