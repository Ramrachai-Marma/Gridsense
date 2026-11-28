"""build_features(target_day, as_of, conn): one leakage-free feature row per slot (spec 10).

Two layers:

- :func:`build_features` loads the inputs from the database and calls :func:`compute_features`.
- :func:`compute_features` keeps only input rows that were public at ``as_of`` and computes the
  features. Training (backtest) and serving use the same function, so they cannot drift apart.

Every feature row carries ``input_max_time_utc``: the latest time at which any input used for
that row became public. :func:`assert_no_leakage` checks it is <= ``as_of`` (spec Section 20).
For prices that time is the publication of the day-ahead auction (``price_available_at``), not
the delivery slot: the prices of D-1 run until D-1 23:45, after the 10:00 cutoff, but they were
fixed and published on D-2 at about 13:00, so they are known at the cutoff and allowed.

Features (Step 4.1 - calendar and price lags):

``slot_of_day, hour_local, quarter, dow, is_weekend, month, is_holiday_de, is_bridge_day,
price_lag_1d, price_lag_7d, price_mean_7d_slot, price_mean_1d, price_std_1d, price_min_1d,
price_max_1d, is_upsampled_history``
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd
from sqlalchemy import Connection, Engine, text

from gridsense.config import settings
from gridsense.models.baselines import day_index, same_slot_reference
from gridsense.timeutils import local_midnight_utc, local_tz, price_available_at
from gridsense.validation.schemas import TS_UNIT

FEATURE_VERSION = "1"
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
FEATURE_COLUMNS = CALENDAR_FEATURES + PRICE_FEATURES
LOOKBACK_DAYS = 7  # price_lag_7d / price_mean_7d_slot need D-7 .. D-1


class LeakageError(AssertionError):
    """A feature row used an input that was not public at ``as_of``."""


@dataclass(frozen=True)
class FeatureInputs:
    """Raw inputs indexed by UTC slot; every row has the time it became public."""

    prices: pd.DataFrame  # price, is_upsampled, available_at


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
    out["available_at"] = pd.DatetimeIndex(out["available_at"]).as_unit(TS_UNIT)
    return out.rename_axis("ts_utc")


def load_inputs(conn: Engine | Connection, first_day: date, last_day: date) -> FeatureInputs:
    """Read everything needed to build features for ``first_day`` .. ``last_day``."""
    start = local_midnight_utc(first_day - timedelta(days=LOOKBACK_DAYS))
    end = local_midnight_utc(last_day + timedelta(days=1))
    query = text(
        "SELECT ts_utc, price_eur_mwh AS price, is_upsampled FROM prices "
        "WHERE bzn = :bzn AND ts_utc >= :start AND ts_utc < :end ORDER BY ts_utc"
    )
    df = pd.read_sql(query, conn, params={"bzn": settings.market.bzn, "start": start, "end": end})
    df.index = pd.DatetimeIndex(df.pop("ts_utc")).tz_convert("UTC")
    return FeatureInputs(prices=price_inputs(df))


def known_inputs(inputs: FeatureInputs, as_of: datetime) -> FeatureInputs:
    """Only rows that were public at ``as_of``."""
    prices = inputs.prices
    return FeatureInputs(prices=prices.loc[prices["available_at"] <= pd.Timestamp(as_of)])


# ------------------------------------------------------------------------------------ features
def _ns(ts: pd.Series) -> pd.Series:
    """Timestamps as float nanoseconds (NaN for NaT), so they can go through numeric helpers."""
    values = pd.DatetimeIndex(ts).as_unit("ns").asi8.astype(float)
    values[pd.isna(ts).to_numpy()] = np.nan
    return pd.Series(values, index=ts.index)


def features_from(target_day: date, as_of: datetime, inputs: FeatureInputs) -> pd.DataFrame:
    """Compute the features from ``inputs`` exactly as given (no filtering - see module doc)."""
    out = calendar_features(target_day)
    prices = inputs.prices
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

    # Lineage: when did each row's inputs become public?
    avail = _ns(prices["available_at"].where(y.notna()))
    slot_avail = pd.concat(
        [same_slot_reference(avail, target_day, k) for k in range(1, LOOKBACK_DAYS + 1)], axis=1
    ).max(axis=1)
    day_avail = avail.reindex(prev_slots).max()
    lineage = np.fmax(slot_avail.to_numpy(), day_avail)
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
    features = features_from(target_day, as_of, known_inputs(inputs, as_of))
    assert_no_leakage(features, as_of)
    return features


def build_features(target_day: date, as_of: datetime, conn: Engine | Connection) -> pd.DataFrame:
    """Return one row per slot of ``target_day`` using only data available at ``as_of`` (UTC)."""
    return compute_features(target_day, as_of, load_inputs(conn, target_day, target_day))
