"""Naive-1d and seasonal-naive-7d baselines with residual-quantile intervals (spec Section 11.2).

- Point forecast (P50) = price of the same local slot ``lag_days`` earlier.
- P10/P90 = P50 + empirical 10 % / 90 % quantiles of the baseline's own residuals over the last
  ``window_days`` (28) delivery days before the target day.

"Same slot" means the same local wall-clock time, so DST days work: on a 100-slot day the
repeated 02:xx hour uses the first 02:xx of the reference day; when the reference day is a
92-slot day the missing 02:xx slots take the last earlier price (01:45). Real gaps in the data
stay NaN.

Only prices of delivery days before the target day are used: at the cutoff (D-1 10:00) all
prices up to and including D-1 are known (auctioned on D-2), prices for D are not (spec 9).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from gridsense.timeutils import local_midnight_utc, local_tz, slots_for_local_day
from gridsense.validation.schemas import TS_UNIT

RESIDUAL_WINDOW_DAYS = 28


@lru_cache(maxsize=8192)
def day_index(day: date) -> pd.DatetimeIndex:
    """UTC slot starts of a local day (92/96/100 slots); cached, treat as read-only."""
    return pd.DatetimeIndex(slots_for_local_day(day)).as_unit(TS_UNIT)


@lru_cache(maxsize=8192)
def _wall_clock(day: date) -> pd.Index:
    """Local 'HH:MM' label of each slot of ``day``."""
    labels: pd.Index = pd.Index(day_index(day).tz_convert(local_tz()).strftime("%H:%M"))
    return labels


def known_at_cutoff(prices: pd.Series, target_day: date) -> pd.Series:
    """Prices known at the cutoff of ``target_day``: delivery days up to D-1 only."""
    return prices.loc[prices.index < pd.Timestamp(local_midnight_utc(target_day))]


def same_slot_reference(prices: pd.Series, target_day: date, lag_days: int) -> pd.Series:
    """Price at the same local time ``lag_days`` before, indexed by the target day's UTC slots."""
    target = day_index(target_day)
    ref_day = target_day - timedelta(days=lag_days)
    ref = pd.Series(prices.reindex(day_index(ref_day)).to_numpy(), index=_wall_clock(ref_day))
    ref = ref[~ref.index.duplicated(keep="first")]  # 100-slot day: first 02:xx
    keys = _wall_clock(target_day)
    values = np.array(ref.reindex(keys), dtype=float)  # writable copy
    absent = ~keys.isin(ref.index)  # 92-slot reference day has no 02:xx
    if absent.any():
        pos = ref.index.searchsorted(keys[absent]) - 1  # last earlier wall-clock time
        values[absent] = np.where(pos >= 0, ref.to_numpy(dtype=float)[pos.clip(0)], np.nan)
    return pd.Series(values, index=target, name="price")


def residuals(prices: pd.Series, target_day: date, lag_days: int, window_days: int) -> np.ndarray:
    """Actual minus baseline prediction for every slot of the ``window_days`` days before D."""
    out = []
    for back in range(window_days, 0, -1):
        day = target_day - timedelta(days=back)
        pred = same_slot_reference(prices, day, lag_days)
        actual = prices.reindex(pred.index)
        out.append((actual - pred).dropna().to_numpy())
    return np.concatenate(out) if out else np.array([])


@dataclass(frozen=True)
class SeasonalNaive:
    """Same-slot-``lag_days``-ago forecaster with empirical residual-quantile intervals."""

    name: str
    lag_days: int
    window_days: int = RESIDUAL_WINDOW_DAYS

    def predict(self, prices: pd.Series, target_day: date) -> pd.DataFrame:
        """Forecast one delivery day: columns ``ts_utc, p10, p50, p90``.

        ``prices`` is the price history indexed by UTC slot start; anything from the target
        day on is ignored, so passing the full history cannot leak.
        """
        known = known_at_cutoff(prices, target_day)
        p50 = same_slot_reference(known, target_day, self.lag_days)
        res = residuals(known, target_day, self.lag_days, self.window_days)
        point = p50.to_numpy()
        if len(res) == 0:  # no history to size the interval
            q = np.column_stack([np.full_like(point, np.nan), point, np.full_like(point, np.nan)])
        else:
            lo, hi = np.quantile(res, [0.1, 0.9])
            # sorting keeps p10 <= p50 <= p90 even if the residuals are biased
            q = np.sort(np.column_stack([point + lo, point, point + hi]), axis=1)
        return pd.DataFrame({"ts_utc": p50.index, "p10": q[:, 0], "p50": q[:, 1], "p90": q[:, 2]})


NAIVE_1D = SeasonalNaive("naive_1d", lag_days=1)
SEASONAL_NAIVE_7D = SeasonalNaive("seasonal_naive_7d", lag_days=7)
BASELINES = {b.name: b for b in (NAIVE_1D, SEASONAL_NAIVE_7D)}
