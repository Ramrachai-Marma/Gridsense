"""Naive-1d / seasonal-naive-7d baselines on synthetic prices (hand-checkable, no database)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.evaluation.metrics import mae
from gridsense.models.baselines import (
    NAIVE_1D,
    SEASONAL_NAIVE_7D,
    SeasonalNaive,
    day_index,
    residuals,
    same_slot_reference,
)

BERLIN = "Europe/Berlin"


def synthetic_prices(start: date, end: date) -> pd.Series:
    """price = 100 * local hour + minute, +10 on even days of the year, -10 on odd ones."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    index = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    local = index.tz_convert(BERLIN)
    sign = np.where(local.day_of_year % 2 == 0, 10.0, -10.0)
    return pd.Series(100.0 * local.hour + local.minute + sign, index=index)


PRICES = synthetic_prices(date(2026, 2, 1), date(2026, 11, 28))


def test_naive_1d_is_yesterdays_price() -> None:
    """P50 for Tue 2026-06-16 = Mon 2026-06-15 at the same slot (day 166, even: +10)."""
    fc = NAIVE_1D.predict(PRICES, date(2026, 6, 16))
    assert len(fc) == 96
    assert fc["p50"].iloc[0] == pytest.approx(0 + 10)  # 00:00 on the 15th
    assert fc["p50"].iloc[4 * 18 + 2] == pytest.approx(1800 + 30 + 10)  # 18:30


def test_seasonal_naive_7d_uses_last_week() -> None:
    """P50 for 2026-06-16 = the same slots on 2026-06-09."""
    fc = SEASONAL_NAIVE_7D.predict(PRICES, date(2026, 6, 16))
    expected = PRICES.reindex(day_index(date(2026, 6, 9))).to_numpy()
    np.testing.assert_allclose(fc["p50"], expected)


def test_residual_quantile_intervals_by_hand() -> None:
    """Day effects alternate +10/-10, so 1-day residuals are +20 and -20, 14 days each.

    10 % quantile = -20, 90 % quantile = +20 -> P10 = P50 - 20, P90 = P50 + 20.
    """
    res = residuals(PRICES, date(2026, 6, 16), lag_days=1, window_days=28)
    assert len(res) == 28 * 96
    assert sorted(set(res.round(6))) == [-20.0, 20.0]
    fc = NAIVE_1D.predict(PRICES, date(2026, 6, 16))
    np.testing.assert_allclose(fc["p10"], fc["p50"] - 20)
    np.testing.assert_allclose(fc["p90"], fc["p50"] + 20)


def test_naive_mae_by_hand() -> None:
    """Every naive-1d error is exactly 20 (+10 vs -10 day effect), so the MAE is 20."""
    target = date(2026, 6, 16)
    fc = NAIVE_1D.predict(PRICES, target)
    assert mae(PRICES.reindex(day_index(target)), fc["p50"]) == pytest.approx(20.0)


def test_future_prices_are_ignored() -> None:
    """Corrupting the target day and later cannot change the forecast (no leakage)."""
    target = date(2026, 6, 16)
    poisoned = PRICES.copy()
    poisoned[poisoned.index >= day_index(target)[0]] = 1e6
    for model in (NAIVE_1D, SEASONAL_NAIVE_7D):
        pd.testing.assert_frame_equal(
            model.predict(PRICES, target), model.predict(poisoned, target)
        )


@pytest.mark.parametrize(
    ("target", "n_slots"),
    [(date(2026, 3, 29), 92), (date(2026, 3, 30), 96), (date(2026, 10, 25), 100)],
)
def test_dst_days_follow_local_wall_clock(target: date, n_slots: int) -> None:
    """The forecast has one value per slot of the local day, matched by wall-clock time."""
    fc = NAIVE_1D.predict(PRICES, target)
    assert len(fc) == n_slots
    assert fc["p50"].notna().all()
    local = pd.DatetimeIndex(fc["ts_utc"]).tz_convert(BERLIN)
    hour_minute = 100.0 * local.hour + local.minute
    sign = -10.0 if (target - timedelta(days=1)).timetuple().tm_yday % 2 else 10.0
    expected = hour_minute + sign
    if target == date(2026, 3, 30):  # reference 03-29 has no 02:xx -> uses 01:45
        expected = np.where(local.hour == 2, 145.0 + sign, expected)
    np.testing.assert_allclose(fc["p50"], expected)


def test_repeated_hour_uses_first_occurrence() -> None:
    """Reference 2026-10-25 has 02:xx twice; the first one is used for 2026-10-26."""
    prices = PRICES.copy()
    second_0200 = day_index(date(2026, 10, 25))[12]  # 02:00 CET = second 02:00
    prices[second_0200] = -999.0
    ref = same_slot_reference(prices, date(2026, 10, 26), lag_days=1)
    assert (ref != -999.0).all()


def test_gaps_stay_missing() -> None:
    """A missing reference price is not invented."""
    prices = PRICES.drop(day_index(date(2026, 6, 15))[:4])
    fc = NAIVE_1D.predict(prices, date(2026, 6, 16))
    assert fc["p50"].iloc[:4].isna().all() and fc["p50"].iloc[4:].notna().all()


def test_without_history_intervals_are_missing() -> None:
    """No residual history -> P10/P90 unknown; P50 still from the reference day."""
    short = PRICES[PRICES.index < day_index(date(2026, 2, 3))[0]]
    fc = SeasonalNaive("naive_1d", 1, window_days=0).predict(short, date(2026, 2, 3))
    assert fc["p50"].notna().all() and fc["p10"].isna().all()


def test_quantiles_never_cross() -> None:
    """Biased residuals (all positive) still give p10 <= p50 <= p90."""
    trend = PRICES + np.arange(len(PRICES)) * 0.5  # rising prices -> naive under-predicts
    fc = NAIVE_1D.predict(trend, date(2026, 6, 16))
    assert (fc["p10"] <= fc["p50"]).all() and (fc["p50"] <= fc["p90"]).all()
