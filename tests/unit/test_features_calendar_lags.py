"""Calendar + price-lag features and the mandatory leakage test (spec Sections 10 and 20)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.features.build import (
    FEATURE_COLUMNS,
    FeatureInputs,
    LeakageError,
    assert_no_leakage,
    calendar_features,
    compute_features,
    features_from,
    is_bridge_day,
    price_inputs,
)
from gridsense.models.baselines import day_index
from gridsense.timeutils import forecast_cutoff, price_available_at

BERLIN = "Europe/Berlin"


def synthetic_inputs(start: date, end: date, hourly_until: date | None = None) -> FeatureInputs:
    """price = 100 * local hour + minute + day of year (unique per slot and day)."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    index = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    local = index.tz_convert(BERLIN)
    df = pd.DataFrame(
        {
            "price": 100.0 * local.hour + local.minute + local.day_of_year,
            "is_upsampled": local.date < hourly_until if hourly_until else False,
        },
        index=index,
    )
    return FeatureInputs(prices=price_inputs(df))


INPUTS = synthetic_inputs(date(2026, 3, 1), date(2026, 11, 28))
TARGET = date(2026, 6, 16)  # Tuesday, day of year 167
AS_OF = forecast_cutoff(TARGET)  # 2026-06-15 10:00 local


# ---------------------------------------------------------------------------- calendar
def test_calendar_features() -> None:
    """Slot numbering, local hour/quarter and the calendar flags."""
    cal = calendar_features(TARGET)
    assert list(cal["slot_of_day"]) == list(range(96))
    assert cal["hour_local"].iloc[4 * 18 + 3] == 18 and cal["quarter"].iloc[4 * 18 + 3] == 3
    assert (cal["dow"] == 1).all() and (cal["is_weekend"] == 0).all()
    assert (calendar_features(date(2026, 6, 20))["is_weekend"] == 1).all()  # Saturday
    assert (calendar_features(date(2026, 5, 14))["is_holiday_de"] == 1).all()  # Ascension
    assert is_bridge_day(date(2026, 5, 15))  # Friday after Ascension Thursday
    assert not is_bridge_day(date(2026, 5, 13)) and not is_bridge_day(date(2026, 5, 16))
    assert len(calendar_features(date(2026, 3, 29))) == 92
    assert list(calendar_features(date(2026, 10, 25))["hour_local"].iloc[8:16]) == [2] * 8


# ---------------------------------------------------------------------------- price lags
def test_price_lag_features_by_hand() -> None:
    """D-1 = day 166, D-7 = day 160; 18:30 slot = 1830 + day of year."""
    f = compute_features(TARGET, AS_OF, INPUTS)
    assert set(FEATURE_COLUMNS) <= set(f.columns)
    f = f.set_index("slot_of_day")
    s = 4 * 18 + 2  # 18:30
    assert f.loc[s, "price_lag_1d"] == 1830 + 166
    assert f.loc[s, "price_lag_7d"] == 1830 + 160
    assert f.loc[s, "price_mean_7d_slot"] == pytest.approx(1830 + 163)  # mean of 160..166
    # Day D-1: hour*100 + minute over 96 slots: mean = 100*11.5 + 22.5 = 1172.5, + 166
    assert f.loc[s, "price_mean_1d"] == pytest.approx(1172.5 + 166)
    assert f.loc[s, "price_min_1d"] == 166 and f.loc[s, "price_max_1d"] == 2345 + 166
    assert (f["price_std_1d"] == f["price_std_1d"].iloc[0]).all()  # one value per day
    assert (f["is_upsampled_history"] == 0).all()


def test_is_upsampled_history() -> None:
    """Lags reaching into hourly (up-sampled) history are flagged."""
    inputs = synthetic_inputs(date(2025, 9, 1), date(2025, 10, 20), hourly_until=date(2025, 10, 1))
    flag = lambda d: compute_features(d, forecast_cutoff(d), inputs)["is_upsampled_history"]  # noqa: E731
    assert (flag(date(2025, 10, 5)) == 1).all()  # D-7 = 09-28 hourly
    assert (flag(date(2025, 10, 9)) == 0).all()  # D-7 .. D-1 all 15-minute


# ---------------------------------------------------------------------------- leakage test
def test_no_feature_row_uses_data_after_as_of() -> None:
    """Mandatory leakage test over ~8 months incl. both DST switches."""
    for day in pd.date_range("2026-03-10", "2026-11-28").date:
        as_of = forecast_cutoff(day)
        f = compute_features(day, as_of, INPUTS)
        assert len(f) == len(day_index(day))
        assert (f["input_max_time_utc"] <= pd.Timestamp(as_of)).all()
        assert_no_leakage(f)


def test_why_d_minus_1_prices_are_allowed() -> None:
    """D-1 slots lie after the cutoff in time, but were published on D-2 13:00 (auction)."""
    f = compute_features(TARGET, AS_OF, INPUTS)
    last_d1_slot = day_index(TARGET - timedelta(days=1))[-1]
    assert last_d1_slot > pd.Timestamp(AS_OF)  # D-1 23:45 is later than D-1 10:00 ...
    assert price_available_at(TARGET - timedelta(days=1)) < AS_OF  # ... but already public
    assert f["price_lag_1d"].notna().all()
    assert (
        f["input_max_time_utc"] == pd.Timestamp(price_available_at(TARGET - timedelta(1)))
    ).all()


def test_future_data_does_not_change_features() -> None:
    """Corrupting everything published after as_of leaves the features identical."""
    poisoned = INPUTS.prices.copy()
    poisoned.loc[poisoned["available_at"] > pd.Timestamp(AS_OF), "price"] = 1e6
    a = compute_features(TARGET, AS_OF, INPUTS)
    b = compute_features(TARGET, AS_OF, FeatureInputs(poisoned))
    pd.testing.assert_frame_equal(a, b)


def test_deliberate_leak_late_price_is_caught() -> None:
    """Inject a D-1 price published *after* the cutoff (a late correction): the check fails."""
    prices = INPUTS.prices.copy()
    slot = day_index(TARGET - timedelta(days=1))[72]  # D-1 18:00
    prices.loc[slot, "price"] = 9999.0
    prices.loc[slot, "available_at"] = pd.Timestamp(AS_OF) + pd.Timedelta(hours=2)
    leaky = features_from(TARGET, AS_OF, FeatureInputs(prices))  # bypasses the as_of filter
    with pytest.raises(LeakageError, match="published after as_of"):
        assert_no_leakage(leaky)
    # The real pipeline filters the late row out: no error, and the value is not used.
    safe = compute_features(TARGET, AS_OF, FeatureInputs(prices))
    assert 9999.0 not in safe["price_lag_1d"].to_numpy()
    assert np.isnan(safe.loc[safe["slot_of_day"] == 72, "price_lag_1d"]).all()


def test_deliberate_leak_earlier_as_of_is_caught() -> None:
    """With as_of = D-2 10:00 the D-1 prices are not public yet (published D-2 13:00)."""
    early = datetime(2026, 6, 14, 8, tzinfo=UTC)  # D-2 10:00 local
    with pytest.raises(LeakageError):
        assert_no_leakage(features_from(TARGET, early, FeatureInputs(INPUTS.prices)))
    f = compute_features(TARGET, early, INPUTS)
    assert f["price_lag_1d"].isna().all() and f["price_lag_7d"].notna().all()
    assert f["price_mean_1d"].isna().all()
