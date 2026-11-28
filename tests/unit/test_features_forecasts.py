"""Provider-forecast and weather features: latest issue <= as_of, missing flags, leakage."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.config import settings
from gridsense.features.build import (
    FEATURE_COLUMNS,
    MISSING_FLAGS,
    WEATHER_FEATURES,
    FeatureInputs,
    LeakageError,
    assert_no_leakage,
    compute_features,
    features_from,
    known_inputs,
    price_inputs,
    window_inputs,
)
from gridsense.models.baselines import day_index
from gridsense.timeutils import forecast_cutoff, local_midnight_utc

TARGET = date(2026, 6, 16)
AS_OF = forecast_cutoff(TARGET)  # 2026-06-15 08:00 UTC
SLOTS = day_index(TARGET)
T = pd.Timestamp


def prices() -> pd.DataFrame:
    days = [TARGET - timedelta(days=k) for k in range(8, 0, -1)]
    index = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    return price_inputs(pd.DataFrame({"price": 50.0, "is_upsampled": False}, index=index))


def gen_forecast(issue: pd.Timestamp, mw: dict[str, float]) -> pd.DataFrame:
    """One issue of provider forecasts for every slot of TARGET."""
    frames = [
        pd.DataFrame({"issue_time_utc": issue, "production_type": p, "mw": v}, index=SLOTS)
        for p, v in mw.items()
    ]
    return pd.concat(frames).rename_axis("ts_utc")


def weather(issue: pd.Timestamp, value_by_location: dict[str, float]) -> pd.DataFrame:
    """One issue of all four weather variables at the given locations."""
    rows = [
        pd.DataFrame(
            {"issue_time_utc": issue, "location": loc, "variable": var, "value": v}, index=SLOTS
        )
        for loc, v in value_by_location.items()
        for var in WEATHER_FEATURES.values()
    ]
    return pd.concat(rows).rename_axis("ts_utc")


def sorted_ts(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_index(kind="stable")


EARLY = T("2026-06-14 18:00", tz="UTC")  # D-2 evening: before the cutoff
LATE = T("2026-06-15 16:00", tz="UTC")  # D-1 18:00 local: after the cutoff
LOCS = list(settings.weather.locations)


def inputs() -> FeatureInputs:
    gen = pd.concat(
        [
            gen_forecast(EARLY, {"wind_onshore": 10_000, "wind_offshore": 2_000, "load": 50_000,
                                 "solar": 5_000}),
            gen_forecast(LATE, {"wind_onshore": 99_999, "wind_offshore": 99_999, "load": 1,
                                "solar": 99_999}),
        ]
    )  # fmt: skip
    wx = pd.concat(
        [
            weather(EARLY, dict.fromkeys(LOCS, 1.0) | {LOCS[0]: 7.0}),  # mean of 7,1,1,1,1,1 = 2
            weather(LATE, dict.fromkeys(LOCS, 500.0)),
        ]
    )
    ren = pd.DataFrame({"issue_time_utc": EARLY, "share_pct": 61.0}, index=SLOTS)
    actual_index = pd.DatetimeIndex(
        np.concatenate([day_index(TARGET - timedelta(days=k)) for k in (2, 1)])
    )
    lag = pd.Timedelta(minutes=15 + settings.ingestion.actual_generation_lag_minutes)
    actual = pd.DataFrame({"mw": 8_000.0, "available_at": actual_index + lag}, index=actual_index)
    actual.loc[actual.index >= local_midnight_utc(TARGET - timedelta(days=1)), "mw"] = 9_000.0
    return FeatureInputs(
        prices=prices(),
        gen_forecast=sorted_ts(gen),
        weather=sorted_ts(wx),
        ren_forecast=ren.rename_axis("ts_utc"),
        wind_actual=actual.rename_axis("ts_utc"),
    )


INPUTS = inputs()


def test_latest_issue_before_as_of_is_used() -> None:
    """Only the D-2 issue is public at the cutoff; the D-1 18:00 issue is ignored."""
    f = compute_features(TARGET, AS_OF, INPUTS)
    assert (f["wind_fc_mw"] == 12_000).all()
    assert (f["load_fc_mw"] == 50_000).all() and (f["solar_fc_mw"] == 5_000).all()
    assert (f["residual_load_fc"] == 50_000 - 12_000 - 5_000).all()
    assert (f["ren_share_fc_provider"] == 61.0).all()
    for feature in WEATHER_FEATURES:
        assert f[feature].to_numpy() == pytest.approx(2.0)  # weighted mean of 7,1,1,1,1,1
    assert (f[MISSING_FLAGS] == 0).all().all()
    assert set(FEATURE_COLUMNS) <= set(f.columns)


def test_newer_issue_wins_once_public() -> None:
    """With as_of after the late issue, the late values are used."""
    f = compute_features(TARGET, LATE + pd.Timedelta(minutes=1), INPUTS)
    assert (f["wind_fc_mw"] == 2 * 99_999).all() and (f["load_fc_mw"] == 1).all()
    assert f["wind_speed_100m_fc"].to_numpy() == pytest.approx(500.0)


def test_missing_flags_and_fallback() -> None:
    """Missing provider forecasts stay NaN with flag 1; weather still fills the row."""
    no_wind = INPUTS.gen_forecast[INPUTS.gen_forecast["production_type"] != "wind_offshore"]
    f = compute_features(
        TARGET, AS_OF, FeatureInputs(prices=INPUTS.prices, gen_forecast=no_wind,
                                     weather=INPUTS.weather)
    )  # fmt: skip
    assert f["wind_fc_mw"].isna().all() and (f["wind_fc_missing"] == 1).all()  # needs both
    assert f["residual_load_fc"].isna().all() and f["wind_fc_change_1d"].isna().all()
    assert (f["load_fc_missing"] == 0).all() and (f["ren_share_fc_missing"] == 1).all()
    assert (f["weather_missing"] == 0).all() and f["temp_fc"].notna().all()

    nothing = compute_features(TARGET, AS_OF, FeatureInputs(prices=INPUTS.prices))
    assert (nothing[MISSING_FLAGS] == 1).all().all()
    assert nothing["price_lag_1d"].notna().all()  # prices still there


def test_wind_change_uses_latest_public_actual() -> None:
    """Morning slots: D-1 actual is public (9,000); later slots fall back to D-2 (8,000)."""
    f = compute_features(TARGET, AS_OF, INPUTS)
    # D-1 actuals are public until 08:00 UTC - 3h15 = 04:45 UTC, i.e. slots up to 06:30 local.
    early_slot = f["hour_local"] == 3
    late_slot = f["hour_local"] == 20
    assert (f.loc[early_slot, "wind_fc_change_1d"] == 12_000 - 9_000).all()
    assert (f.loc[late_slot, "wind_fc_change_1d"] == 12_000 - 8_000).all()


def test_leakage_check_covers_issue_times() -> None:
    """Forecast rows issued after as_of are caught when the filter is bypassed."""
    window = window_inputs(INPUTS, TARGET)
    with pytest.raises(LeakageError):
        assert_no_leakage(features_from(TARGET, AS_OF, window))  # includes the LATE issue
    f = features_from(TARGET, AS_OF, known_inputs(window, AS_OF))
    assert_no_leakage(f)
    assert (f["input_max_time_utc"] <= T(AS_OF)).all()
    assert (f["input_max_time_utc"] >= EARLY).all()  # forecast issue times are tracked


def test_late_weather_issue_alone_is_caught() -> None:
    """Even a single late weather row (one location, one variable) trips the check."""
    late_row = weather(LATE, {LOCS[0]: 3.0}).iloc[[10]]
    leaky = FeatureInputs(
        prices=INPUTS.prices,
        weather=sorted_ts(pd.concat([weather(EARLY, dict.fromkeys(LOCS, 1.0)), late_row])),
    )
    with pytest.raises(LeakageError, match="1 feature row"):
        assert_no_leakage(features_from(TARGET, AS_OF, leaky))
    assert_no_leakage(compute_features(TARGET, AS_OF, leaky))


def test_day_without_weather_history() -> None:
    """A day before the weather history (empty slice of a string-typed frame) is flagged."""
    wx = INPUTS.weather.astype({"location": "string[pyarrow]", "variable": "string[pyarrow]"})
    f = compute_features(
        TARGET + timedelta(days=30), forecast_cutoff(TARGET + timedelta(days=30)),
        FeatureInputs(prices=INPUTS.prices, weather=wx),
    )  # fmt: skip
    assert (f["weather_missing"] == 1).all() and f["temp_fc"].isna().all()
