"""LightGBM quantile model on a synthetic fixture dataset (spec Section 20, model tests)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.evaluation.backtest import run_backtest, with_availability
from gridsense.features.build import FEATURE_COLUMNS, LeakageError, calendar_features
from gridsense.models.baselines import day_index
from gridsense.models.lgbm import LGBMQuantileModel
from gridsense.timeutils import forecast_cutoff, price_available_at

FAST = {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 20,
        "random_state": 0}  # fmt: skip
FIRST, LAST = date(2024, 10, 1), date(2025, 4, 10)
TEST_DAYS = [date(2025, 3, 25) + timedelta(days=i) for i in range(14)]  # includes 03-30 (92)


def synthetic() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature table + price history: price = daily shape - 6 * wind forecast + noise."""
    rng = np.random.default_rng(7)
    frames = []
    for i in range((LAST - FIRST).days + 1):
        day = FIRST + timedelta(days=i)
        cal = calendar_features(day)
        wind = rng.uniform(0, 15) + rng.normal(0, 1, len(cal))  # forecast known at cutoff
        f = cal.assign(wind_speed_100m_fc=wind)
        for col in FEATURE_COLUMNS:
            if col not in f:
                f[col] = np.nan
        f["y"] = (
            80 + 40 * np.sin((f["hour_local"] - 6) / 24 * 2 * np.pi) - 6 * wind
            + 10 * f["is_weekend"] * -1 + rng.normal(0, 3, len(f))
        )  # fmt: skip
        f["delivery_date"] = day
        f["as_of_utc"] = pd.Timestamp(forecast_cutoff(day))
        f["input_max_time_utc"] = pd.Timestamp(price_available_at(day - timedelta(days=1)))
        frames.append(f.rename_axis("ts_utc").reset_index())
    table = pd.concat(frames, ignore_index=True)
    prices = table.set_index("ts_utc")["y"]
    return table.drop(columns="y"), with_availability(prices)


TABLE, DATA = synthetic()


def model(**kw: object) -> LGBMQuantileModel:
    return LGBMQuantileModel(features=TABLE, params=FAST, validation_days=28,
                             early_stopping_rounds=30, **kw)  # type: ignore[arg-type]  # fmt: skip


def test_lgbm_p50_beats_seasonal_naive() -> None:
    """The price depends on a forecastable driver, so LightGBM must beat the 7-day baseline."""
    result = run_backtest(model(), DATA, TEST_DAYS, retrain_every_days=7)
    s = result.summary
    assert s["mae"] < s["baseline_mae"] and s["skill"] > 0.3
    assert "coverage_p10_p90" not in s  # p50 only
    assert [f["target_day"] for f in result.fits] == [TEST_DAYS[0], TEST_DAYS[7]]
    assert result.fits[0]["best_iteration_p50"] >= 1


def test_predictions_have_one_row_per_slot() -> None:
    """92 slots on the spring DST day, 96 otherwise."""
    m = model()
    m.fit(DATA.loc[DATA["available_at"] <= pd.Timestamp(forecast_cutoff(TEST_DAYS[0]))],
          TEST_DAYS[0])  # fmt: skip
    for day in TEST_DAYS:
        fc = m.predict(DATA, day)
        assert len(fc) == len(day_index(day))
        assert fc["p50"].notna().all() and fc["p10"].isna().all()
    assert len(m.predict(DATA, date(2025, 3, 30))) == 92


def test_training_rows_end_before_the_cutoff() -> None:
    """Only days before D are used, even if later prices are handed over."""
    rows = model().training_rows(DATA, TEST_DAYS[0])
    assert rows["delivery_date"].max() == TEST_DAYS[0] - timedelta(days=1)


def test_training_row_built_after_cutoff_is_rejected() -> None:
    """A feature row whose inputs were published after the cutoff of D raises LeakageError."""
    bad = TABLE.copy()
    d1 = TEST_DAYS[0] - timedelta(days=1)
    bad.loc[bad["delivery_date"] == d1, "input_max_time_utc"] = pd.Timestamp(
        forecast_cutoff(TEST_DAYS[0])
    ) + pd.Timedelta(hours=1)
    m = LGBMQuantileModel(features=bad, params=FAST)
    with pytest.raises(LeakageError):
        m.fit(DATA, TEST_DAYS[0])


def test_unknown_quantile_and_unfitted_model() -> None:
    with pytest.raises(ValueError):
        LGBMQuantileModel(features=TABLE, quantiles=(0.3,))
    with pytest.raises(RuntimeError):
        model().predict(DATA, TEST_DAYS[0])
