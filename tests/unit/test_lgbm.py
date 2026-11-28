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


def test_quantiles_never_cross_and_intervals_are_scored() -> None:
    """p10 <= p50 <= p90 on every slot; pinball loss and P10-P90 coverage are reported."""
    m = model(quantiles=(0.1, 0.5, 0.9), name="lgbm_quantiles")
    result = run_backtest(m, DATA, TEST_DAYS, retrain_every_days=7)
    p = result.predictions
    assert p[["p10", "p50", "p90"]].notna().all().all()
    assert ((p["p10"] <= p["p50"]) & (p["p50"] <= p["p90"])).all()
    s = result.summary
    assert {"pinball_p10", "pinball_p50", "pinball_p90", "coverage_p10_p90"} <= set(s)
    assert 0.5 < s["coverage_p10_p90"] < 0.97  # noise sigma 3 -> roughly 80 % inside
    assert s["pinball_p10"] < s["pinball_p50"]  # tails are cheaper to miss than the median
    assert set(result.fits[0]) >= {"best_iteration_p10", "best_iteration_p50", "best_iteration_p90"}


def test_crossing_raw_predictions_are_sorted() -> None:
    """Even if the raw quantile models cross, the output is sorted per slot."""

    class Fixed:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), self.value)

    m = model(quantiles=(0.1, 0.5, 0.9))
    m.models = {0.1: Fixed(90.0), 0.5: Fixed(50.0), 0.9: Fixed(10.0)}  # type: ignore[dict-item]
    fc = m.predict(DATA, TEST_DAYS[0])
    assert (fc["p10"] == 10).all() and (fc["p50"] == 50).all() and (fc["p90"] == 90).all()


def test_conformal_offset_by_hand() -> None:
    """Residuals y - pred = 1..10 -> offset for p90 = 90 % quantile = 9.1; p50 is never shifted."""

    class Zero:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(X))

    m = model(quantiles=(0.1, 0.5, 0.9))
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series(np.arange(1.0, 11.0))
    assert m._calibration_offset(0.9, Zero(), X, y) == pytest.approx(9.1)  # type: ignore[arg-type]
    assert m._calibration_offset(0.1, Zero(), X, y) == pytest.approx(1.9)  # type: ignore[arg-type]
    assert m._calibration_offset(0.5, Zero(), X, y) == 0.0  # type: ignore[arg-type]
    off = model(quantiles=(0.1, 0.5, 0.9), conformal_calibration=False)
    assert off._calibration_offset(0.9, Zero(), X, y) == 0.0  # type: ignore[arg-type]


def test_offsets_are_applied_and_logged() -> None:
    """Fitted offsets shift p10/p90 predictions and appear in the fit info."""
    m = model(quantiles=(0.1, 0.5, 0.9))
    m.fit(DATA, TEST_DAYS[0])
    assert m.offsets[0.5] == 0.0 and {"offset_p10", "offset_p90"} <= set(m.last_fit_info)
    raw90 = m.models[0.9].predict(TABLE.loc[TABLE["delivery_date"] == TEST_DAYS[0],
                                            m.feature_columns])  # fmt: skip
    fc = m.predict(DATA, TEST_DAYS[0])
    assert np.allclose(np.sort(np.column_stack([fc["p90"]]), axis=1).ravel(),
                       np.maximum(raw90 + m.offsets[0.9], fc["p50"]))  # fmt: skip


def test_backtest_with_rolling_calibration_keeps_raw_and_no_crossing() -> None:
    """With a calibrator the raw model interval is kept and the result still never crosses."""
    from gridsense.models.calibration import RollingConformal

    days = [date(2025, 3, 10) + timedelta(days=i) for i in range(28)]
    m = model(quantiles=(0.1, 0.5, 0.9))
    result = run_backtest(m, DATA, days, 14, RollingConformal(window_days=28, min_days=14))
    p = result.predictions
    assert {"p10_model", "p90_model"} <= set(p.columns)
    first14 = p["delivery_date"] < days[14]
    assert (p.loc[first14, "p10"] == p.loc[first14, "p10_model"]).all()  # warm-up: unchanged
    assert not (p.loc[~first14, "p90"] == p.loc[~first14, "p90_model"]).all()  # calibrated
    assert ((p["p10"] <= p["p50"]) & (p["p50"] <= p["p90"])).all()
