"""Renewable-share target: availability of measured actuals and the provider benchmark."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.config import settings
from gridsense.evaluation.backtest import (
    actuals_with_availability,
    known_at,
    load_target,
    run_backtest,
)
from gridsense.models.baselines import day_index
from gridsense.models.provider import OTHER_RENEWABLES, ProviderBenchmark, renshare_proxy
from gridsense.timeutils import forecast_cutoff


def test_measured_actuals_are_public_after_the_lag() -> None:
    """At the cutoff (D-1 10:00 local) only D-1 slots up to ~06:45 local are known."""
    d = date(2026, 6, 16)
    idx = pd.DatetimeIndex(np.concatenate([day_index(d - timedelta(1)), day_index(d)]))
    data = actuals_with_availability(pd.Series(50.0, index=idx))
    lag = 15 + settings.ingestion.actual_generation_lag_minutes
    assert (data["available_at"] - data.index == pd.Timedelta(minutes=lag)).all()
    known = known_at(data, forecast_cutoff(d))
    last_known = known.index.max().tz_convert("Europe/Berlin")
    assert last_known.date() == d - timedelta(days=1) and last_known.hour == 6  # 10:00 - 3h15
    assert (known["delivery_date"] < d).all()


def test_proxy_by_hand() -> None:
    """(wind 20 + 5 + solar 10 + last week's other 4 + 0.5*2) / load 80 = 50 %."""
    ts = pd.date_range("2026-06-15", periods=2, freq="15min", tz="UTC")
    fc = pd.DataFrame(
        {"wind_onshore": 20.0, "wind_offshore": 5.0, "solar": 10.0, "load": 80.0}, index=ts
    )
    week_before = ts - pd.Timedelta(days=7)
    act = pd.DataFrame(dict.fromkeys(OTHER_RENEWABLES, 1.0), index=week_before)
    act["waste"] = 2.0  # counts half
    proxy = renshare_proxy(fc, act)
    assert proxy.to_numpy() == pytest.approx([50.0, 50.0])
    assert renshare_proxy(fc, act.iloc[:0]).isna().all()  # no last-week data -> unknown


def test_provider_benchmark_in_backtest() -> None:
    """The benchmark is a point forecast: MAE and skill, no interval metrics."""
    days = [date(2026, 6, 1) + timedelta(days=i) for i in range(20)]
    idx = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    actual = pd.Series(40.0 + (idx.day % 3), index=idx)
    data = actuals_with_availability(actual)
    bench = ProviderBenchmark(actual + 2.0)  # always 2 points too high
    result = run_backtest(bench, data, days[10:], retrain_every_days=7)
    assert result.summary["mae"] == pytest.approx(2.0)
    assert "coverage_p10_p90" not in result.summary
    assert len(bench.predict(data, days[-1])) == 96


def test_unknown_target_rejected() -> None:
    with pytest.raises(ValueError, match="unknown target"):
        load_target(None, "co2")  # type: ignore[arg-type]
