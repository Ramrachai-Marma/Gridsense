"""Rolling conformal calibration: hand-checked factors, no future data, no crossing."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridsense.models.calibration import RollingConformal

D = date(2026, 6, 30)


def past_days(n: int, actual_offset: float, start: date = D) -> pd.DataFrame:
    """n past days, 10 slots each, interval [0, 10]; actual = offset + 0..9 (width 10)."""
    rows = []
    for k in range(1, n + 1):
        for i in range(10):
            rows.append({"delivery_date": start - timedelta(days=k), "actual": actual_offset + i,
                         "p10": 0.0, "p90": 10.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_factors_by_hand() -> None:
    """Actuals 5..14 vs [0, 10] (width 10): s_lo = 0.5..1.4 -> q10 = 0.59; s_hi = -0.5..0.4."""
    lo, hi = RollingConformal(window_days=56, min_days=14).factors(past_days(20, 5.0), D)  # type: ignore[misc]
    assert lo == pytest.approx(np.quantile(np.arange(5, 15) / 10, 0.1))
    assert hi == pytest.approx(np.quantile((np.arange(5, 15) - 10) / 10, 0.9))


def test_adjust_shifts_interval_and_keeps_p50() -> None:
    """Actuals sit high -> the interval moves up; p50 untouched; never crosses p50."""
    cal = RollingConformal(window_days=56, min_days=14)
    fc = pd.DataFrame({"p10": [0.0], "p50": [5.0], "p90": [10.0]})
    out = cal.adjust(fc, past_days(20, 5.0), D)
    assert out["p50"].iloc[0] == 5.0
    assert out["p10"].iloc[0] == pytest.approx(min(0 + 10 * 0.59, 5.0))
    assert out["p90"].iloc[0] > 10.0
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()


def test_not_enough_history_keeps_model_output() -> None:
    cal = RollingConformal(window_days=56, min_days=14)
    fc = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0]})
    pd.testing.assert_frame_equal(cal.adjust(fc, past_days(13, 5.0), D), fc)


def test_only_past_days_inside_the_window_are_used() -> None:
    """Rows of D itself, later days and days older than the window are ignored."""
    cal = RollingConformal(window_days=28, min_days=14)
    past = past_days(20, 5.0)
    future = past_days(5, 1e6, start=D + timedelta(days=6))  # D+1 .. D+5 with absurd actuals
    same_day = pd.DataFrame({"delivery_date": [D], "actual": [1e6], "p10": [0.0], "p90": [10.0]})
    old = past_days(10, -1e6, start=D - timedelta(days=28))  # D-29 .. D-38
    noisy = pd.concat([past, future, same_day, old])
    assert cal.factors(noisy, D) == cal.factors(past, D)
    window = cal.past_window(noisy, D)
    assert window["delivery_date"].max() < D
    assert window["delivery_date"].min() >= D - timedelta(days=28)
