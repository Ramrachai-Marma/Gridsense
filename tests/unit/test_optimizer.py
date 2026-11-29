"""Load-shifting optimizer on tiny hand-made price lists where the answer is obvious."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from gridsense.decision.optimizer import LoadRequest, OptimizerError, recommend
from gridsense.timeutils import local_tz

TZ = local_tz()
START = datetime(2026, 12, 1, 18, 0, tzinfo=TZ)  # winter: UTC+1


def prices(p50: list[float], spread: float | None = 10.0) -> pd.DataFrame:
    """Hourly-blocky prices from START: one value per slot."""
    idx = pd.date_range(pd.Timestamp(START).tz_convert("UTC"), periods=len(p50), freq="15min")
    df = pd.DataFrame({"p50": p50}, index=idx)
    if spread is not None:
        df["p10"] = df["p50"] - spread
        df["p90"] = df["p50"] + spread
    return df


def request(slots: int, **kw: object) -> LoadRequest:
    """A 1 kW load of ``energy`` kWh in a window of ``slots`` slots from START."""
    base: dict[str, object] = {
        "energy_kwh": 1.0,  # 1 kW for 1 h = 4 slots
        "power_kw": 1.0,
        "earliest_start": START,
        "latest_end": START + timedelta(minutes=15 * slots),
    }
    return LoadRequest(**{**base, **kw})


def test_cheapest_block_by_hand() -> None:
    # 12 slots: 100 x4, then a cheap hour 20 x4, then 60 x4 -> start at slot 4 (19:00)
    p = prices([100] * 4 + [20] * 4 + [60] * 4)
    rec = recommend(request(12), p)
    assert rec.recommended_start == START + timedelta(hours=1)
    assert rec.recommended_end == START + timedelta(hours=2)
    assert rec.n_slots == 4
    # 4 slots * 20 EUR/MWh * 0.25 kWh / 1000
    assert rec.expected_cost_eur == pytest.approx(0.02)
    assert rec.cost_if_start_now_eur == pytest.approx(0.10)
    assert rec.expected_saving_eur == pytest.approx(0.08)
    assert rec.expected_saving_pct == pytest.approx(80.0)
    assert rec.cost_range_p10_p90_eur == pytest.approx((0.01, 0.03))
    assert rec.recommended_start.utcoffset() == timedelta(hours=1)  # returned in local time


def test_window_straddling_two_cheap_slots() -> None:
    # the best 2-slot run is the pair 5,1 (sum 6) not the single cheapest slot 0 next to 9s
    p = prices([9, 0, 9, 9, 5, 1, 9, 9], spread=None)
    rec = recommend(request(8, energy_kwh=0.5), p)
    assert rec.recommended_start == START + timedelta(minutes=60)
    assert rec.cost_range_p10_p90_eur is None


def test_latest_end_is_respected() -> None:
    # cheapest hour lies at slots 8-11, but the window ends after slot 9 -> best that fits
    p = prices([50, 40, 30, 30, 30, 30, 60, 60, 1, 1, 1, 1])
    rec = recommend(request(10), p)
    assert rec.recommended_start == START + timedelta(minutes=30)
    assert rec.recommended_end <= START + timedelta(minutes=150)


def test_green_weight_moves_the_window() -> None:
    p = prices([10] * 4 + [30] * 4)
    share = pd.Series([20.0] * 4 + [90.0] * 4, index=p.index)
    cost_only = recommend(request(8, weight_cost=1.0), p, share)
    green_only = recommend(request(8, weight_cost=0.0), p, share)
    assert cost_only.recommended_start == START
    assert green_only.recommended_start == START + timedelta(hours=1)
    assert green_only.mean_renewable_share_pct == pytest.approx(90.0)


def test_p90_risk_mode_avoids_uncertain_cheap_hour() -> None:
    # hour 1 has the lower p50 but a huge upside risk; hour 2 is slightly dearer but safe
    p = prices([20] * 4 + [25] * 4, spread=None)
    p["p10"] = p["p50"] - 5
    p["p90"] = [200.0] * 4 + [30.0] * 4
    assert recommend(request(8, risk_mode="p50"), p).recommended_start == START
    risky = recommend(request(8, risk_mode="p90"), p)
    assert risky.recommended_start == START + timedelta(hours=1)
    assert risky.expected_cost_eur == pytest.approx(4 * 30 * 0.25 / 1000)


def test_duration_rounds_up_and_ties_pick_earliest() -> None:
    p = prices([10] * 8)
    rec = recommend(request(8, energy_kwh=1.1), p)  # 4.4 slots -> 5
    assert rec.n_slots == 5 and rec.recommended_start == START
    assert rec.expected_saving_eur == 0.0
    ev = LoadRequest(energy_kwh=44, power_kw=11, earliest_start=START,
                     latest_end=START + timedelta(hours=13))  # fmt: skip
    assert ev.n_slots == 16  # spec reference load: 4 h


def test_earliest_start_between_slots_rounds_up() -> None:
    p = prices([10, 1, 1, 1, 1, 50, 50, 50])
    req = request(8, earliest_start=START + timedelta(minutes=5))
    rec = recommend(req, p)
    assert rec.recommended_start == START + timedelta(minutes=15)


def test_negative_prices_are_handled() -> None:
    p = prices([10, 10, -50, -50, 10, 10], spread=None)
    rec = recommend(request(6, energy_kwh=0.5), p)
    assert rec.recommended_start == START + timedelta(minutes=30)
    assert rec.expected_cost_eur < 0 < rec.expected_saving_eur


def test_no_window_fits_is_422() -> None:
    p = prices([10] * 8)
    with pytest.raises(OptimizerError, match="no start fits") as err:
        recommend(request(3), p)  # 4 slots needed, 3 available
    assert err.value.status_code == 422


def test_window_beyond_forecast_is_422_with_latest_slot() -> None:
    p = prices([10] * 8)
    with pytest.raises(OptimizerError, match="latest available slot starts 2026-12-01T19:45"):
        recommend(request(12), p)


def test_green_weight_without_share_is_422() -> None:
    with pytest.raises(OptimizerError, match="renewable-share"):
        recommend(request(8, weight_cost=0.5), prices([10] * 8))
    share = pd.Series(np.nan, index=prices([10] * 8).index)
    with pytest.raises(OptimizerError, match="renewable-share"):
        recommend(request(8, weight_cost=0.5), prices([10] * 8), share)


def test_missing_risk_column_is_422() -> None:
    with pytest.raises(OptimizerError, match="p90"):
        recommend(request(8, risk_mode="p90"), prices([10] * 8, spread=None))


@pytest.mark.parametrize(
    "bad",
    [
        {"energy_kwh": 0},
        {"power_kw": -1},
        {"weight_cost": 1.5},
        {"risk_mode": "p99"},
        {"contiguous": False},
        {"earliest_start": datetime(2026, 12, 1, 18)},  # naive
        {"latest_end": START},  # not after start
    ],
)
def test_invalid_requests_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        request(8, **bad)
