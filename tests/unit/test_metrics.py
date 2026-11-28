"""Every metric checked against a small example calculated by hand (spec Section 12.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gridsense.evaluation.metrics import (
    aggregate,
    cheapest_slots,
    coverage,
    evaluate_day,
    mae,
    pinball,
    rmse,
    skill,
    top_k_hit_rate,
)

Y = [1.0, 2.0, 3.0, 4.0]
P = [2.0, 2.0, 5.0, 0.0]  # errors y - p = -1, 0, -2, 4


def test_mae_by_hand() -> None:
    """|-1| + |0| + |-2| + |4| = 7; 7 / 4 = 1.75."""
    assert mae(Y, P) == pytest.approx(1.75)


def test_rmse_by_hand() -> None:
    """(1 + 0 + 4 + 16) / 4 = 5.25; sqrt(5.25) = 2.2913."""
    assert rmse(Y, P) == pytest.approx(math.sqrt(5.25))
    assert rmse(Y, P) >= mae(Y, P)  # always


def test_pinball_by_hand() -> None:
    """y = [10, 20], q = [12, 15] -> y - q = [-2, 5].

    alpha 0.9: max(-1.8, 0.2) = 0.2 and max(4.5, -0.5) = 4.5 -> mean 2.35
    alpha 0.1: max(-0.2, 1.8) = 1.8 and max(0.5, -4.5) = 0.5 -> mean 1.15
    alpha 0.5: half the MAE: 0.5 * (2 + 5) / 2 = 1.75
    """
    y, q = [10.0, 20.0], [12.0, 15.0]
    assert pinball(y, q, 0.9) == pytest.approx(2.35)
    assert pinball(y, q, 0.1) == pytest.approx(1.15)
    assert pinball(y, q, 0.5) == pytest.approx(0.5 * mae(y, q))
    with pytest.raises(ValueError):
        pinball(y, q, 1.0)


def test_coverage_by_hand() -> None:
    """1 in [0,2] yes; 5 in [0,4] no; 10 in [0,10] yes (closed); 3 in [3,4] yes -> 3/4."""
    assert coverage([1, 5, 10, 3], [0, 0, 0, 3], [2, 4, 10, 4]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        coverage([1], [2], [1])


def test_top_k_hit_rate_by_hand() -> None:
    """True 2 cheapest = positions {1, 3}."""
    actual = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert cheapest_slots(actual, 2) == {1, 3}
    assert top_k_hit_rate(actual, [1, 5, 2, 3, 4], k=2) == 0.0  # forecast picks {0, 2}
    assert top_k_hit_rate(actual, [9, 1, 8, 7, 2], k=2) == 0.5  # forecast picks {1, 4}
    assert top_k_hit_rate(actual, actual, k=2) == 1.0
    assert cheapest_slots([1.0, 1.0, 1.0], 1) == {0}  # ties: earlier slot wins
    with pytest.raises(ValueError):
        cheapest_slots(actual, 6)


def test_skill_by_hand() -> None:
    """1 - 8 / 10 = 0.2; worse than the baseline is negative."""
    assert skill(8.0, 10.0) == pytest.approx(0.2)
    assert skill(12.0, 10.0) == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        skill(1.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [([1.0, np.nan], [1.0, 2.0]), ([1.0, 2.0], [1.0]), ([], [])],
    ids=["nan", "length", "empty"],
)
def test_invalid_input_rejected(bad: tuple[list[float], list[float]]) -> None:
    """NaN, mismatched lengths and empty inputs fail loudly."""
    with pytest.raises(ValueError):
        mae(*bad)


def test_evaluate_day_and_aggregate() -> None:
    """Day 1 errors [2, 2], day 2 error [5]: pooled MAE 9/3 = 3, RMSE sqrt(33/3) = sqrt(11)."""
    d1 = evaluate_day([10, 10], [7, 7], [8, 8], [12, 12], baseline_p50=[6, 6], k=1)
    d2 = evaluate_day([20], [10], [15], [30], baseline_p50=[10], k=1)
    assert d1["mae"] == 2 and d1["coverage_p10_p90"] == 1.0 and d1["n_slots"] == 2
    assert d2["coverage_p10_p90"] == 1.0 and d2["baseline_mae"] == 10
    agg = aggregate([d1, d2])
    assert agg["mae"] == pytest.approx(3.0)
    assert agg["rmse"] == pytest.approx(math.sqrt(11))
    assert agg["baseline_mae"] == pytest.approx((4 * 2 + 10) / 3)  # 6
    assert agg["skill"] == pytest.approx(1 - 3 / 6)
    assert agg["n_days"] == 2 and agg["n_slots"] == 3
    no_baseline = evaluate_day([1.0], [0.0], [1.0], [2.0], k=1)
    assert "skill" not in aggregate([no_baseline])
    with pytest.raises(ValueError):
        aggregate([])
