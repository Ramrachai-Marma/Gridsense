"""Forecast metrics (spec Section 12.2): MAE, RMSE, pinball loss, coverage, top-k hit rate, skill.

All functions take aligned 1-D arrays (one value per 15-minute slot) and refuse NaN, so a
missing actual can never silently shrink the sample. MAPE is deliberately absent: prices
cross zero, which makes percentage errors meaningless.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike
TOP_K = 16  # 16 slots = 4 hours (spec 12.2)


def _arrays(*values: ArrayLike) -> list[npt.NDArray[np.float64]]:
    """Convert to float arrays of equal, non-zero length without NaN."""
    arrays = [np.asarray(v, dtype=float).ravel() for v in values]
    n = len(arrays[0])
    if n == 0:
        raise ValueError("empty input")
    if any(len(a) != n for a in arrays):
        raise ValueError(f"length mismatch: {[len(a) for a in arrays]}")
    if any(np.isnan(a).any() for a in arrays):
        raise ValueError("NaN in input; drop or fix missing slots first")
    return arrays


def mae(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Mean absolute error: mean(|y - y_hat|)."""
    y, p = _arrays(actual, predicted)
    return float(np.mean(np.abs(y - p)))


def rmse(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Root mean squared error: sqrt(mean((y - y_hat)^2))."""
    y, p = _arrays(actual, predicted)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def pinball(actual: ArrayLike, predicted_quantile: ArrayLike, alpha: float) -> float:
    """Mean pinball loss: mean(max(alpha * (y - q), (alpha - 1) * (y - q)))."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y, q = _arrays(actual, predicted_quantile)
    diff = y - q
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Share of actuals inside the closed interval [lower, upper] (target 0.80 for P10-P90)."""
    y, lo, hi = _arrays(actual, lower, upper)
    if (lo > hi).any():
        raise ValueError("lower bound above upper bound")
    return float(np.mean((y >= lo) & (y <= hi)))


def cheapest_slots(values: ArrayLike, k: int = TOP_K) -> set[int]:
    """Positions of the ``k`` lowest values; ties go to the earlier slot (stable sort)."""
    (v,) = _arrays(values)
    if not 0 < k <= len(v):
        raise ValueError(f"k must be in 1..{len(v)}, got {k}")
    return {int(i) for i in np.argsort(v, kind="stable")[:k]}


def top_k_hit_rate(actual: ArrayLike, predicted: ArrayLike, k: int = TOP_K) -> float:
    """Share of the true ``k`` cheapest slots that the forecast also ranks among its ``k`` cheapest.

    Meant for one delivery day at a time (the decision is made per day).
    """
    _arrays(actual, predicted)  # same length, no NaN
    return len(cheapest_slots(actual, k) & cheapest_slots(predicted, k)) / k


def skill(model_mae: float, baseline_mae: float) -> float:
    """Skill vs. baseline: 1 - MAE_model / MAE_baseline (> 0 means better than the baseline)."""
    if baseline_mae <= 0:
        raise ValueError("baseline MAE must be positive")
    return 1.0 - model_mae / baseline_mae


def evaluate_day(
    actual: ArrayLike,
    p10: ArrayLike | None,
    p50: ArrayLike,
    p90: ArrayLike | None,
    baseline_p50: ArrayLike | None = None,
    k: int = TOP_K,
) -> dict[str, Any]:
    """All Section 12.2 metrics for one delivery day (columns of ``evaluation_daily``).

    ``p10``/``p90`` may be None for a point-only model; interval metrics are then None.
    """
    y, q50 = _arrays(actual, p50)
    row: dict[str, Any] = {
        "mae": mae(y, q50),
        "rmse": rmse(y, q50),
        "pinball_p10": None,
        "pinball_p50": pinball(y, q50, 0.5),
        "pinball_p90": None,
        "coverage_p10_p90": None,
        "top_k_hit_rate": top_k_hit_rate(y, q50, k),
        "n_slots": len(y),
        "baseline_mae": None,
    }
    if p10 is not None and p90 is not None:
        _, q10, q90 = _arrays(y, p10, p90)
        row["pinball_p10"] = pinball(y, q10, 0.1)
        row["pinball_p90"] = pinball(y, q90, 0.9)
        row["coverage_p10_p90"] = coverage(y, q10, q90)
    if baseline_p50 is not None:
        row["baseline_mae"] = mae(y, baseline_p50)
    return row


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Slot-weighted aggregate of daily metric rows (RMSE recombined from daily MSE).

    A metric missing (None) on any day is left out of the aggregate.
    """
    if not rows:
        raise ValueError("no daily rows")
    n = np.array([r["n_slots"] for r in rows], dtype=float)
    w = n / n.sum()

    def present(key: str) -> bool:
        return all(r.get(key) is not None for r in rows)

    def wmean(key: str) -> float:
        return float(np.sum(w * np.array([r[key] for r in rows], dtype=float)))

    out = {
        "mae": wmean("mae"),
        "rmse": float(np.sqrt(np.sum(w * np.array([r["rmse"] ** 2 for r in rows])))),
        "pinball_p50": wmean("pinball_p50"),
        "top_k_hit_rate": float(np.mean([r["top_k_hit_rate"] for r in rows])),  # per day
        "n_days": float(len(rows)),
        "n_slots": float(n.sum()),
    }
    for key in ["pinball_p10", "pinball_p90", "coverage_p10_p90"]:
        if present(key):
            out[key] = wmean(key)
    if present("baseline_mae"):
        out["baseline_mae"] = wmean("baseline_mae")
        out["skill"] = skill(out["mae"], out["baseline_mae"])
    return out
