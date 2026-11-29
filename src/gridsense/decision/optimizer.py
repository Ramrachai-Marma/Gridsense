"""Load-shifting optimizer: best start time for a flexible load (spec Section 13).

v1 handles contiguous loads. Every 15-minute slot from ``earliest_start`` on is a candidate start
as long as the whole run ends by ``latest_end``. Each candidate gets an expected cost (from the
P50 or P90 price, depending on ``risk_mode``) and a greenness (mean renewable share). The two
are min-max normalised over the candidates and weighted by ``weight_cost``; the lowest score
wins. If no candidate fits, or forecasts are missing, :class:`OptimizerError` carries HTTP 422.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from gridsense.timeutils import local_tz

SLOT = timedelta(minutes=15)
SLOTS_PER_HOUR = 4


class OptimizerError(ValueError):
    """The request cannot be answered with the available forecast (maps to HTTP 422)."""

    status_code = 422


class LoadRequest(BaseModel):
    """A flexible load to place (spec Section 13 / ``POST /api/v1/recommend``)."""

    energy_kwh: float = Field(gt=0)
    power_kw: float = Field(gt=0)
    earliest_start: datetime
    latest_end: datetime
    contiguous: bool = True
    weight_cost: float = Field(default=1.0, ge=0.0, le=1.0)
    risk_mode: Literal["p50", "p90"] = "p50"

    @field_validator("earliest_start", "latest_end")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime must include a UTC offset, e.g. 2026-12-01T18:00:00+01:00")
        return value

    @field_validator("contiguous")
    @classmethod
    def _contiguous_only(cls, value: bool) -> bool:
        if not value:
            raise ValueError("only contiguous loads are supported in v1")
        return value

    @model_validator(mode="after")
    def _ordered(self) -> LoadRequest:
        if self.latest_end <= self.earliest_start:
            raise ValueError("latest_end must be after earliest_start")
        return self

    @property
    def n_slots(self) -> int:
        """Duration in 15-minute slots, ``ceil(energy / power * 4)``."""
        # round first so 44 / 11 * 4 = 16.000000001 does not become 17 slots
        return math.ceil(round(self.energy_kwh / self.power_kw * SLOTS_PER_HOUR, 9))


class Recommendation(BaseModel):
    """Chosen window and its economics (EUR, renewable share in %)."""

    recommended_start: datetime
    recommended_end: datetime
    n_slots: int
    expected_cost_eur: float
    cost_if_start_now_eur: float
    expected_saving_eur: float
    expected_saving_pct: float | None
    cost_range_p10_p90_eur: tuple[float, float] | None
    mean_renewable_share_pct: float | None
    risk_mode: str
    weight_cost: float


def _ceil_to_slot(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.ceil("15min")


def _window_sums(values: np.ndarray, n: int) -> np.ndarray:
    """Sum over every run of ``n`` consecutive values (NaN propagates)."""
    windows = np.lib.stride_tricks.sliding_window_view(values, n)
    return np.asarray(windows.sum(axis=1), dtype=float)


def _norm(values: np.ndarray) -> np.ndarray:
    """Min-max normalise; all-equal candidates score 0."""
    span = float(values.max() - values.min())
    if span == 0.0:
        return np.zeros(len(values))
    return np.asarray((values - values.min()) / span, dtype=float)


def candidate_slots(request: LoadRequest) -> pd.DatetimeIndex:
    """Every slot the load would occupy for some candidate start (UTC)."""
    first = _ceil_to_slot(pd.Timestamp(request.earliest_start).tz_convert("UTC"))
    end = pd.Timestamp(request.latest_end).tz_convert("UTC")
    if end - first < SLOT:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(first, end - SLOT, freq="15min")


def recommend(
    request: LoadRequest,
    prices: pd.DataFrame,
    renewable_share: pd.Series | None = None,
    latest_available: pd.Timestamp | None = None,
) -> Recommendation:
    """Best start for ``request``.

    ``prices``: index = slot start (UTC), columns ``p50`` and optionally ``p10``/``p90``
    (EUR/MWh). ``renewable_share``: slot -> share in % (needed unless ``weight_cost == 1``).
    ``latest_available``: last slot with a forecast anywhere (for the error message), if the
    caller passes only the window.
    """
    n = request.n_slots
    slots = candidate_slots(request)
    if len(slots) < n:
        hours = n / SLOTS_PER_HOUR
        raise OptimizerError(
            f"no start fits: the load needs {n} slots ({hours:g} h) but only {len(slots)} "
            f"slots lie between earliest_start and latest_end"
        )
    quantile = request.risk_mode
    if quantile not in prices.columns:
        raise OptimizerError(f"risk_mode {quantile!r} needs a {quantile} price forecast")
    window = prices.reindex(slots)
    missing = window[quantile].isna()
    if missing.any():
        known = prices.index[prices[quantile].notna()]
        candidates = [t for t in (known.max() if len(known) else None, latest_available) if t]
        latest = (
            max(pd.Timestamp(t) for t in candidates).tz_convert(local_tz()).isoformat()
            if candidates
            else "none (no forecast stored yet)"
        )
        raise OptimizerError(
            f"no price forecast for {int(missing.sum())} slot(s) of the window, first "
            f"{slots[missing.to_numpy()][0].tz_convert(local_tz()).isoformat()}; "
            f"latest available slot starts {latest}"
        )

    kwh_per_slot = request.power_kw / SLOTS_PER_HOUR

    def cost(column: str) -> np.ndarray:  # EUR per candidate: EUR/MWh * kWh / 1000
        return _window_sums(window[column].to_numpy(dtype=float), n) * kwh_per_slot / 1000

    costs = cost(quantile)
    green: np.ndarray | None = None
    if renewable_share is not None:
        share = renewable_share.reindex(slots).to_numpy(dtype=float)
        if not np.isnan(share).any():
            green = _window_sums(share, n) / n
    if green is None and request.weight_cost < 1.0:
        raise OptimizerError("renewable-share forecast missing for the window (weight_cost < 1)")

    score = request.weight_cost * _norm(costs)
    if green is not None and request.weight_cost < 1.0:
        score = score + (1 - request.weight_cost) * _norm(1 - green / 100)
    best = int(np.argmin(score))  # ties -> earliest start

    expected = float(costs[best])
    now = float(costs[0])
    saving = now - expected
    cost_range = None
    if {"p10", "p90"} <= set(window.columns) and window[["p10", "p90"]].notna().all().all():
        cost_range = (float(cost("p10")[best]), float(cost("p90")[best]))
    tz = local_tz()
    return Recommendation(
        recommended_start=slots[best].tz_convert(tz).to_pydatetime(),
        recommended_end=(slots[best] + n * SLOT).tz_convert(tz).to_pydatetime(),
        n_slots=n,
        expected_cost_eur=expected,
        cost_if_start_now_eur=now,
        expected_saving_eur=saving,
        expected_saving_pct=100 * saving / abs(now) if now != 0 else None,
        cost_range_p10_p90_eur=cost_range,
        mean_renewable_share_pct=float(green[best]) if green is not None else None,
        risk_mode=quantile,
        weight_cost=request.weight_cost,
    )
