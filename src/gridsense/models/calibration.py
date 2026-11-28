"""Rolling conformal calibration of the P10-P90 interval (decision #41).

The quantile models are re-calibrated every day from their own recent out-of-sample errors:
for target day D, take the model's forecasts of the previous ``window_days`` delivery days
(all < D, whose actual prices were public at D's cutoff), and compute width-scaled scores

    s_lo = (actual - p10) / (p90 - p10),   s_hi = (actual - p90) / (p90 - p10)

Then p10 += quantile(s_lo, 0.1) * width and p90 += quantile(s_hi, 0.9) * width, so that about
10 % of the actuals fall below p10 and 10 % above p90 even when the price regime shifts. With
fewer than ``min_days`` of past forecasts the model output is kept. p50 is never changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from gridsense.config import settings

MIN_WIDTH = 1.0  # EUR/MWh; avoids dividing by a collapsed interval


@dataclass(frozen=True)
class RollingConformal:
    """Width-scaled split-conformal adjustment from the last ``window_days`` of forecasts."""

    window_days: int = field(default_factory=lambda: settings.model.calibration_window_days)
    min_days: int = field(default_factory=lambda: settings.model.calibration_min_days)

    def past_window(self, past: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """Past model forecasts with actuals, strictly before ``target_day`` and in the window."""
        start = target_day - timedelta(days=self.window_days)
        days = past["delivery_date"]
        rows = past.loc[(days < target_day) & (days >= start)]
        return rows.dropna(subset=["actual", "p10", "p90"])

    def factors(self, past: pd.DataFrame, target_day: date) -> tuple[float, float] | None:
        """(lower, upper) score quantiles, or None if there is not enough history."""
        rows = self.past_window(past, target_day)
        if rows["delivery_date"].nunique() < self.min_days:
            return None
        width = (rows["p90"] - rows["p10"]).clip(lower=MIN_WIDTH)
        lo = float(np.quantile((rows["actual"] - rows["p10"]) / width, 0.1))
        hi = float(np.quantile((rows["actual"] - rows["p90"]) / width, 0.9))
        return lo, hi

    def adjust(self, forecast: pd.DataFrame, past: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """Return ``forecast`` with calibrated p10/p90 (p50 unchanged, no crossing)."""
        f = self.factors(past, target_day)
        out = forecast.copy()
        if f is None:
            return out
        width = (out["p90"] - out["p10"]).clip(lower=MIN_WIDTH)
        out["p10"] = np.minimum(out["p10"] + f[0] * width, out["p50"])
        out["p90"] = np.maximum(out["p90"] + f[1] * width, out["p50"])
        return out
