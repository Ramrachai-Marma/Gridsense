"""Provider benchmark for the renewable share (Step 4.6, decision #43).

Energy-Charts publishes its renewable-share forecast only for the current day, so there is no
history of it. Its definition can be rebuilt from stored data: renewable generation / load,
where renewable = wind + solar + biomass + hydro + geothermal + half of waste (checked against
the stored actual share: mean difference < 0.2 points). The benchmark uses the TSO day-ahead
forecasts for wind, solar and load (issued D-1 18:00 resp. 10:00 - i.e. partly AFTER our
10:00 cutoff, so it has more information than the GridSense model) and last week's same slot
for the renewables without a forecast.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.models.baselines import day_index
from gridsense.validation.schemas import TS_UNIT

OTHER_RENEWABLES = {
    "biomass": 1.0,
    "hydro_run_of_river": 1.0,
    "hydro_water_reservoir": 1.0,
    "geothermal": 1.0,
    "waste": 0.5,  # biogenic half of waste counts as renewable
}
FORECAST_TYPES = ["wind_onshore", "wind_offshore", "solar", "load"]


def renshare_proxy(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.Series:
    """Provider-style renewable share (%) per slot.

    ``forecasts``: wide frame (ts_utc index) with TSO day-ahead wind_onshore, wind_offshore,
    solar, load. ``actuals``: wide frame with the OTHER_RENEWABLES columns.
    """
    weights = pd.Series(OTHER_RENEWABLES)
    other = actuals[list(OTHER_RENEWABLES)].mul(weights).sum(axis=1, min_count=len(weights))
    shifted = pd.DatetimeIndex(other.index) + pd.Timedelta(days=7)
    other_last_week = pd.Series(other.to_numpy(), index=shifted)
    ren = (
        forecasts["wind_onshore"] + forecasts["wind_offshore"] + forecasts["solar"]
        + other_last_week.reindex(forecasts.index)
    )  # fmt: skip
    return (100 * ren / forecasts["load"]).rename("share_pct")


def load_renshare_proxy(engine: Engine) -> pd.Series:
    """Build the proxy from the stored back-filled day-ahead forecasts and actuals."""
    fc = pd.read_sql(
        text(
            "SELECT ts_utc, production_type, mw FROM generation_forecast "
            "WHERE source = 'energy_charts:day-ahead' AND production_type = ANY(:types) "
            "ORDER BY issue_time_utc"  # pivot 'last' = latest issue per slot
        ),
        engine,
        params={"types": FORECAST_TYPES},
    )
    act = pd.read_sql(
        text(
            "SELECT ts_utc, production_type, mw FROM generation_actual "
            "WHERE production_type = ANY(:types)"
        ),
        engine,
        params={"types": list(OTHER_RENEWABLES)},
    )
    wide_fc = fc.pivot_table(index="ts_utc", columns="production_type", values="mw", aggfunc="last")
    wide_act = act.pivot_table(index="ts_utc", columns="production_type", values="mw")
    # a type without any stored rows becomes an all-NaN column (proxy unknown there)
    wide_fc = wide_fc.reindex(columns=FORECAST_TYPES)
    wide_act = wide_act.reindex(columns=list(OTHER_RENEWABLES))
    for frame in (wide_fc, wide_act):
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True)).as_unit(TS_UNIT)
    return renshare_proxy(wide_fc, wide_act)


@dataclass
class ProviderBenchmark:
    """Backtest adapter: returns the provider proxy as p50 (no interval, nothing to fit)."""

    series: pd.Series
    name: str = "provider_renshare"

    def fit(self, history: pd.DataFrame, target_day: date) -> None:
        """Nothing to learn."""

    def predict(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """The proxy for every slot of ``target_day`` (NaN where a forecast is missing)."""
        slots = day_index(target_day)
        nan = float("nan")
        return pd.DataFrame(
            {"ts_utc": slots, "p10": nan, "p50": self.series.reindex(slots).to_numpy(),
             "p90": nan}
        )  # fmt: skip
