"""pandera schemas for the clean tables (spec Sections 6.4 and 8).

Hard checks raise :class:`pandera.errors.SchemaError` (wrong types, duplicate slots, slots not
on the 15-minute grid). Prices outside the review range are valid market outcomes, so they
only raise a warning (``price_outside_review_range``) and are kept - never dropped or clipped.
"""

from __future__ import annotations

import logging
from typing import Final, Literal

import pandas as pd
import pandera.pandas as pa

from gridsense.config import settings

log = logging.getLogger(__name__)

# All timestamps are tz-aware UTC with microsecond precision (pandas 3 default).
TS_UNIT: Final[Literal["us"]] = "us"


def _on_15_min_grid(ts: pd.Series) -> pd.Series:
    """True where the timestamp is a whole quarter hour."""
    on_grid: pd.Series = (ts.dt.minute % 15 == 0) & (ts.dt.second == 0) & (ts.dt.microsecond == 0)
    return on_grid


def price_review_flags(prices: pd.Series) -> pd.Series:
    """True for prices outside the configured review range (spikes to check, not errors)."""
    low = settings.validation.price_review_min
    high = settings.validation.price_review_max
    return prices.notna() & ~prices.between(low, high)


def prices_schema() -> pa.DataFrameSchema:
    """Schema of rows written to the ``prices`` table."""
    low = settings.validation.price_review_min
    high = settings.validation.price_review_max
    return pa.DataFrameSchema(
        {
            "ts_utc": pa.Column(
                pd.DatetimeTZDtype(unit=TS_UNIT, tz="UTC"),
                checks=pa.Check(_on_15_min_grid, error="ts_utc not on the 15-minute grid"),
                nullable=False,
            ),
            "bzn": pa.Column(str, nullable=False),
            "price_eur_mwh": pa.Column(
                float,
                nullable=True,  # null = not published yet; never forward-filled
                checks=pa.Check(
                    lambda s: s.isna() | s.between(low, high),
                    error="price_outside_review_range",
                    raise_warning=True,
                ),
            ),
            "resolution_min": pa.Column(int, pa.Check.isin([15, 60])),
            "is_upsampled": pa.Column(bool),
            "source": pa.Column(str, nullable=False),
        },
        unique=["ts_utc", "bzn"],
        strict=True,
        coerce=False,
        name="prices",
    )


def validate_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Validate price rows; log how many are flagged for review. Returns ``df`` unchanged."""
    validated = prices_schema().validate(df, lazy=True)
    flagged = int(price_review_flags(df["price_eur_mwh"]).sum())
    if flagged:
        log.warning("%d price(s) outside the review range - kept, please review", flagged)
    return validated


def _issue_before_valid(df: pd.DataFrame) -> pd.Series:
    """A forecast must be issued before the slot it forecasts (NULL issue = actual)."""
    ok: pd.Series = df["issue_time_utc"].isna() | (df["issue_time_utc"] < df["ts_utc"])
    return ok


def drop_past_slots(df: pd.DataFrame) -> pd.DataFrame:
    """Remove forecast rows for slots that had already started at issue time.

    Live snapshots return the whole current day, including slots before the fetch; those are
    nowcasts/observations, not forecasts, and are not stored.
    """
    return df.loc[_issue_before_valid(df)].reset_index(drop=True)


ISSUE_BEFORE_VALID = pa.Check(_issue_before_valid, error="issue_time_utc must precede ts_utc")


def _utc_ts(nullable: bool = False) -> pa.Column:
    """Column of tz-aware UTC timestamps."""
    return pa.Column(pd.DatetimeTZDtype(unit=TS_UNIT, tz="UTC"), nullable=nullable)


def generation_actual_schema() -> pa.DataFrameSchema:
    """Schema of rows for ``generation_actual``."""
    return pa.DataFrameSchema(
        {
            "ts_utc": _utc_ts(),
            "production_type": pa.Column(str),
            "mw": pa.Column(float, nullable=True),
            "source": pa.Column(str),
        },
        unique=["ts_utc", "production_type"],
        strict=True,
        name="generation_actual",
    )


def generation_forecast_schema() -> pa.DataFrameSchema:
    """Schema of rows for ``generation_forecast``; every row needs an issue time."""
    return pa.DataFrameSchema(
        {
            "issue_time_utc": _utc_ts(),
            "ts_utc": _utc_ts(),
            "production_type": pa.Column(str),
            "mw": pa.Column(float, nullable=False),
            "source": pa.Column(str),
        },
        checks=ISSUE_BEFORE_VALID,
        unique=["issue_time_utc", "ts_utc", "production_type"],
        strict=True,
        name="generation_forecast",
    )


def weather_forecast_schema() -> pa.DataFrameSchema:
    """Schema of rows for ``weather_forecast``; issue time must precede the valid time."""
    return pa.DataFrameSchema(
        {
            "issue_time_utc": _utc_ts(),
            "ts_utc": _utc_ts(),
            "location": pa.Column(str),
            "variable": pa.Column(str),
            "value": pa.Column(float, nullable=False),
        },
        checks=ISSUE_BEFORE_VALID,
        unique=["issue_time_utc", "ts_utc", "location", "variable"],
        strict=True,
        name="weather_forecast",
    )


def _issue_time_matches_kind(df: pd.DataFrame) -> pd.Series:
    """issue_time_utc is NULL exactly for actual rows."""
    ok: pd.Series = df["issue_time_utc"].isna() == (df["kind"] == "actual")
    return ok


def renewable_share_schema() -> pa.DataFrameSchema:
    """Schema of rows for ``renewable_share``."""
    return pa.DataFrameSchema(
        {
            "ts_utc": _utc_ts(),
            "kind": pa.Column(str, pa.Check.isin(["actual", "provider_forecast"])),
            "issue_time_utc": _utc_ts(nullable=True),
            "share_pct": pa.Column(
                float,
                nullable=True,
                # Can exceed 100 %: renewables may produce more than the load (exports).
                checks=pa.Check(lambda s: s.isna() | (s >= 0), error="share_negative"),
            ),
        },
        checks=[
            pa.Check(
                _issue_time_matches_kind,
                error="issue_time_utc must be NULL exactly for kind='actual'",
            ),
            ISSUE_BEFORE_VALID,
        ],
        unique=["ts_utc", "kind", "issue_time_utc"],
        strict=True,
        name="renewable_share",
    )
