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
