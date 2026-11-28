"""Data tests: prices schema, review-range flag and hourly up-sampling."""

from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from gridsense.ingestion.energy_charts import parse_price, upsample_hourly
from gridsense.timeutils import slots_for_local_day
from gridsense.validation.schemas import price_review_flags, validate_prices

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"


def week() -> pd.DataFrame:
    """Recorded 15-minute week, prepared as rows for the prices table."""
    body = json.loads((FIXTURES / "price_DE-LU_2026-11-20_2026-11-26.json").read_text())
    return upsample_hourly(parse_price(body))


def hourly_dst_day() -> pd.DataFrame:
    """Recorded hourly prices for the 23-hour day 2025-03-30."""
    body = json.loads((FIXTURES / "price_DE-LU_2025-03-30.json").read_text())
    return parse_price(body)


def test_valid_week_passes() -> None:
    """The recorded week passes the schema without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_prices(week())


def test_duplicate_slot_fails() -> None:
    """Two rows for the same slot and zone are rejected."""
    df = week()
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_prices(pd.concat([df, df.iloc[[0]]], ignore_index=True))


def test_off_grid_timestamp_fails() -> None:
    """Timestamps must start on a quarter hour."""
    df = week()
    df.loc[0, "ts_utc"] = df.loc[0, "ts_utc"] + pd.Timedelta(minutes=7)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_prices(df)


def test_bad_resolution_fails() -> None:
    """Only 15 or 60 minute products are allowed."""
    df = week()
    df.loc[0, "resolution_min"] = 30
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_prices(df)


def test_naive_timestamps_fail() -> None:
    """Timestamps must be UTC-aware."""
    df = week()
    df["ts_utc"] = df["ts_utc"].dt.tz_localize(None)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_prices(df)


def test_spike_is_flagged_not_dropped() -> None:
    """A price outside [-500, 4000] warns but is kept unchanged."""
    df = week()
    df.loc[3, "price_eur_mwh"] = 4500.0
    df.loc[4, "price_eur_mwh"] = -600.0
    with pytest.warns(UserWarning, match="price_outside_review_range"):
        out = validate_prices(df)
    assert len(out) == len(df)
    assert out.loc[3, "price_eur_mwh"] == 4500.0
    assert price_review_flags(out["price_eur_mwh"]).sum() == 2


def test_negative_price_within_range_ok() -> None:
    """Moderately negative prices are normal and not flagged."""
    df = week()
    df.loc[0, "price_eur_mwh"] = -250.0
    assert price_review_flags(df["price_eur_mwh"]).sum() == 0


def test_null_price_allowed() -> None:
    """null (not published yet) passes and is not forward-filled."""
    df = week()
    df.loc[0, "price_eur_mwh"] = float("nan")
    out = validate_prices(df)
    assert pd.isna(out.loc[0, "price_eur_mwh"])


def test_upsample_hourly_dst_day() -> None:
    """23 hourly prices become 92 quarter-hour slots with the same value and flags set."""
    hourly = hourly_dst_day()
    up = upsample_hourly(hourly)
    assert len(up) == 92
    assert list(up["ts_utc"].dt.to_pydatetime()) == slots_for_local_day(date(2025, 3, 30))
    assert up["is_upsampled"].all()
    assert (up["resolution_min"] == 60).all()
    # every hour is repeated 4 times with the identical price
    assert (
        up["price_eur_mwh"].to_numpy().reshape(-1, 4) == hourly["price_eur_mwh"].to_numpy()[:, None]
    ).all()
    validate_prices(up)


def test_quarter_hour_rows_untouched() -> None:
    """15-minute rows are not up-sampled."""
    df = week()
    assert len(df) == 672
    assert not df["is_upsampled"].any()


def test_unknown_resolution_rejected() -> None:
    """A 30-minute product cannot be up-sampled silently."""
    df = hourly_dst_day().assign(resolution_min=30)
    with pytest.raises(ValueError, match="unsupported"):
        upsample_hourly(df)
