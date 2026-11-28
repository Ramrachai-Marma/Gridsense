"""Parser tests for generation, provider forecasts and renewable share (recorded fixtures)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.errors
import pytest

from gridsense.ingestion.energy_charts import (
    EnvelopeError,
    backfill_issue_time,
    parse_power_forecast,
    parse_public_power,
    parse_ren_share_forecast_v1,
)
from gridsense.timeutils import forecast_cutoff, local_day_of
from gridsense.validation.schemas import (
    drop_past_slots,
    generation_actual_schema,
    generation_forecast_schema,
    renewable_share_schema,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "energy_charts"
WEEK = "2026-11-20_2026-11-26"


def load(name: str) -> Any:
    """Recorded response body."""
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ public_power
def test_public_power_generation_rows() -> None:
    """Every MW series of every slot becomes one generation_actual row."""
    gen, _ = parse_public_power(load(f"public_power_de_{WEEK}.json"))
    types = set(gen["production_type"])
    assert {"wind_onshore", "wind_offshore", "solar", "load"} <= types
    assert not types & {"renewable_share_of_load", "renewable_share_of_generation"}
    assert len(gen) == 672 * len(types)
    generation_actual_schema().validate(gen)
    first = gen[(gen.ts_utc == datetime(2026, 11, 19, 23, tzinfo=UTC))]
    assert first.set_index("production_type").loc["wind_onshore", "mw"] == pytest.approx(18357.3)


def test_public_power_actual_share() -> None:
    """The renewable share of load becomes kind='actual' rows with no issue time."""
    _, share = parse_public_power(load(f"public_power_de_{WEEK}.json"))
    assert len(share) == 672
    assert (share["kind"] == "actual").all()
    assert share["issue_time_utc"].isna().all()
    assert share["share_pct"].iloc[0] == pytest.approx(50.0)
    renewable_share_schema().validate(share)


# ------------------------------------------------------------------ provider forecasts
def test_backfilled_wind_forecast_issue_time() -> None:
    """Back-filled wind forecasts are stamped D-1 18:00 local (after the 10:00 cutoff)."""
    df = parse_power_forecast(load(f"public_power_forecast_wind_onshore_day-ahead_{WEEK}.json"))
    assert len(df) == 672
    assert (df["production_type"] == "wind_onshore").all()
    assert (df["source"] == "energy_charts:day-ahead").all()
    generation_forecast_schema().validate(df)
    first = df.iloc[0]
    assert first["ts_utc"] == datetime(2026, 11, 19, 23, tzinfo=UTC)  # 2026-11-20 00:00 CET
    assert first["issue_time_utc"] == datetime(2026, 11, 19, 17, tzinfo=UTC)  # 18:00 CET D-1
    # one issue time per local delivery day
    days = df["ts_utc"].map(lambda t: local_day_of(t.to_pydatetime()))
    assert df.groupby(days)["issue_time_utc"].nunique().eq(1).all()


def test_backfilled_issue_times_vs_cutoff() -> None:
    """Wind/solar day-ahead history is NOT available at the cutoff, load is (leakage rule)."""
    wind = parse_power_forecast(load(f"public_power_forecast_wind_onshore_day-ahead_{WEEK}.json"))
    load_fc = parse_power_forecast(load(f"public_power_forecast_load_day-ahead_{WEEK}.json"))
    for df, available in [(wind, False), (load_fc, True)]:
        for ts, issue in zip(df["ts_utc"], df["issue_time_utc"], strict=True):
            cutoff = forecast_cutoff(local_day_of(ts.to_pydatetime()))
            assert (issue <= cutoff) is available
            assert issue < ts  # always issued before the target slot


def test_backfill_issue_time_on_dst_day() -> None:
    """On 2026-03-29 (23 h day) the issue time is 2026-03-28 18:00 CET = 17:00 UTC."""
    ts = pd.Series(pd.to_datetime(["2026-03-28T23:00Z", "2026-03-29T21:45Z"], utc=True))
    issue = backfill_issue_time(ts.dt.as_unit("us"), "solar")
    assert list(issue) == [pd.Timestamp("2026-03-28T17:00Z")] * 2


def test_live_forecast_uses_fetch_time() -> None:
    """Live snapshots use the real fetch time as issue time."""
    fetched = datetime(2026, 11, 19, 8, 30, tzinfo=UTC)
    df = parse_power_forecast(
        load(f"public_power_forecast_load_day-ahead_{WEEK}.json"), issue_time_utc=fetched
    )
    assert (df["issue_time_utc"] == fetched).all()
    generation_forecast_schema().validate(df)


def test_null_forecast_values_are_dropped() -> None:
    """A forecast that is not published yet (all null) gives no rows."""
    df = parse_power_forecast(
        load("public_power_forecast_solar_current_2026-11-28_nulls.json"),
        issue_time_utc=datetime(2026, 11, 28, 0, 17, tzinfo=UTC),
    )
    assert df.empty


def test_forecast_bad_envelope() -> None:
    """A non-v2 body fails loudly."""
    with pytest.raises(EnvelopeError):
        parse_power_forecast({"foo": 1})


# ------------------------------------------------------------------ renewable share forecast
def test_ren_share_forecast_v1() -> None:
    """The v1 columnar forecast becomes provider_forecast rows with the fetch time."""
    fetched = datetime(2026, 11, 28, 0, 18, tzinfo=UTC)
    df = parse_ren_share_forecast_v1(load("ren_share_forecast_v1_de_2026-11-28.json"), fetched)
    assert len(df) == 96
    assert (df["kind"] == "provider_forecast").all()
    assert (df["issue_time_utc"] == fetched).all()
    assert df["ts_utc"].iloc[0] == datetime(2026, 11, 27, 23, tzinfo=UTC)
    assert df["share_pct"].iloc[0] == pytest.approx(44.5)
    # A fetch shortly after local midnight: the 6 slots up to 00:15 UTC are already past.
    kept = drop_past_slots(df)
    assert len(kept) == 90 and (kept["ts_utc"] > fetched).all()
    renewable_share_schema().validate(kept)
    assert df["ts_utc"].map(lambda t: local_day_of(t.to_pydatetime())).eq(date(2026, 11, 28)).all()


def test_ren_share_v1_bad_body() -> None:
    """A body without the v1 arrays is rejected."""
    with pytest.raises(EnvelopeError):
        parse_ren_share_forecast_v1({"data": []}, datetime(2026, 1, 1, tzinfo=UTC))


def test_actual_share_with_issue_time_rejected() -> None:
    """Schema: an 'actual' row must not carry an issue time."""
    _, share = parse_public_power(load(f"public_power_de_{WEEK}.json"))
    share.loc[0, "issue_time_utc"] = pd.Timestamp("2026-11-19T08:00Z")
    with pytest.raises(pandera.errors.SchemaErrors):
        renewable_share_schema().validate(share, lazy=True)
