"""Retrain reads one feature table for both targets (#80)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from flows import retrain
from gridsense.timeutils import local_midnight_utc


def slots(first: date, days: int) -> pd.DataFrame:
    start = local_midnight_utc(first)
    ts = pd.date_range(start, periods=days * 96, freq="15min", tz="UTC")
    return pd.DataFrame({"ts_utc": ts, "x": range(len(ts))})


def test_days_between_uses_local_delivery_days() -> None:
    table = slots(date(2026, 12, 1), 5)
    out = retrain.days_between(table, date(2026, 12, 2), date(2026, 12, 3))
    assert len(out) == 2 * 96
    assert out["ts_utc"].iloc[0] == local_midnight_utc(date(2026, 12, 2))
    assert out["ts_utc"].iloc[-1] < local_midnight_utc(date(2026, 12, 4))


def test_shared_features_reads_once_and_slices_per_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[date, date]] = []

    def fake_table(engine: object, first: date, last: date) -> pd.DataFrame:
        calls.append((first, last))
        return slots(first, (last - first).days + 1)

    monkeypatch.setattr("gridsense.evaluation.backtest.feature_table", fake_table)
    ranges = {"price": (date(2026, 12, 1), date(2026, 12, 4)),
              "ren_share": (date(2026, 12, 2), date(2026, 12, 5))}  # fmt: skip
    out = retrain.shared_features(object(), ranges)  # type: ignore[arg-type]
    assert calls == [(date(2026, 12, 1), date(2026, 12, 5))]  # one read covering both
    assert len(out["price"]) == 4 * 96 and len(out["ren_share"]) == 4 * 96
