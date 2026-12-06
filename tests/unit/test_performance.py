"""Live performance monitoring (Step 8.1): rolling MAE, alert rule, daily summary CSV."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from gridsense.monitoring.performance import (
    SUMMARY_COLUMNS,
    assess,
    current_state,
    latest_per_day,
    summary_rows,
    upsert_summary,
)

START = date(2026, 12, 7)


def evals(maes: list[float | None], start: date = START) -> pd.DataFrame:
    """One evaluation per calendar day (None = day not evaluated)."""
    rows = [{"delivery_date": start + timedelta(days=i), "model_version": "p:1", "mae": m,
             "baseline_mae": 20.0, "coverage_p10_p90": 0.8}
            for i, m in enumerate(maes) if m is not None]  # fmt: skip
    return pd.DataFrame(rows)


def run(maes: list[float | None], backtest: float | None = 10.0) -> pd.DataFrame:
    return assess(evals(maes), backtest, alert_ratio=1.3, consecutive_days=3)


def test_rolling_mae_uses_the_last_seven_calendar_days() -> None:
    out = run([10, 10, 10, 10, 10, 10, 10, 31])
    assert out["mae_7d"].iloc[6] == pytest.approx(10.0)
    assert out["mae_7d"].iloc[7] == pytest.approx((6 * 10 + 31) / 7)  # day 1 left the window
    assert out["ratio"].iloc[7] == pytest.approx(1.3)
    assert out["status"].iloc[7] == "ok"  # equal to the limit is not above it


def test_alert_after_exactly_three_degraded_days() -> None:
    out = run([14, 14, 14, 14])  # ratio 1.4 every day
    assert list(out["streak"]) == [1, 2, 3, 4]
    assert list(out["status"]) == ["degraded", "degraded", "alert", "alert"]


def test_two_degraded_days_are_no_alert_and_a_good_day_resets() -> None:
    out = run([14, 14, 1, 1, 1, 30])
    # day 3: (14+14+1)/3 = 9.7 -> ok; the streak restarts
    assert list(out["status"][:3]) == ["degraded", "degraded", "ok"]
    assert "alert" not in set(out["status"])


def test_missing_day_breaks_the_streak() -> None:
    out = run([14, 14, None, 14])
    assert list(out["streak"]) == [1, 2, 1]
    assert "alert" not in set(out["status"])


def test_no_backtest_means_no_data() -> None:
    out = run([14, 14, 14], backtest=None)
    assert set(out["status"]) == {"no data"}
    state = current_state(out)
    assert state["state"] == "no data" and state["alert"] is False and state["ratio"] is None


def test_current_state_of_the_latest_day() -> None:
    state = current_state(run([14, 14, 14]))
    assert state == {"day": "2026-12-09", "days": 3, "mae_7d": 14.0, "baseline_mae_7d": 20.0,
                     "backtest_mae": 10.0, "ratio": 1.4, "state": "alert", "streak": 3,
                     "alert": True}  # fmt: skip
    assert current_state(run([]))["state"] == "no data"


def test_latest_evaluation_per_day_wins() -> None:
    df = pd.DataFrame({"delivery_date": [START, START], "mae": [50.0, 5.0]})
    assert latest_per_day(df)["mae"].tolist() == [5.0]


def test_summary_csv_upsert_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "daily_summary.csv"
    rows = summary_rows(run([14, 14, 14]), "price")
    assert list(rows.columns) == SUMMARY_COLUMNS
    assert upsert_summary(path, rows) is True
    first = path.read_text(encoding="utf-8")
    assert first.splitlines()[0] == ",".join(SUMMARY_COLUMNS)
    assert "2026-12-09,price,p:1,14.000,20.000,0.800,14.000,10.000,1.400,alert" in first
    assert upsert_summary(path, rows) is False  # same content: no change, no commit
    assert path.read_text(encoding="utf-8") == first

    # a re-evaluated day replaces its row; another target is added
    better = summary_rows(run([14, 14, 2]), "price").tail(1)
    share = summary_rows(run([5]), "ren_share")
    assert upsert_summary(path, pd.concat([better, share])) is True
    df = pd.read_csv(path)
    assert len(df) == 4
    assert df.loc[(df["date"] == "2026-12-09") & (df["target"] == "price"), "status"].item() == "ok"
