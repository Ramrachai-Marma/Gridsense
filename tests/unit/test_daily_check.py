"""Day verdicts of the daily production check (Step 7.7). No database."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from scripts.daily_check import check_day

DAY = date(2026, 12, 8)
ISSUE = pd.Timestamp("2026-12-07 09:00", tz="UTC")


def preds(*targets: str, slots: int = 96) -> pd.DataFrame:
    return pd.DataFrame([{"target": t, "issue_time_utc": ISSUE, "model_version": f"{t}:1",
                          "slots": slots, "stored_at": ISSUE + pd.Timedelta(minutes=20)}
                         for t in targets],
                        columns=["target", "issue_time_utc", "model_version", "slots",
                                 "stored_at"])  # fmt: skip


def evals(*targets: str) -> pd.DataFrame:
    return pd.DataFrame([{"target": t, "mae": 10.0, "baseline_mae": 20.0,
                          "coverage_p10_p90": 0.8, "n_slots": 96} for t in targets],
                        columns=["target", "mae", "baseline_mae", "coverage_p10_p90",
                                 "n_slots"])  # fmt: skip


AFTER = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)  # a full day after D ended


def test_forecast_and_evaluation_is_ok() -> None:
    res = check_day(DAY, preds("price", "ren_share"), evals("price", "ren_share"), AFTER)
    assert res.verdict == "OK"
    assert "96/96 slots, issued Mon 07 10:00" in res.lines[0]
    assert "MAE 10.00 vs baseline 20.00, coverage 0.80" in res.lines[0]


def test_missing_target_forecast() -> None:
    res = check_day(DAY, preds("price"), evals("price"), AFTER)
    assert res.verdict == "MISSING FORECAST" and "ren_share no forecast stored" in res.lines[1]


def test_pending_before_the_day_is_over() -> None:
    before = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)  # D+1: renewables not final
    assert check_day(DAY, preds("price", "ren_share"), evals(), before).verdict == "PENDING"


def test_not_evaluated_after_actuals_are_public() -> None:
    res = check_day(DAY, preds("price", "ren_share"), evals("price"), AFTER)
    assert res.verdict == "NOT EVALUATED" and "not evaluated" in res.lines[1]


def test_incomplete_and_dst_days() -> None:
    res = check_day(DAY, preds("price", "ren_share", slots=90), evals("price", "ren_share"),
                    AFTER)  # fmt: skip
    assert res.verdict == "INCOMPLETE"
    autumn = date(2026, 10, 25)  # 100 slots
    res = check_day(autumn, preds("price", "ren_share", slots=100),
                    evals("price", "ren_share"), AFTER)  # fmt: skip
    assert res.verdict == "OK" and "100/100" in res.lines[0]


def test_worse_than_baseline_is_flagged() -> None:
    bad = evals("price", "ren_share").assign(mae=[30.0, 5.0])
    res = check_day(DAY, preds("price", "ren_share"), bad, AFTER)
    assert res.verdict == "WORSE THAN BASELINE" and "<- worse than baseline" in res.lines[0]
