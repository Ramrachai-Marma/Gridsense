"""Data drift with Evidently and the GitHub Pages site (Step 8.2). Synthetic data, no network."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsense.monitoring.drift import (
    DriftResult,
    compute_drift,
    feature_columns,
    reference_window,
    report_urls,
    write_site,
)

RNG = np.random.default_rng(7)
DAY = date(2026, 12, 7)


def frame(n: int, shift: float = 0.0, **extra: object) -> pd.DataFrame:
    df = pd.DataFrame({
        "ts_utc": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "delivery_date": DAY,
        "temp_fc": RNG.normal(10 + 10 * shift, 3, n),
        "wind_fc_mw": RNG.normal(20000 + 20000 * shift, 5000, n),
        "price_lag_1d": RNG.normal(90, 30, n),
        "dow": RNG.integers(0, 7, n),
    })  # fmt: skip
    return df.assign(**extra)


def test_feature_columns_skip_ids_and_timestamps() -> None:
    assert feature_columns(frame(10)) == ["temp_fc", "wind_fc_mw", "price_lag_1d", "dow"]


def test_same_distribution_has_no_drift() -> None:
    out = compute_drift(frame(3000), frame(672), threshold=0.5)
    assert out.summary["n_columns"] == 4 and out.summary["drift_share"] < 0.5
    assert out.summary["retrain_suggested"] is False
    assert out.html is not None and "<html" in out.html.lower()


def test_shifted_inputs_drift_and_suggest_retraining() -> None:
    out = compute_drift(frame(3000), frame(672, shift=1.0), threshold=0.5)
    s = out.summary
    assert {"temp_fc", "wind_fc_mw"} <= set(s["drifted_columns"])
    assert s["n_drifted"] >= 2 and s["drift_share"] >= 0.5 and s["retrain_suggested"] is True
    assert s["columns"]["temp_fc"]["drifted"] is True and s["columns"]["dow"]["drifted"] is False
    json.dumps(s)  # the summary is plain JSON


def test_empty_live_column_counts_as_drifted() -> None:
    """A missing input (e.g. no provider forecasts) cannot be tested and is the worst drift."""
    out = compute_drift(frame(3000), frame(672, wind_fc_mw=np.nan), threshold=0.5)
    s = out.summary
    assert s["empty_columns"] == ["wind_fc_mw"] and "wind_fc_mw" in s["drifted_columns"]
    assert s["unused_columns"] == []
    assert "wind_fc_mw" not in s["columns"]  # not given to Evidently
    assert s["n_drifted"] >= 1 and s["drift_share"] == pytest.approx(s["n_drifted"] / 4, abs=1e-3)


def test_column_empty_in_training_is_unused_not_drift() -> None:
    """Provider wind/solar forecasts never reached the model (published after the cutoff)."""
    ref = frame(3000, wind_fc_mw=np.nan)
    cur = frame(672, wind_fc_mw=np.nan)
    s = compute_drift(ref, cur, threshold=0.5).summary
    assert s["unused_columns"] == ["wind_fc_mw"] and s["empty_columns"] == []
    assert "wind_fc_mw" not in s["drifted_columns"] and s["n_columns"] == 3
    assert s["drift_share"] < 0.5 and s["retrain_suggested"] is False


def test_nothing_testable_still_writes_a_page(tmp_path: Path) -> None:
    ref = frame(100)[["ts_utc", "temp_fc"]]
    cur = ref.assign(temp_fc=np.nan)
    out = compute_drift(ref, cur, threshold=0.5)
    assert out.html is None and out.summary["drift_share"] == 1.0
    write_site(tmp_path, DAY, out)
    assert "temp_fc" in (tmp_path / "drift" / "latest.html").read_text(encoding="utf-8")


def test_site_keeps_latest_and_the_last_30_days(tmp_path: Path) -> None:
    for i in range(32):
        day = DAY + timedelta(days=i)
        share = 0.7 if i == 31 else 0.1
        summary = {"drift_share": share, "n_drifted": 1, "n_columns": 4,
                   "retrain_suggested": share >= 0.5}  # fmt: skip
        result = DriftResult(summary, f"<html>{day}</html>")
        write_site(tmp_path, day, result)
    folder = tmp_path / "drift"
    dated = sorted(p.stem for p in folder.glob("????-??-??.html"))
    assert len(dated) == 30 and dated[0] == "2026-12-09" and dated[-1] == "2027-01-07"
    assert not (folder / "2026-12-07.json").exists()
    assert (folder / "latest.html").read_text(encoding="utf-8") == "<html>2027-01-07</html>"
    assert json.loads((folder / "latest.json").read_text(encoding="utf-8"))["drift_share"] == 0.7
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert index.index("2027-01-07") < index.index("2026-12-09")  # newest first
    assert "retrain suggested" in index and "2026-12-08" not in index
    assert (tmp_path / ".nojekyll").exists()
    assert "href='daily_summary.csv'" in index  # the performance summary lives on the site too


def test_report_urls() -> None:
    assert report_urls(DAY, "https://x.github.io/Gridsense/") == {
        "report_url": "https://x.github.io/Gridsense/drift/2026-12-07.html",
        "latest_url": "https://x.github.io/Gridsense/drift/latest.html",
    }


def test_index_shows_status_cards_and_performance(tmp_path: Path) -> None:
    """Landing page: drift and live-performance cards, links to dashboard and repository."""
    (tmp_path / "daily_summary.csv").write_text(
        "date,target,model_version,mae,baseline_mae,coverage,mae_7d,backtest_mae,ratio,status\n"
        "2026-12-06,price,v,90.000,95.000,0.700,150.000,27.711,5.413,alert\n"
        "2026-12-07,price,v,80.000,95.000,0.700,160.741,27.711,5.801,alert\n"
        "2026-12-07,ren_share,v,9.000,20.000,0.800,9.500,8.999,1.056,ok\n",
        encoding="utf-8",
    )
    summary = {"drift_share": 0.615, "n_drifted": 16, "n_columns": 26, "threshold": 0.5,
               "retrain_suggested": True, "empty_columns": ["load_fc_mw"]}  # fmt: skip
    write_site(tmp_path, DAY, DriftResult(summary, "<html>r</html>"))
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<title>GridSense · Model monitoring</title>" in index
    assert "62%" in index and "16 / 26" in index and "retraining suggested at ≥ 50%" in index
    assert "Day-ahead price · 7-day MAE" in index and "160.7 " in index  # latest row wins
    assert "150.0 " not in index and "pill bad'>alert" in index and "pill ok'>ok" in index
    assert "5.8× the backtest MAE (27.7)" in index and "5.801" not in index
    assert "<abbr title='load_fc_mw'>1</abbr>" in index
    assert "banner is-bad" in index and "day-ahead price forecast error alert" in index
    assert "data drift 62%" in index and "Last updated" in index and "(Berlin time)" in index
    assert "https://gridsense-forecast.streamlit.app" in index and "github.com/" in index
    assert "prefers-color-scheme:dark" in index and "name='viewport'" in index


def test_index_without_performance_summary(tmp_path: Path) -> None:
    write_site(tmp_path, DAY, DriftResult({"drift_share": 0.1, "n_drifted": 1, "n_columns": 4,
                                           "retrain_suggested": False}, None))  # fmt: skip
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "Day-ahead price · 7-day MAE" not in index and "pill ok'>ok" in index
    assert "banner is-ok" in index and "All systems normal" in index


def test_reference_is_the_last_training_days_only() -> None:
    """Drift compares with the last 56 training days, not years of history (#80)."""
    train = (date(2024, 3, 1), date(2026, 11, 30))
    assert reference_window(train) == (date(2026, 10, 6), date(2026, 11, 30))
    assert reference_window(train, 7) == (date(2026, 11, 24), date(2026, 11, 30))
    short = (date(2026, 11, 20), date(2026, 11, 30))
    assert reference_window(short) == short  # never before the training start
