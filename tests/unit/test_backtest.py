"""Walk-forward backtest: leakage proof, retraining schedule, day selection (synthetic data)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsense.config import BacktestConfig
from gridsense.evaluation.backtest import (
    BaselineModel,
    complete_days,
    known_at,
    log_to_mlflow,
    run_backtest,
    select_test_days,
    with_availability,
)
from gridsense.models.baselines import day_index
from gridsense.timeutils import forecast_cutoff, price_available_at

BERLIN = "Europe/Berlin"


def synthetic_prices(start: date, end: date) -> pd.Series:
    """100 * local hour + minute, +10 on even / -10 on odd days of the year."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    index = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    local = index.tz_convert(BERLIN)
    sign = np.where(local.day_of_year % 2 == 0, 10.0, -10.0)
    return pd.Series(100.0 * local.hour + local.minute + sign, index=index)


# Two DST switches inside the test period (2026-03-29 and 2026-10-25).
DATA = with_availability(synthetic_prices(date(2025, 1, 1), date(2026, 11, 28)))
CFG = BacktestConfig(min_train_days=365, test_days=250, retrain_every_days=7)


class SpyModel:
    """Records every frame the engine hands over; predicts yesterday's price."""

    name = "spy"

    def __init__(self) -> None:
        self.fit_calls: list[tuple[date, pd.DataFrame]] = []
        self.predict_calls: list[tuple[date, pd.DataFrame]] = []

    def fit(self, history: pd.DataFrame, target_day: date) -> None:
        self.fit_calls.append((target_day, history))

    def predict(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        self.predict_calls.append((target_day, history))
        return BaselineModel("naive_1d").predict(history, target_day)


def test_price_availability_times() -> None:
    """Prices of D are published on D-1 13:00 local: after the D-1 10:00 cutoff."""
    d = date(2026, 6, 16)
    assert price_available_at(d) == datetime(2026, 6, 15, 11, tzinfo=UTC)  # 13:00 CEST
    assert price_available_at(d) > forecast_cutoff(d)  # prices for D: unknown at cutoff
    assert price_available_at(d - timedelta(days=1)) < forecast_cutoff(d)  # D-1: known


def test_no_training_row_is_later_than_the_cutoff() -> None:
    """Mandatory leakage test: every row given to fit/predict was public at D's cutoff."""
    spy = SpyModel()
    days = select_test_days(DATA, CFG)
    run_backtest(spy, DATA, days, CFG.retrain_every_days)

    assert len(spy.predict_calls) == len(days)
    for target_day, history in spy.fit_calls + spy.predict_calls:
        cutoff = pd.Timestamp(forecast_cutoff(target_day))
        assert history["available_at"].max() <= cutoff
        assert history["delivery_date"].max() == target_day - timedelta(days=1)
        assert not (history.index >= day_index(target_day)[0]).any()  # nothing of D or later

    # A model fitted on day i is reused for the next days: its data is older still.
    fit_days = [d for d, _ in spy.fit_calls]
    for target_day, _ in spy.predict_calls:
        last_fit = max(d for d in fit_days if d <= target_day)
        assert forecast_cutoff(last_fit) <= forecast_cutoff(target_day)


def test_retrains_every_n_days() -> None:
    """First test day fits, then every retrain_every_days days."""
    spy = SpyModel()
    days = select_test_days(DATA, CFG)[:15]
    result = run_backtest(spy, DATA, days, retrain_every_days=7)
    assert [d for d, _ in spy.fit_calls] == [days[0], days[7], days[14]]
    assert [f["target_day"] for f in result.fits] == [days[0], days[7], days[14]]
    assert all(f["train_rows"] >= 365 * 92 for f in result.fits)


def test_baseline_backtest_metrics_by_hand() -> None:
    """Synthetic day effects alternate +-10, so every naive error is 20 -> MAE 20.

    Exception: 2026-03-30 copies 01:45 into its 02:xx slots (the reference day 03-29 has no
    02:xx), so those 4 errors are 35, 50, 65, 80 instead of 20: +150 over 24,000 slots
    (248 x 96 + 92 + 100) -> MAE = 20 + 150 / 24,000 = 20.00625.
    """
    days = select_test_days(DATA, CFG)
    result = run_backtest(BaselineModel("naive_1d"), DATA, days, CFG.retrain_every_days)
    assert len(result.daily) == len(days)
    assert result.summary["n_slots"] == 24_000
    assert result.summary["mae"] == pytest.approx(20 + 150 / 24_000)
    assert result.summary["coverage_p10_p90"] == pytest.approx(1 - 4 / 24_000)  # +-20 band
    # Seasonal-naive-7d: same errors (04-05 also references 03-29) -> identical MAE, skill 0.
    assert result.summary["baseline_mae"] == pytest.approx(20 + 150 / 24_000)
    assert result.summary["skill"] == pytest.approx(0.0)
    n_slots = sorted(result.daily["n_slots"].unique())
    assert n_slots == [92, 96, 100]  # both DST days evaluated with their real slot count
    assert set(result.predictions.columns) >= {"ts_utc", "p10", "p50", "p90", "actual"}


def test_select_test_days() -> None:
    """Latest complete days; an incomplete last day and too little history are handled."""
    days = select_test_days(DATA, CFG)
    assert days[-1] == date(2026, 11, 28) and len(days) == 250
    assert days == sorted(days) and len(set(days)) == 250

    gap = DATA.copy()
    gap.loc[gap["delivery_date"] == date(2026, 11, 28), "y"] = np.nan
    assert select_test_days(gap, CFG)[-1] == date(2026, 11, 27)
    assert date(2026, 11, 28) not in complete_days(gap)

    with pytest.raises(ValueError, match="min_train_days"):
        select_test_days(DATA, BacktestConfig(min_train_days=600, test_days=200,
                                              retrain_every_days=7))  # fmt: skip
    with pytest.raises(ValueError, match="no complete"):
        select_test_days(DATA.assign(y=np.nan), CFG)


def test_known_at_and_availability_columns() -> None:
    """with_availability maps every slot to its delivery day; known_at cuts at the cutoff."""
    d = date(2026, 3, 29)  # 92-slot day
    rows = DATA[DATA["delivery_date"] == d]
    assert len(rows) == 92
    assert (rows["available_at"] == pd.Timestamp(price_available_at(d))).all()
    cut = known_at(DATA, forecast_cutoff(d))
    assert cut["delivery_date"].max() == d - timedelta(days=1)


def test_missing_actuals_are_counted_not_scored() -> None:
    """Slots without an actual are excluded from the metrics and reported."""
    holes = DATA.copy()
    target = date(2026, 6, 16)
    holes.loc[day_index(target)[:4], "y"] = np.nan
    result = run_backtest(BaselineModel("naive_1d"), holes, [target], 7)
    row = result.daily.iloc[0]
    assert row["n_slots"] == 92 and row["n_missing"] == 4


def test_log_to_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run with params, aggregate metrics and the predictions artifact is created."""
    import mlflow

    from gridsense.config import settings

    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setattr(settings, "mlflow_tracking_uri", uri)
    days = select_test_days(DATA, CFG)[-3:]
    result = run_backtest(BaselineModel("seasonal_naive_7d"), DATA, days, 7)
    run_id = log_to_mlflow(result, days, CFG)

    run = mlflow.get_run(run_id)
    assert run.data.params["model"] == "seasonal_naive_7d"
    assert run.data.metrics["mae"] == pytest.approx(result.summary["mae"])
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id, "backtest")}
    assert "backtest/backtest_predictions_seasonal_naive_7d.parquet" in artifacts


def test_cli_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model factory, MLflow params and the cached feature table (no database needed)."""
    from gridsense.config import settings
    from gridsense.evaluation import backtest as bt
    from gridsense.features import build
    from gridsense.models.lgbm import LGBMQuantileModel

    assert isinstance(bt.make_model("naive_1d", None, DATA, []), BaselineModel)  # type: ignore[arg-type]
    assert bt.model_params(BaselineModel("naive_1d")) == ({}, "baseline")

    calls: list[tuple[date, date]] = []
    table = pd.DataFrame({"ts_utc": [pd.Timestamp("2026-01-01", tz="UTC")],
                          "delivery_date": [date(2026, 1, 1)]})  # fmt: skip

    def fake_build(engine: object, first: date, last: date) -> pd.DataFrame:
        calls.append((first, last))
        return table

    monkeypatch.setattr(settings, "gridsense_data_dir", str(tmp_path))
    monkeypatch.setattr(build, "build_feature_table", fake_build)
    first, last = date(2026, 1, 1), date(2026, 1, 2)
    bt.feature_table(None, first, last)  # type: ignore[arg-type]
    cached = bt.feature_table(None, first, last)  # type: ignore[arg-type]
    assert calls == [(first, last)] and len(cached) == 1  # second call reads the Parquet cache

    model = bt.make_model("lgbm_p50", None, DATA, [last])  # type: ignore[arg-type]
    assert isinstance(model, LGBMQuantileModel) and model.quantiles == (0.5,)
    params, kind = bt.model_params(model)
    assert kind == "model" and params["quantiles"] == "0.5" and "lgbm_learning_rate" in params
