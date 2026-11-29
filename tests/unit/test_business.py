"""Business backtest: immediate vs recommended vs oracle cost of the reference load."""

from __future__ import annotations

from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsense.config import ReferenceLoad, settings
from gridsense.evaluation.business import (
    business_backtest,
    evaluate_day,
    known_at_cutoff,
    load_predictions,
    reference_request,
    summarise,
)
from gridsense.models.baselines import day_index
from gridsense.timeutils import local_tz

TZ = local_tz()
REF = ReferenceLoad(energy_kwh=44, power_kw=11, window_start=time(18), window_end=time(7))
D = date(2026, 12, 2)


def series(days: list[date], fn: object) -> pd.Series:
    idx = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))
    local = idx.tz_convert(TZ)
    return pd.Series([fn(t) for t in local], index=idx, dtype=float)  # type: ignore[operator]


def actual_prices() -> pd.Series:
    """100 EUR/MWh, except a cheap night 01:00-05:00 local (20 EUR/MWh)."""

    def price(t: pd.Timestamp) -> float:
        if 1 <= t.hour < 5:
            return 20.0
        return 100.0

    return series([D - timedelta(1), D], price)


def predictions(p50: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"p50": p50, "p10": p50 - 5, "p90": p50 + 5})
    df["delivery_date"] = pd.DatetimeIndex(df.index).tz_convert(TZ).date
    return df[df["delivery_date"] == D]


def test_reference_window_spans_the_evening_before() -> None:
    req = reference_request(D, REF)
    assert req.earliest_start.isoformat() == "2026-12-01T18:00:00+01:00"
    assert req.latest_end.isoformat() == "2026-12-02T07:00:00+01:00"
    assert req.n_slots == 16 and req.weight_cost == 1.0 and req.risk_mode == "p50"
    day_window = ReferenceLoad(energy_kwh=4, power_kw=2, window_start=time(9), window_end=time(17))
    assert reference_request(D, day_window).earliest_start.date() == D
    assert settings.decision.reference_load.energy_kwh == 44  # spec default


def test_known_at_cutoff_uses_actuals_for_yesterday_and_forecast_for_d() -> None:
    actual = actual_prices()
    fc = predictions(actual + 7.0)
    info = known_at_cutoff(D, actual, fc)
    yesterday = info.index.tz_convert(TZ).date < D
    assert (info.loc[yesterday, "p50"] == actual[info.index[yesterday]]).all()
    assert (info.loc[~yesterday, "p50"] == actual[info.index[~yesterday]] + 7).all()
    # D+1 actuals are never used, even if present
    later = series([D + timedelta(1)], lambda t: 0.0)
    info2 = known_at_cutoff(D, pd.concat([actual, later]), fc)
    assert info2.index.max() < later.index.min()


def test_perfect_forecast_reaches_the_oracle() -> None:
    actual = actual_prices()
    row = evaluate_day(D, actual, predictions(actual), REF)
    # immediate 18:00-22:00 at 100: 16 * 100 * 11/4 / 1000 = 4.40 EUR; best 01:00-05:00 at 20
    assert row["cost_immediate_eur"] == pytest.approx(4.40)
    assert row["cost_oracle_eur"] == pytest.approx(0.88)
    assert row["cost_recommended_eur"] == pytest.approx(0.88)
    assert row["recommended_start"] == "2026-12-02T01:00:00+01:00"
    assert row["saving_eur"] == pytest.approx(3.52) == row["oracle_saving_eur"]


def test_wrong_forecast_is_costed_with_actual_prices() -> None:
    actual = actual_prices()
    # the forecast thinks 03:00-07:00 is cheapest (it is not: 05-07 costs 100 in reality)
    wrong = series([D - timedelta(1), D], lambda t: 0.0 if 3 <= t.hour < 7 else 100.0)
    row = evaluate_day(D, actual, predictions(wrong), REF)
    assert row["recommended_start"] == "2026-12-02T03:00:00+01:00"
    assert row["expected_cost_eur"] == pytest.approx(0.0)
    # 8 slots at 20 + 8 at 100 = 960 EUR/MWh-slots * 2.75 / 1000
    assert row["cost_recommended_eur"] == pytest.approx(2.64)
    assert row["saving_eur"] == pytest.approx(4.40 - 2.64)


def test_summary_ratios() -> None:
    daily = pd.DataFrame(
        {
            "cost_immediate_eur": [4.0, 6.0],
            "cost_recommended_eur": [2.0, 5.0],
            "cost_oracle_eur": [1.0, 3.0],
            "saving_eur": [2.0, 1.0],
            "oracle_saving_eur": [3.0, 3.0],
        }
    )
    s = summarise(daily)
    assert s["saving_eur_mean"] == pytest.approx(1.5)
    assert s["saving_pct"] == pytest.approx(30.0)  # 3 / 10
    assert s["oracle_share"] == pytest.approx(0.5)  # 3 / 6
    assert s["oracle_saving_pct"] == pytest.approx(60.0)
    assert s["days_worse_than_immediate"] == 0


def test_backtest_skips_days_without_forecast() -> None:
    actual = actual_prices()
    fc = predictions(actual)
    missing = fc.copy()
    missing["delivery_date"] = D + timedelta(1)  # a day with no actuals at all
    daily, summary = business_backtest(pd.concat([fc, missing]), actual, REF)
    assert list(daily["delivery_date"]) == [D] and summary["oracle_share"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no test day"):
        business_backtest(missing, actual, REF)


def test_load_predictions_round_trip(tmp_path: Path) -> None:
    fc = predictions(actual_prices())
    path = tmp_path / "p.parquet"
    fc.rename_axis("ts_utc").reset_index().to_parquet(path, index=False)
    back = load_predictions(path)
    assert back.index.equals(fc.index) and back["delivery_date"].iloc[0] == D


def test_champion_predictions_and_mlflow_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Predictions come from the champion's training run; metrics land in a business run."""
    import mlflow

    from gridsense.evaluation.business import champion_predictions, log_to_mlflow
    from gridsense.models.registry import CHAMPION

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path.as_posix()}/m.db")
    actual = actual_prices()
    fc = predictions(actual)
    pred_file = tmp_path / "backtest_predictions.parquet"
    fc.rename_axis("ts_utc").reset_index().to_parquet(pred_file, index=False)

    class Constant(mlflow.pyfunc.PythonModel):  # type: ignore[misc]
        def predict(self, context: object, model_input: pd.DataFrame) -> pd.DataFrame:
            return model_input

    mlflow.set_experiment("train")
    with mlflow.start_run():
        mlflow.log_artifact(str(pred_file), artifact_path="training")
        mlflow.pyfunc.log_model(name="model", python_model=Constant(),
                                registered_model_name="price-test")  # fmt: skip
    mlflow.MlflowClient().set_registered_model_alias("price-test", CHAMPION, "1")

    loaded, source, model = champion_predictions("price-test")
    assert model == "price-test:1" and source
    assert loaded["p50"].equals(fc["p50"])

    daily, summary = business_backtest(loaded, actual, REF)
    run_id = log_to_mlflow(daily, summary, model, source)
    run = mlflow.get_run(run_id)
    assert run.data.tags["kind"] == "business"
    assert run.data.tags["source_run_id"] == source
    assert run.data.metrics["oracle_share"] == pytest.approx(1.0)
    assert run.data.metrics["saving_eur_mean"] == pytest.approx(3.52)
    assert run.data.params["energy_kwh"] == "44.0"
    assert any(a.path == "business" for a in mlflow.MlflowClient().list_artifacts(run_id))
