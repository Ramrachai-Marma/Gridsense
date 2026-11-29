"""Business evaluation of the price forecast (spec Section 12.3).

For each test day D the reference load from the config (default: EV charge, 44 kWh at 11 kW,
window 18:00 -> 07:00) is placed three ways, and each placement is costed with ACTUAL prices:

* immediate - started at the window start,
* recommended - at the start the optimizer picks from the information available at the
  forecast cutoff (D-1 10:00 local),
* oracle - at the true cheapest start (perfect hindsight).

A window that crosses midnight runs from D-1 18:00 to D 07:00. At the cutoff the D-1 prices are
already public (auction on D-2), so they enter the optimizer as known values. Only the D slots
come from the forecast. Reported: average saving vs. immediate start (EUR and %) and the share
of the oracle saving achieved. Forecasts are read from the backtest predictions of the
registered champion, so no new model is fitted here::

    uv run python -m gridsense.evaluation.business
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridsense.config import ReferenceLoad, settings
from gridsense.decision.optimizer import LoadRequest, recommend
from gridsense.timeutils import forecast_cutoff, local_tz, price_available_at

log = logging.getLogger(__name__)
EXPERIMENT = "gridsense-backtests"
PREDICTIONS_ARTIFACT = "training/backtest_predictions.parquet"


def reference_request(day: date, ref: ReferenceLoad) -> LoadRequest:
    """Reference load for delivery day ``day``; an overnight window starts the evening before."""
    tz = local_tz()
    start_day = day - timedelta(days=1) if ref.window_end <= ref.window_start else day
    return LoadRequest(
        energy_kwh=ref.energy_kwh,
        power_kw=ref.power_kw,
        earliest_start=datetime.combine(start_day, ref.window_start, tzinfo=tz),
        latest_end=datetime.combine(day, ref.window_end, tzinfo=tz),
        weight_cost=1.0,
        risk_mode="p50",
    )


def known_at_cutoff(day: date, actual: pd.Series, predictions: pd.DataFrame) -> pd.DataFrame:
    """Price information at the cutoff of ``day``.

    Slots of days whose auction result is public at the cutoff carry the actual price in all
    quantiles. Slots of ``day`` carry the forecast.
    """
    cutoff = pd.Timestamp(forecast_cutoff(day))
    local_dates = pd.DatetimeIndex(actual.index).tz_convert(local_tz()).date
    published = np.array([pd.Timestamp(price_available_at(d)) <= cutoff for d in local_dates])
    known = actual[published & (local_dates < day)]
    past = pd.DataFrame({q: known for q in ("p10", "p50", "p90")})
    fc = predictions.loc[predictions["delivery_date"] == day, ["p10", "p50", "p90"]]
    return pd.concat([past, fc]).sort_index()


def window_cost(actual: pd.Series, start: pd.Timestamp, n_slots: int, power_kw: float) -> float:
    """Cost in EUR of running at ``power_kw`` for ``n_slots`` slots from ``start``."""
    slots = pd.date_range(start.tz_convert("UTC"), periods=n_slots, freq="15min")
    values = actual.reindex(slots)
    if values.isna().any():
        raise ValueError(f"actual price missing in window starting {start}")
    return float(values.sum()) * power_kw / 4 / 1000


def evaluate_day(
    day: date, actual: pd.Series, predictions: pd.DataFrame, ref: ReferenceLoad
) -> dict[str, Any]:
    """Immediate, recommended and oracle cost of the reference load on ``day``."""
    req = reference_request(day, ref)
    n = req.n_slots
    start = pd.Timestamp(req.earliest_start)
    actual = actual[start - pd.Timedelta(days=1) : pd.Timestamp(req.latest_end)]  # speed only
    chosen = recommend(req, known_at_cutoff(day, actual, predictions))
    oracle = recommend(req, actual.to_frame("p50"))
    rec_start = pd.Timestamp(chosen.recommended_start)
    immediate = window_cost(actual, start.ceil("15min"), n, req.power_kw)
    recommended = window_cost(actual, rec_start, n, req.power_kw)
    return {
        "delivery_date": day,
        "recommended_start": rec_start.isoformat(),
        "oracle_start": pd.Timestamp(oracle.recommended_start).isoformat(),
        "cost_immediate_eur": immediate,
        "cost_recommended_eur": recommended,
        "cost_oracle_eur": oracle.expected_cost_eur,
        "expected_cost_eur": chosen.expected_cost_eur,
        "saving_eur": immediate - recommended,
        "oracle_saving_eur": immediate - oracle.expected_cost_eur,
    }


def summarise(daily: pd.DataFrame) -> dict[str, float]:
    """Average saving (EUR, % of the immediate cost) and the share of the oracle saving.

    Percentages are ratios of totals (sum saving / sum immediate cost) because the cost of a
    single day can be near zero or negative with negative prices.
    """
    immediate = float(daily["cost_immediate_eur"].sum())
    saving = float(daily["saving_eur"].sum())
    oracle = float(daily["oracle_saving_eur"].sum())
    return {
        "n_days": float(len(daily)),
        "cost_immediate_eur_mean": float(daily["cost_immediate_eur"].mean()),
        "cost_recommended_eur_mean": float(daily["cost_recommended_eur"].mean()),
        "cost_oracle_eur_mean": float(daily["cost_oracle_eur"].mean()),
        "saving_eur_mean": float(daily["saving_eur"].mean()),
        "saving_pct": 100 * saving / abs(immediate) if immediate else float("nan"),
        "oracle_saving_eur_mean": float(daily["oracle_saving_eur"].mean()),
        "oracle_saving_pct": 100 * oracle / abs(immediate) if immediate else float("nan"),
        "oracle_share": saving / oracle if oracle else float("nan"),
        "days_worse_than_immediate": float((daily["saving_eur"] < -1e-9).sum()),
    }


def business_backtest(
    predictions: pd.DataFrame, actual: pd.Series, ref: ReferenceLoad
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate every delivery day in ``predictions`` (index ts_utc; p10/p50/p90 columns)."""
    rows = []
    for day in sorted(set(predictions["delivery_date"])):
        try:
            rows.append(evaluate_day(day, actual, predictions, ref))
        except ValueError as err:  # missing forecast or actual: skip the day, keep the reason
            log.warning("%s skipped: %s", day, err)
    daily = pd.DataFrame(rows)
    if daily.empty:
        raise ValueError("no test day could be evaluated")
    return daily, summarise(daily)


# ------------------------------------------------------------------------------- CLI + MLflow


def load_predictions(path: Path) -> pd.DataFrame:
    """Backtest predictions Parquet -> frame indexed by ts_utc (UTC)."""
    df = pd.read_parquet(path)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.date
    return df.set_index("ts_utc")


def champion_predictions(registered_model: str) -> tuple[pd.DataFrame, str, str]:
    """Backtest predictions logged by the run that produced the champion version."""
    import mlflow

    from gridsense.models.registry import CHAMPION

    mv = mlflow.MlflowClient().get_model_version_by_alias(registered_model, CHAMPION)
    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path=PREDICTIONS_ARTIFACT, dst_path=tmp
        )
        return load_predictions(Path(local)), str(mv.run_id), f"{registered_model}:{mv.version}"


def log_to_mlflow(
    daily: pd.DataFrame, summary: dict[str, float], model: str, source_run: str
) -> str:
    """One MLflow run with the business metrics and the per-day table."""
    import mlflow

    ref = settings.decision.reference_load
    mlflow.set_experiment(EXPERIMENT)
    days = daily["delivery_date"]
    with mlflow.start_run(run_name=f"business {model} {days.min()}..{days.max()}") as run:
        mlflow.set_tags({"model": model, "target": "price", "kind": "business",
                         "source_run_id": source_run})  # fmt: skip
        mlflow.log_params({
            "energy_kwh": ref.energy_kwh, "power_kw": ref.power_kw,
            "window_start": ref.window_start.isoformat("minutes"),
            "window_end": ref.window_end.isoformat("minutes"),
            "test_start": str(days.min()), "test_end": str(days.max()),
            "risk_mode": "p50", "weight_cost": 1.0,
        })  # fmt: skip
        mlflow.log_metrics(summary)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "business_daily.csv"
            daily.to_csv(path, index=False)
            mlflow.log_artifact(str(path), artifact_path="business")
        return str(run.info.run_id)


def main() -> None:
    """Evaluate the champion's backtest forecasts for the reference load and log to MLflow."""
    parser = argparse.ArgumentParser(description="Business backtest (spec 12.3)")
    parser.add_argument("--predictions", type=Path, help="backtest predictions Parquet "
                        "(default: the champion's training run)")  # fmt: skip
    parser.add_argument("--no-mlflow", action="store_true", help="print results only")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # MLflow prints emoji; Windows consoles are cp1252
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    import mlflow

    from gridsense.db import get_engine
    from gridsense.evaluation.backtest import load_prices
    from gridsense.models.registry import PRICE_MODEL

    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if args.predictions:
        predictions, source, model = load_predictions(args.predictions), "", args.predictions.stem
    else:
        predictions, source, model = champion_predictions(PRICE_MODEL)
    actual = load_prices(get_engine())
    daily, summary = business_backtest(predictions, actual, settings.decision.reference_load)
    log.info("%s: %s", model, {k: round(v, 3) for k, v in summary.items()})
    if not args.no_mlflow:
        log.info("logged to MLflow run %s", log_to_mlflow(daily, summary, model, source))


if __name__ == "__main__":
    main()
