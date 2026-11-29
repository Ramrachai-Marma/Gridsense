"""Walk-forward backtest engine (spec Section 12.1).

For every test day D (the most recent ``backtest.test_days`` complete days):

1. Take only rows known at the cutoff of D (D-1 10:00 local). A price of delivery day X is
   known from ``price_available_at(X)`` = X-1 13:00 local (after the auction), so the history
   ends with delivery day D-1 (published D-2) and never contains D.
2. Re-fit the model every ``retrain_every_days`` days (the first test day always fits), on at
   least ``min_train_days`` days of history; never shuffle, never split randomly.
3. Predict all slots of D, store the predictions and evaluate them against the actual prices
   (Section 12.2), with the seasonal-naive-7d forecast as the skill baseline.

Run from the command line (logs one MLflow run per model to ``gridsense-backtests``)::

    uv run python -m gridsense.evaluation.backtest --models naive_1d seasonal_naive_7d
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import BacktestConfig, settings
from gridsense.evaluation.metrics import aggregate, evaluate_day
from gridsense.models.baselines import BASELINES, day_index, same_slot_reference
from gridsense.models.calibration import RollingConformal
from gridsense.system import keep_awake
from gridsense.timeutils import forecast_cutoff, local_tz, price_available_at
from gridsense.validation.schemas import TS_UNIT

log = logging.getLogger(__name__)
EXPERIMENT = "gridsense-backtests"
SKILL_BASELINE_LAG_DAYS = 7  # skill is measured against seasonal-naive-7d (spec 12.2)


class BacktestModel(Protocol):
    """What the engine needs from a model; ``history`` is already cut at the cutoff."""

    name: str

    def fit(self, history: pd.DataFrame, target_day: date) -> None:
        """Train on rows known at the cutoff of ``target_day``."""

    def predict(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """Return ``ts_utc, p10, p50, p90`` for every slot of ``target_day``."""


@dataclass
class BaselineModel:
    """Adapter: the naive baselines need no training, only the known price history."""

    name: str

    def fit(self, history: pd.DataFrame, target_day: date) -> None:
        """Nothing to learn."""

    def predict(self, history: pd.DataFrame, target_day: date) -> pd.DataFrame:
        """Delegate to the baseline on the price series."""
        return BASELINES[self.name].predict(history["y"], target_day)


@dataclass
class BacktestResult:
    """Predictions, daily metrics and the aggregate summary of one model."""

    model: str
    predictions: pd.DataFrame
    daily: pd.DataFrame
    summary: dict[str, float]
    fits: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)  # extra MLflow params of the model
    kind: str = "baseline"


def with_availability(prices: pd.Series) -> pd.DataFrame:
    """Price history as backtest rows: ``y``, ``delivery_date``, ``available_at`` by ``ts_utc``."""
    index = pd.DatetimeIndex(prices.index).as_unit(TS_UNIT)
    delivery = pd.Series(index.tz_convert(local_tz()).date, index=index)
    known = {d: pd.Timestamp(price_available_at(d)).as_unit(TS_UNIT) for d in delivery.unique()}
    return pd.DataFrame(
        {
            "y": prices.to_numpy(dtype=float),
            "delivery_date": delivery.to_numpy(),
            # utc=True keeps the dtype when there are no prices at all
            "available_at": pd.to_datetime(delivery.map(known).to_numpy(), utc=True),
        },
        index=index,
    ).rename_axis("ts_utc")


def actuals_with_availability(actuals: pd.Series) -> pd.DataFrame:
    """Measured actuals (e.g. renewable share) as backtest rows.

    A measured slot is public ``ingestion.actual_generation_lag_minutes`` after it ends, so at
    the cutoff (D-1 10:00) only the early slots of D-1 are known.
    """
    index = pd.DatetimeIndex(actuals.index).as_unit(TS_UNIT)
    lag = pd.Timedelta(minutes=15 + settings.ingestion.actual_generation_lag_minutes)
    return pd.DataFrame(
        {
            "y": actuals.to_numpy(dtype=float),
            "delivery_date": index.tz_convert(local_tz()).date,
            "available_at": index + lag,
        },
        index=index,
    ).rename_axis("ts_utc")


def known_at(data: pd.DataFrame, cutoff: datetime) -> pd.DataFrame:
    """Rows whose value was public at ``cutoff`` - the only rows a forecast may use."""
    return data.loc[data["available_at"] <= pd.Timestamp(cutoff)]


def complete_days(data: pd.DataFrame) -> list[date]:
    """Delivery days whose every 15-minute slot has an actual price."""
    counts = data["y"].notna().groupby(data["delivery_date"]).sum()
    return [d for d, n in zip(counts.index, counts.to_numpy(), strict=True)
            if n == len(day_index(d))]  # fmt: skip


def select_test_days(data: pd.DataFrame, cfg: BacktestConfig) -> list[date]:
    """The most recent ``test_days`` complete days, each with ``min_train_days`` of history."""
    days = complete_days(data)
    if not days:
        raise ValueError("no complete delivery day in the data")
    last = days[-1]
    test = [last - timedelta(days=i) for i in range(cfg.test_days - 1, -1, -1)]
    history_days = (test[0] - min(data["delivery_date"])).days
    if history_days < cfg.min_train_days:
        raise ValueError(
            f"only {history_days} days before the first test day {test[0]}, "
            f"need min_train_days={cfg.min_train_days}"
        )
    return test


def run_backtest(
    model: BacktestModel,
    data: pd.DataFrame,
    test_days: list[date],
    retrain_every_days: int,
    calibrator: RollingConformal | None = None,
) -> BacktestResult:
    """Walk forward over ``test_days``; every input is cut at the cutoff of the predicted day.

    With a ``calibrator`` the P10/P90 of day D are re-calibrated from the model's own forecasts
    of earlier test days (their actuals are public at D's cutoff); the raw model output is kept
    as ``p10_model``/``p90_model``.
    """
    preds: list[pd.DataFrame] = []
    daily: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    for i, day in enumerate(test_days):
        cutoff = forecast_cutoff(day)
        history = known_at(data, cutoff)
        if i % retrain_every_days == 0:
            model.fit(history, day)
            fits.append(
                {"target_day": day, "cutoff": cutoff, "train_end": history.index.max(),
                 "train_rows": len(history), **getattr(model, "last_fit_info", {})}
            )  # fmt: skip
        fc = model.predict(history, day).set_index("ts_utc")
        slots = day_index(day)
        fc = fc.reindex(slots)
        fc["actual"] = data["y"].reindex(slots)
        fc["baseline_p50"] = same_slot_reference(history["y"], day, SKILL_BASELINE_LAG_DAYS)
        fc["delivery_date"] = day
        fc["p10_model"], fc["p90_model"] = fc["p10"], fc["p90"]
        if calibrator is not None and fc[["p10", "p90"]].notna().all().all() and preds:
            past = pd.concat(preds)[["delivery_date", "actual", "p10_model", "p90_model"]]
            past = past.rename(columns={"p10_model": "p10", "p90_model": "p90"})
            fc = calibrator.adjust(fc, past, day)
        preds.append(fc)
        ok = fc[["actual", "p50", "baseline_p50"]].notna().all(axis=1)
        if not ok.any():
            log.warning("%s %s: no slot with actual and forecast, skipped", model.name, day)
            continue
        e = fc.loc[ok]
        has_interval = bool(e[["p10", "p90"]].notna().all().all())
        row = evaluate_day(
            e["actual"],
            e["p10"] if has_interval else None,
            e["p50"],
            e["p90"] if has_interval else None,
            e["baseline_p50"],
        )
        daily.append({"delivery_date": day, **row, "n_missing": int((~ok).sum())})
    predictions = pd.concat(preds).rename_axis("ts_utc").reset_index()
    daily_df = pd.DataFrame(daily)
    summary = aggregate(daily) if daily else {}
    return BacktestResult(model.name, predictions, daily_df, summary, fits)


# ---------------------------------------------------------------------------- data + MLflow
def load_prices(engine: Engine, bzn: str | None = None) -> pd.Series:
    """All stored prices of the bidding zone, indexed by UTC slot start."""
    query = text("SELECT ts_utc, price_eur_mwh FROM prices WHERE bzn = :bzn ORDER BY ts_utc")
    df = pd.read_sql(query, engine, params={"bzn": bzn or settings.market.bzn})
    index = pd.DatetimeIndex(pd.to_datetime(df["ts_utc"], utc=True)).as_unit(TS_UNIT)
    return pd.Series(df["price_eur_mwh"].to_numpy(dtype=float), index=index, name="y")


def load_renewable_share(engine: Engine) -> pd.Series:
    """Measured renewable share (%) per slot."""
    query = text(
        "SELECT ts_utc, share_pct FROM renewable_share WHERE kind = 'actual' ORDER BY ts_utc"
    )
    df = pd.read_sql(query, engine)
    index = pd.DatetimeIndex(pd.to_datetime(df["ts_utc"], utc=True)).as_unit(TS_UNIT)
    return pd.Series(df["share_pct"].to_numpy(dtype=float), index=index, name="y")


TARGETS = ("price", "ren_share")


def load_target(engine: Engine, target: str) -> pd.DataFrame:
    """Backtest rows (y, delivery_date, available_at) of a target."""
    if target == "price":
        return with_availability(load_prices(engine))
    if target == "ren_share":
        return actuals_with_availability(load_renewable_share(engine))
    raise ValueError(f"unknown target {target!r}")


def log_to_mlflow(
    result: BacktestResult, test_days: list[date], cfg: BacktestConfig, target: str = "price"
) -> str:
    """One MLflow run per model: params, aggregate + daily metrics, predictions as Parquet."""
    import mlflow

    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    run_name = f"{target} {result.model} {test_days[0]}..{test_days[-1]}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"model": result.model, "target": target, "kind": result.kind})
        mlflow.log_params(
            {
                **result.params,
                "model": result.model,
                "min_train_days": cfg.min_train_days,
                "test_days": cfg.test_days,
                "retrain_every_days": cfg.retrain_every_days,
                "test_start": test_days[0].isoformat(),
                "test_end": test_days[-1].isoformat(),
                "cutoff_local_time": settings.forecast.cutoff_local_time.isoformat("minutes"),
                "skill_baseline": "seasonal_naive_7d",
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in result.summary.items()})
        daily = result.daily[["mae", "coverage_p10_p90"]].to_numpy(dtype=float)
        for step, (day_mae, day_cov) in enumerate(daily):
            step_metrics = {"daily_mae": day_mae}
            if not np.isnan(day_cov):
                step_metrics["daily_coverage"] = day_cov
            mlflow.log_metrics(step_metrics, step=step)
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / f"backtest_predictions_{result.model}.parquet"
            result.predictions.to_parquet(pred_path, index=False)
            daily_path = Path(tmp) / f"backtest_daily_{result.model}.csv"
            result.daily.to_csv(daily_path, index=False)
            pd.DataFrame(result.fits).to_csv(Path(tmp) / f"fits_{result.model}.csv", index=False)
            mlflow.log_artifacts(tmp, artifact_path="backtest")
        return str(run.info.run_id)


LGBM_MODELS = {"lgbm_p50": (0.5,), "lgbm_quantiles": (0.1, 0.5, 0.9)}
MODEL_NAMES = [*BASELINES, *LGBM_MODELS, "provider_renshare"]


def feature_table(engine: Engine, first_day: date, last_day: date) -> pd.DataFrame:
    """Training feature table, cached as Parquet per feature version and date range."""
    from gridsense.features.build import FEATURE_VERSION, build_feature_table

    folder = Path(settings.gridsense_data_dir) / "features"
    path = folder / f"features_v{FEATURE_VERSION}_{first_day}_{last_day}.parquet"
    if path.exists():
        log.info("feature table from cache %s", path)
        return pd.read_parquet(path)
    t0 = time.monotonic()
    table = build_feature_table(engine, first_day, last_day)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    log.info("built feature table (%d rows) in %.0f s: %s", len(table), time.monotonic() - t0, path)
    return table


def training_features(engine: Engine, data: pd.DataFrame, last_day: date) -> pd.DataFrame:
    """Feature table from the first day with a full price lookback up to ``last_day``."""
    from gridsense.features.build import LOOKBACK_DAYS

    first = min(data["delivery_date"]) + timedelta(days=LOOKBACK_DAYS)
    return feature_table(engine, first, last_day)


def make_model(name: str, engine: Engine, data: pd.DataFrame, days: list[date]) -> BacktestModel:
    """Baseline adapter or LightGBM model (which needs the feature table)."""
    if name in BASELINES:
        return BaselineModel(name)
    if name == "provider_renshare":
        from gridsense.models.provider import ProviderBenchmark, load_renshare_proxy

        return ProviderBenchmark(load_renshare_proxy(engine))
    from gridsense.models.lgbm import LGBMQuantileModel

    table = training_features(engine, data, days[-1])
    return LGBMQuantileModel(features=table, quantiles=LGBM_MODELS[name], name=name)


def calibrator_for(model: BacktestModel) -> RollingConformal | None:
    """Rolling calibration for interval models (LightGBM with p10/p90), else None."""
    from gridsense.models.lgbm import LGBMQuantileModel

    is_interval = isinstance(model, LGBMQuantileModel) and {0.1, 0.9} <= set(model.quantiles)
    return RollingConformal() if is_interval and settings.model.rolling_calibration else None


def model_params(model: BacktestModel) -> tuple[dict[str, Any], str]:
    """Extra MLflow params and the run kind for a model."""
    from gridsense.features.build import FEATURE_VERSION
    from gridsense.models.lgbm import LGBMQuantileModel

    if not isinstance(model, LGBMQuantileModel):
        kind = "benchmark" if model.name == "provider_renshare" else "baseline"
        return {}, kind
    params: dict[str, Any] = {f"lgbm_{k}": v for k, v in model.params.items()}
    params.update(
        {
            "quantiles": ",".join(str(q) for q in model.quantiles),
            "feature_version": FEATURE_VERSION,
            "n_features": len(model.feature_columns),
            "features": ",".join(model.feature_columns)[:6000],
            "validation_days": model.validation_days,
            "early_stopping_rounds": model.early_stopping_rounds,
            "refit_full_window": model.refit_full_window,
            "conformal_calibration": model.conformal_calibration,
            "rolling_calibration": calibrator_for(model) is not None,
            "calibration_window_days": settings.model.calibration_window_days,
        }
    )
    return params, "model"


def main() -> None:
    """Command-line entry point: backtest models and log them to MLflow."""
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--models", nargs="+", default=list(BASELINES), choices=MODEL_NAMES)
    parser.add_argument("--target", choices=TARGETS, default="price")
    parser.add_argument("--no-mlflow", action="store_true", help="print results only")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # MLflow prints emoji; Windows consoles are cp1252
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from gridsense.db import get_engine

    engine = get_engine()
    cfg = settings.backtest
    data = load_target(engine, args.target)
    days = select_test_days(data, cfg)
    log.info("%s: test period %s..%s (%d days)", args.target, days[0], days[-1], len(days))
    with keep_awake():
        run_models(args.models, args.target, args.no_mlflow, engine, data, days)


def run_models(
    names: list[str],
    target: str,
    no_mlflow: bool,
    engine: Engine,
    data: pd.DataFrame,
    days: list[date],
) -> None:
    """Backtest each model and log it (CLI helper)."""
    cfg = settings.backtest
    for name in names:
        model = make_model(name, engine, data, days)
        t0 = time.monotonic()
        result = run_backtest(model, data, days, cfg.retrain_every_days, calibrator_for(model))
        result.params, result.kind = model_params(model)
        shown = {k: round(v, 3) for k, v in result.summary.items()}
        log.info("%s: %s (%.0f s)", name, shown, time.monotonic() - t0)
        if not no_mlflow:
            run_id = log_to_mlflow(result, days, cfg, target)
            log.info("%s logged to MLflow run %s", name, run_id)


if __name__ == "__main__":
    main()
