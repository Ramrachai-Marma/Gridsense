"""Training pipeline (spec 11.3 and 17): snapshot -> tune -> backtest -> fit -> SHAP -> register.

    uv run python -m gridsense.models.training --tune      # Optuna (max 50 trials) first
    uv run python -m gridsense.models.training             # use model.lgbm_params as is

Steps of one run (MLflow experiment ``gridsense-price``):

1. Feature table up to the latest complete day (each row built as of its own cutoff) plus the
   target; written to ``data/snapshots/{dataset}/`` and versioned with DVC; the md5 of the DVC
   snapshot is logged as ``dvc_snapshot_id``.
2. Optional Optuna tuning: objective = walk-forward MAE of p50 on the tuning window (the days
   right before the backtest test period, so the test period is never used for tuning). Every
   trial is a nested MLflow run.
3. Walk-forward backtest of the p10/p50/p90 model on the test period (Section 12 metrics,
   predictions Parquet), the same engine as ``make backtest``.
4. Final models fitted on everything known at the next cutoff; SHAP global summary of p50.
5. Registered as ``gridsense-price``; alias ``champion`` if there is none yet, otherwise
   ``challenger`` (the promotion gate decides from Step 7.2 on).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import optuna
import pandas as pd
import shap
import yaml

from gridsense.config import PROJECT_ROOT, settings
from gridsense.evaluation.backtest import (
    BacktestResult,
    run_backtest,
    select_test_days,
)
from gridsense.features.build import FEATURE_COLUMNS, FEATURE_VERSION
from gridsense.models.calibration import RollingConformal
from gridsense.models.lgbm import LGBMQuantileModel
from gridsense.models.registry import (
    CHALLENGER,
    CHAMPION,
    QuantileModel,
    alias_version,
    log_and_register,
    model_input,
    run_metadata,
    set_alias,
    setup_mlflow,
)
from gridsense.system import keep_awake
from gridsense.timeutils import forecast_cutoff

matplotlib.use("Agg")
log = logging.getLogger(__name__)
QUANTILES = (0.1, 0.5, 0.9)
SHAP_SAMPLE_DAYS = 28
TUNED_PARAMS = [
    "learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree",
    "reg_lambda",
]  # fmt: skip


@dataclass(frozen=True)
class Target:
    """What is trained: the target series, its registry name and experiment."""

    name: str  # "price" or "ren_share"
    registered_model: str
    experiment: str
    dataset: str  # snapshot folder name
    params_key: str = "lgbm_params"  # which ModelConfig entry holds its LightGBM parameters

    def params(self) -> dict[str, Any]:
        """LightGBM parameters for this target from the config."""
        return dict(getattr(settings.model, self.params_key))


TARGETS = {
    "price": Target("price", "gridsense-price", "gridsense-price", "price_training"),
    "ren_share": Target(
        "ren_share",
        "gridsense-renshare",
        "gridsense-renshare",
        "renshare_training",
        "renshare_lgbm_params",
    ),  # fmt: skip
}


# ------------------------------------------------------------------------------- 1. snapshot
def snapshot(table: pd.DataFrame, target: pd.Series, dataset: str) -> str:
    """Write features + target to ``data/snapshots/{dataset}/`` and version it with DVC.

    Returns the snapshot id (md5 of the DVC-tracked folder).
    """
    folder = Path(settings.gridsense_data_dir) / "snapshots" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    rows = table.join(target.rename("y"), on="ts_utc", how="inner").dropna(subset=["y"])
    rows.to_parquet(folder / "training.parquet", index=False)
    subprocess.run(
        [sys.executable, "-m", "dvc", "add", "-q", str(folder)], cwd=PROJECT_ROOT, check=True
    )
    meta = yaml.safe_load(folder.with_suffix(".dvc").read_text())
    return str(meta["outs"][0]["md5"])


# ---------------------------------------------------------------------------------- 2. tuning
def search_space(trial: optuna.Trial) -> dict[str, Any]:
    """LightGBM hyper-parameters explored by Optuna (around the spec start values)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def tuning_days(test_days: list[date]) -> list[date]:
    """The ``tuning.window_days`` days right before the first test day."""
    n = settings.tuning.window_days
    return [test_days[0] - timedelta(days=n - i) for i in range(n)]


def tune(
    table: pd.DataFrame, data: pd.DataFrame, days: list[date], base: dict[str, Any]
) -> dict[str, Any]:
    """Optuna search for the p50 model around ``base``; every trial is a nested MLflow run."""
    cfg = settings.tuning

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **search_space(trial)}
        model = LGBMQuantileModel(
            features=table, quantiles=(0.5,), params=params, refit_full_window=False
        )
        result = run_backtest(model, data, days, cfg.retrain_every_days)
        mae = float(result.summary["mae"])
        with mlflow.start_run(run_name=f"trial {trial.number}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.log_metrics({"tuning_mae_p50": mae, "best_iteration_p50":
                                result.fits[-1]["best_iteration_p50"]})  # fmt: skip
        log.info("trial %d: MAE %.3f %s", trial.number, mae, trial.params)
        return mae

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial({k: base[k] for k in TUNED_PARAMS if k in base})  # spec start values
    study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout_minutes * 60)
    mlflow.log_metrics({"tuning_best_mae_p50": study.best_value,
                        "tuning_n_trials": len(study.trials)})  # fmt: skip
    return {**base, **study.best_params}


# ------------------------------------------------------------------------------------ 4. SHAP
def shap_summary(model: LGBMQuantileModel, rows: pd.DataFrame) -> tuple[Any, pd.Series]:
    """SHAP values of the p50 model on ``rows``: (summary figure, mean |SHAP| per feature)."""
    import matplotlib.pyplot as plt

    X = rows[model.feature_columns].astype(float)
    explainer = shap.TreeExplainer(model.models[0.5])
    values = explainer.shap_values(X)
    importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
    plt.figure()
    shap.summary_plot(values, X, show=False, max_display=20)
    fig = plt.gcf()
    fig.suptitle("SHAP summary - p50 model (last 28 days)")
    fig.tight_layout()
    return fig, importance.sort_values(ascending=False)


def top_drivers(model: LGBMQuantileModel, rows: pd.DataFrame, k: int = 5) -> list[str]:
    """The ``k`` features with the largest mean |SHAP| on ``rows`` (per-day drivers)."""
    X = rows[model.feature_columns].astype(float)
    values = shap.TreeExplainer(model.models[0.5]).shap_values(X)
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
    return list(mean_abs.sort_values(ascending=False).index[:k])


# ---------------------------------------------------------------------------------- pipeline
def log_backtest(result: BacktestResult, test_days: list[date], tmp: Path) -> None:
    """Section 12 metrics + predictions Parquet of the walk-forward backtest."""
    mlflow.log_metrics({f"backtest_{k}": float(v) for k, v in result.summary.items()})
    mlflow.log_params({"test_start": test_days[0].isoformat(),
                       "test_end": test_days[-1].isoformat()})  # fmt: skip
    result.predictions.to_parquet(tmp / "backtest_predictions.parquet", index=False)
    result.daily.to_csv(tmp / "backtest_daily.csv", index=False)


def train(
    target: Target,
    table: pd.DataFrame,
    data: pd.DataFrame,
    tune_first: bool,
) -> dict[str, Any]:
    """Run the full pipeline for one target; returns a summary (version, alias, metrics)."""
    setup_mlflow(target.experiment)
    cfg = settings.backtest
    test_days = select_test_days(data, cfg)
    snapshot_id = snapshot(table, data["y"], target.dataset)
    params = target.params()
    with mlflow.start_run(run_name=f"train {target.name} {test_days[-1]}"), \
            tempfile.TemporaryDirectory() as tmp_dir:  # fmt: skip
        tmp = Path(tmp_dir)
        mlflow.set_tags({**run_metadata(FEATURE_VERSION, FEATURE_COLUMNS, snapshot_id),
                         "target": target.name, "kind": "training"})  # fmt: skip
        if tune_first:
            params = tune(table, data, tuning_days(test_days), params)
        mlflow.log_params({f"lgbm_{k}": v for k, v in params.items()})
        mlflow.log_params({"quantiles": ",".join(map(str, QUANTILES)),
                           "feature_version": FEATURE_VERSION, "tuned": tune_first})  # fmt: skip
        (tmp / "features.json").write_text(json.dumps(FEATURE_COLUMNS, indent=1))

        t0 = time.monotonic()
        bt_model = LGBMQuantileModel(table, QUANTILES, f"lgbm_{target.name}", params=params)
        calibrator = RollingConformal() if settings.model.rolling_calibration else None
        result = run_backtest(bt_model, data, test_days, cfg.retrain_every_days, calibrator)
        log_backtest(result, test_days, tmp)
        log.info("backtest %s (%.0f s)", result.summary, time.monotonic() - t0)

        next_day = test_days[-1] + timedelta(days=1)
        known = data.loc[data["available_at"] <= pd.Timestamp(forecast_cutoff(next_day))]
        final = LGBMQuantileModel(table, QUANTILES, f"lgbm_{target.name}", params=params)
        final.fit(known, next_day)
        mlflow.log_params({f"final_{k}": v for k, v in final.last_fit_info.items()})

        recent = table.loc[table["delivery_date"] > test_days[-1] - timedelta(SHAP_SAMPLE_DAYS)]
        fig, importance = shap_summary(final, recent)
        mlflow.log_figure(fig, "shap_summary_p50.png")
        importance.rename("mean_abs_shap").to_csv(tmp / "shap_importance_p50.csv")
        mlflow.log_artifacts(str(tmp), artifact_path="training")

        wrapper = QuantileModel(final.models, final.feature_columns, target.name, final.offsets)
        version = log_and_register(wrapper, target.registered_model, model_input(recent.head(5)))
        alias = CHAMPION if alias_version(target.registered_model, CHAMPION) is None else CHALLENGER
        set_alias(target.registered_model, alias, version)
        mlflow.set_tags({"registered_version": version, "alias": alias})
        return {"version": version, "alias": alias, "snapshot_id": snapshot_id,
                "params": params, **result.summary,
                "top_shap": list(importance.index[:5])}  # fmt: skip


def main() -> None:
    """Command line: train (and optionally tune) the price model."""
    parser = argparse.ArgumentParser(description="Train and register a GridSense model")
    parser.add_argument("--target", choices=list(TARGETS), default="price")
    parser.add_argument("--tune", action="store_true", help="run Optuna first")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # MLflow prints emoji; Windows consoles are cp1252
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from gridsense.db import get_engine
    from gridsense.evaluation.backtest import load_target, training_features

    engine = get_engine()
    data = load_target(engine, args.target)
    days = select_test_days(data, settings.backtest)
    table = training_features(engine, data, days[-1])
    with keep_awake():
        summary = train(TARGETS[args.target], table, data, args.tune)
    log.info("done: %s", summary)


if __name__ == "__main__":
    main()
