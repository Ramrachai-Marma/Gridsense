"""Training pipeline + registry on synthetic data with a throw-away MLflow store."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
import yaml

from gridsense.config import BacktestConfig, TuningConfig, settings
from gridsense.models import registry, training
from gridsense.models.registry import QuantileModel, config_hash, git_sha, model_input
from tests.unit.test_lgbm import DATA, FAST, TABLE


@pytest.fixture
def mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Local SQLite MLflow + small backtest/tuning windows + fast LightGBM."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path.as_posix()}/m.db")
    monkeypatch.setattr(settings, "gridsense_data_dir", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "backtest", BacktestConfig(min_train_days=120, test_days=7,
                                                             retrain_every_days=7))  # fmt: skip
    monkeypatch.setattr(settings, "tuning", TuningConfig(n_trials=2, window_days=14,
                                                         retrain_every_days=14))  # fmt: skip
    monkeypatch.setattr(settings.model, "lgbm_params", FAST)
    monkeypatch.setattr(settings.model, "early_stopping_rounds", 20)
    monkeypatch.setattr(training, "snapshot", lambda table, target, dataset: "md5-test")
    return tmp_path


def test_train_tune_register(mlflow_store: Path) -> None:
    """Full run: tuned, backtested, SHAP logged, registered with champion then challenger."""
    target = training.Target("price", "gridsense-price", "gridsense-price", "price_training")
    first = training.train(target, TABLE, DATA, tune_first=True)
    assert first["alias"] == "champion" and first["version"] == "1"
    assert first["mae"] < first["baseline_mae"]
    assert 0 < first["coverage_p10_p90"] <= 1
    assert first["top_shap"][0] == "wind_speed_100m_fc"  # the driver of the synthetic price

    client = mlflow.MlflowClient()
    run = client.search_runs(
        [client.get_experiment_by_name("gridsense-price").experiment_id],
        "tags.kind = 'training'",
    )[0]
    tags = run.data.tags
    assert tags["dvc_snapshot_id"] == "md5-test" and tags["feature_version"]
    assert re.fullmatch(r"[0-9a-f]{16}", tags["config_hash"])
    assert tags["git_sha"] != ""
    assert run.data.params["tuned"] == "True"
    assert "backtest_mae" in run.data.metrics and "tuning_best_mae_p50" in run.data.metrics
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert "shap_summary_p50.png" in artifacts
    trials = client.search_runs(
        [run.info.experiment_id], f"tags.mlflow.parentRunId = '{run.info.run_id}'"
    )
    assert len(trials) == 2  # every Optuna trial is a nested run

    second = training.train(target, TABLE, DATA, tune_first=False)
    assert second["alias"] == "challenger" and second["version"] == "2"
    assert registry.alias_version("gridsense-price", "champion") == "1"
    model = registry.load_alias("gridsense-price")
    out = model.predict(model_input(TABLE[TABLE["delivery_date"] == TABLE["delivery_date"].max()]))
    assert list(out.columns) == ["p10", "p50", "p90"]
    assert ((out["p10"] <= out["p50"]) & (out["p50"] <= out["p90"])).all()


def test_snapshot_writes_parquet_and_reads_dvc_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The snapshot id is the md5 DVC writes into the folder's .dvc file."""
    monkeypatch.setattr(settings, "gridsense_data_dir", str(tmp_path))
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        Path(cmd[-1]).with_suffix(".dvc").write_text(
            yaml.safe_dump({"outs": [{"md5": "abc123.dir", "path": "price_training"}]})
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(training.subprocess, "run", fake_run)
    sid = training.snapshot(TABLE, DATA["y"], "price_training")
    assert sid == "abc123.dir"
    assert calls[0][1:4] == ["-m", "dvc", "add"]
    saved = pd.read_parquet(tmp_path / "snapshots" / "price_training" / "training.parquet")
    assert "y" in saved and saved["y"].notna().all()


def test_run_metadata_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """git SHA looks like a commit; config hash is stable, ignores secrets, tracks config."""
    assert re.fullmatch(r"([0-9a-f]{40}(-dirty)?)|unknown", git_sha())
    h = config_hash()
    monkeypatch.setattr(settings, "database_url", "postgresql://other-secret")
    assert config_hash() == h  # secrets are not part of the hash
    monkeypatch.setattr(settings.forecast, "horizon_days", 2)
    assert config_hash() != h


def test_quantile_wrapper_sorts_and_reindexes() -> None:
    """Missing feature columns become NaN; crossing raw outputs are sorted."""

    class Const:
        def __init__(self, v: float) -> None:
            self.v = v

        def predict(self, X: pd.DataFrame) -> list[float]:
            return [self.v] * len(X)

    wrapper = QuantileModel(
        {0.1: Const(5.0), 0.5: Const(1.0), 0.9: Const(3.0)}, ["a", "b"], "price"
    )
    out = wrapper.predict(None, pd.DataFrame({"a": [1.0, 2.0]}))
    assert out.to_dict("list") == {"p10": [1.0, 1.0], "p50": [3.0, 3.0], "p90": [5.0, 5.0]}
