"""Promotion gate and rollback (spec 17, Step 7.3) against a local SQLite MLflow registry."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from gridsense.models import promotion
from gridsense.models.registry import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS_CHAMPION,
    alias_version,
    clean_mlflow_env,
    clean_secret,
    promotion_gate,
    set_alias,
)

NAME = "gridsense-price"


# ------------------------------------------------------------------- pasted credentials


@pytest.mark.parametrize(
    "raw",
    ["abc123def", "abc123def\n", "  abc123def \r\n", '"abc123def"', "'abc123def'\n",
     "DAGSHUB_TOKEN=abc123def", 'MLFLOW_TRACKING_PASSWORD="abc123def"\n'],
)  # fmt: skip
def test_clean_secret_removes_paste_artefacts(raw: str) -> None:
    assert clean_secret(raw) == "abc123def"


def test_clean_secret_keeps_real_values() -> None:
    uri = "https://dagshub.com/Ramrachai-Marma/Gridsense.mlflow"
    assert clean_secret(uri) == uri
    assert clean_secret("Ramrachai-Marma\n") == "Ramrachai-Marma"
    assert clean_secret("a=b") == "a=b"  # lowercase: not a KEY= prefix


def test_clean_mlflow_env_fixes_variables_in_place(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "Ramrachai-Marma")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "tok3n\n")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    import logging

    monkeypatch.setattr(logging.getLogger("gridsense.models.registry"), "disabled", False)
    with caplog.at_level("WARNING", logger="gridsense.models.registry"):
        assert clean_mlflow_env() == ["MLFLOW_TRACKING_PASSWORD"]
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "tok3n"
    assert "MLFLOW_TRACKING_PASSWORD" in caplog.text and "tok3n" not in caplog.text
    assert clean_mlflow_env() == []  # idempotent


# ------------------------------------------------------------------------------- pure gate


def test_worse_challenger_is_rejected_with_reason() -> None:
    result = promotion_gate({"mae": 20.0, "coverage": 0.80}, {"mae": 25.0, "coverage": 0.80},
                            tests_passed=True)  # fmt: skip
    assert not result.promote
    assert "MAE 25.000 > 19.600 (champion 20.000 - 2%)" in result.reason
    assert result.metrics["mae_limit"] == pytest.approx(19.6)


def test_clearly_better_challenger_is_promoted() -> None:
    result = promotion_gate({"mae": 20.0, "coverage": 0.78}, {"mae": 19.0, "coverage": 0.82},
                            tests_passed=True)  # fmt: skip
    assert result.promote
    assert result.reasons == [
        "MAE 19.000 <= 19.600 (champion 20.000 - 2%)",
        "coverage 0.820 within 0.80 +/- 0.05",
        "tests passed",
    ]


@pytest.mark.parametrize(
    ("challenger", "tests", "fragment"),
    [
        ({"mae": 19.7, "coverage": 0.80}, True, "MAE 19.700 > 19.600"),  # only 1.5 % better
        ({"mae": 15.0, "coverage": 0.70}, True, "coverage 0.700 outside"),
        ({"mae": 15.0, "coverage": 0.80}, False, "tests failed or not run"),
    ],
)
def test_each_rule_can_reject(challenger: dict[str, float], tests: bool, fragment: str) -> None:
    result = promotion_gate({"mae": 20.0, "coverage": 0.80}, challenger, tests)
    assert not result.promote and fragment in result.reason


# --------------------------------------------------------------------- same-window comparison


def backtest(first: date, days: int, error: float, width: float = 10.0) -> pd.DataFrame:
    """Hourly toy backtest: actual 100, p50 off by ``error``, symmetric interval.

    The interval misses the actual in 5 of 24 hours, so coverage is 19/24 = 0.79 (near the
    0.80 target, as a calibrated model would be).
    """
    rows = []
    for i in range(days):
        day = first + timedelta(days=i)
        for h in range(24):
            ts = pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=h)
            sign = 1 if h % 2 else -1
            p50 = 100.0 + sign * error
            miss = h % 5 == 0  # interval shifted away from the actual
            low = p50 + error + 1 if miss else p50 - width
            rows.append({"ts_utc": ts, "delivery_date": day, "actual": 100.0, "p50": p50,
                         "p10": low, "p90": low + 2 * width})  # fmt: skip
    return pd.DataFrame(rows)


def test_compare_uses_the_most_recent_shared_window() -> None:
    champion = backtest(date(2026, 6, 1), 60, error=4.0)  # ends 2026-07-30
    challenger = backtest(date(2026, 6, 8), 60, error=8.0)  # ends 2026-08-06
    result, window = promotion.compare(champion, challenger, tests_passed=True, days=28)
    assert window[0] == date(2026, 7, 3) and window[-1] == date(2026, 7, 30)
    assert result.metrics["champion_mae"] == pytest.approx(4.0)
    assert result.metrics["challenger_mae"] == pytest.approx(8.0)
    assert not result.promote


def test_compare_needs_overlap() -> None:
    with pytest.raises(ValueError, match="share no scored"):
        promotion.compare(backtest(date(2026, 1, 1), 5, 1.0), backtest(date(2026, 3, 1), 5, 1.0),
                          tests_passed=True)  # fmt: skip


def test_point_forecast_without_interval_fails_coverage() -> None:
    chall = backtest(date(2026, 6, 1), 30, error=1.0).assign(p10=np.nan, p90=np.nan)
    result, _ = promotion.compare(backtest(date(2026, 6, 1), 30, error=4.0), chall, True)
    assert not result.promote and "coverage -1.000 outside" in result.reason


# --------------------------------------------------------------- registry: decide + rollback


class Echo(mlflow.pyfunc.PythonModel):  # type: ignore[misc]
    def predict(self, context: object, model_input: pd.DataFrame) -> pd.DataFrame:
        return model_input


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> mlflow.MlflowClient:
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path.as_posix()}/m.db")
    monkeypatch.setattr("gridsense.models.promotion.setup_mlflow",
                        lambda exp: mlflow.set_experiment(exp))  # fmt: skip
    return mlflow.MlflowClient()


def register(tmp: Path, preds: pd.DataFrame, alias: str) -> str:
    """A training run with backtest predictions, registered under ``alias``."""
    folder = tmp / f"run_{alias}_{len(list(tmp.glob('run_*')))}"
    folder.mkdir()
    preds.to_parquet(folder / "backtest_predictions.parquet", index=False)
    mlflow.set_experiment("gridsense-price")
    with mlflow.start_run():
        mlflow.log_artifact(str(folder / "backtest_predictions.parquet"), artifact_path="training")
        info = mlflow.pyfunc.log_model(name="model", python_model=Echo(),
                                       registered_model_name=NAME)  # fmt: skip
    version = str(info.registered_model_version)
    set_alias(NAME, alias, version)
    return version


def test_decide_rejects_worse_challenger_and_logs_reason(
    registry: mlflow.MlflowClient, tmp_path: Path
) -> None:
    v1 = register(tmp_path, backtest(date(2026, 6, 1), 40, error=4.0), CHAMPION)
    v2 = register(tmp_path, backtest(date(2026, 6, 8), 40, error=9.0), CHALLENGER)  # worse
    out = promotion.decide("price", v2, tests_passed=True)
    assert out["decision"] == "rejected" and "MAE 9.000 > 3.920" in out["reason"]
    assert alias_version(NAME, CHAMPION) == v1  # champion unchanged
    tags = registry.get_model_version(NAME, v2).tags
    assert tags["promotion_decision"] == "rejected" and "MAE 9.000" in tags["promotion_reason"]
    runs = mlflow.search_runs(experiment_names=["gridsense-backtests"],
                              filter_string="tags.kind = 'promotion'")  # fmt: skip
    assert len(runs) == 1
    assert runs["tags.decision"].iloc[0] == "rejected"
    assert "MAE 9.000" in runs["tags.reason"].iloc[0]
    assert runs["metrics.challenger_mae"].iloc[0] == pytest.approx(9.0)


def test_decide_promotes_and_rollback_restores(
    registry: mlflow.MlflowClient, tmp_path: Path
) -> None:
    v1 = register(tmp_path, backtest(date(2026, 6, 1), 40, error=4.0), CHAMPION)
    v2 = register(tmp_path, backtest(date(2026, 6, 8), 40, error=2.0), CHALLENGER)  # better
    out = promotion.decide("price", v2, tests_passed=True)
    assert out["decision"] == "promoted"
    assert alias_version(NAME, CHAMPION) == v2
    assert alias_version(NAME, PREVIOUS_CHAMPION) == v1
    assert alias_version(NAME, CHALLENGER) is None
    assert promotion.decide("price", v2, True)["decision"] == "noop"

    back = promotion.rollback("price", v1, reason="test rollback")
    assert back == {"decision": "rolled back", "from": v2, "to": v1}
    assert alias_version(NAME, CHAMPION) == v1
    assert alias_version(NAME, PREVIOUS_CHAMPION) == v2
    assert "test rollback" in registry.get_model_version(NAME, v1).tags["rollback"]
    assert promotion.rollback("price", v1)["decision"] == "noop"
    with pytest.raises(mlflow.exceptions.MlflowException):
        promotion.rollback("price", "99")


def test_command_line(registry: mlflow.MlflowClient, tmp_path: Path,
                      capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    v1 = register(tmp_path, backtest(date(2026, 6, 1), 40, error=4.0), CHAMPION)
    v2 = register(tmp_path, backtest(date(2026, 6, 1), 40, error=5.0), CHALLENGER)
    promotion.main(["gate", "--target", "price", "--version", v2])  # tests not passed
    assert "rejected" in capsys.readouterr().out
    promotion.main(["rollback", "--target", "price", "--version", v2, "--reason", "demo"])
    assert alias_version(NAME, CHAMPION) == v2 and v1 != v2
