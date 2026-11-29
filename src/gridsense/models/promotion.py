"""Promotion gate and rollback on the MLflow registry (spec Section 17, Step 7.3).

Champion and challenger are compared on the **same** window: the most recent
``promotion.eval_window_days`` delivery days covered by **both** walk-forward backtests
(each training run logs ``training/backtest_predictions.parquet``; both are out-of-sample).
:func:`gridsense.models.registry.promotion_gate` then applies the three rules. The decision
and its reason are logged in MLflow (a ``promotion`` run in ``gridsense-backtests`` and tags on
the challenger version). A promoted challenger takes the ``champion`` alias, the old champion
keeps ``previous_champion``. :func:`rollback` moves ``champion`` back to any version::

    uv run python -m gridsense.models.promotion rollback --target price --version 1
    uv run python -m gridsense.models.promotion gate --target price --version 2 --tests-passed
"""

from __future__ import annotations

import argparse
import getpass
import io
import logging
import sys
import tempfile
from datetime import UTC, date, datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from gridsense.config import settings
from gridsense.evaluation.metrics import coverage, mae
from gridsense.models.registry import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS_CHAMPION,
    GateResult,
    promotion_gate,
    set_alias,
    setup_mlflow,
)

log = logging.getLogger(__name__)
EXPERIMENT = "gridsense-backtests"
PREDICTIONS = "training/backtest_predictions.parquet"


def registered_name(target: str) -> str:
    from gridsense.models.forecast import registered_name as name

    return name(target)


def backtest_predictions(run_id: str) -> pd.DataFrame:
    """Walk-forward predictions logged by a training run."""
    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=PREDICTIONS, dst_path=tmp
        )
        df = pd.read_parquet(path)
    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.date
    return df


def common_window(champion: pd.DataFrame, challenger: pd.DataFrame, days: int) -> list[date]:
    """The most recent ``days`` delivery days scored (actual + p50) in both backtests."""

    def scored(df: pd.DataFrame) -> set[date]:
        ok = df[["actual", "p50"]].notna().all(axis=1)
        return set(df.loc[ok, "delivery_date"])

    shared = sorted(scored(champion) & scored(challenger))
    if not shared:
        raise ValueError("the two backtests share no scored delivery day")
    return shared[-days:]


def window_metrics(preds: pd.DataFrame, days: list[date]) -> dict[str, float]:
    """MAE and P10-P90 coverage over the slots of ``days`` (slots with actual and forecast)."""
    rows = preds[preds["delivery_date"].isin(days)].dropna(subset=["actual", "p50"])
    out = {"mae": mae(rows["actual"], rows["p50"]), "n_slots": float(len(rows))}
    interval = rows.dropna(subset=["p10", "p90"])
    out["coverage"] = (
        coverage(interval["actual"], interval["p10"], interval["p90"])
        if len(interval) else float("nan")
    )  # fmt: skip
    return out


def compare(
    champion: pd.DataFrame, challenger: pd.DataFrame, tests_passed: bool, days: int | None = None
) -> tuple[GateResult, list[date]]:
    """Gate decision of ``challenger`` vs ``champion`` backtest predictions on a shared window."""
    window = common_window(champion, challenger, days or settings.promotion.eval_window_days)
    champ, chall = window_metrics(champion, window), window_metrics(challenger, window)
    if np.isnan(chall["coverage"]):
        chall["coverage"] = -1.0  # no interval -> fails the coverage rule
    return promotion_gate(champ, chall, tests_passed), window


def decide(target: str, version: str, tests_passed: bool) -> dict[str, Any]:
    """Run the gate for challenger ``version`` of ``target``; promote or reject; log it."""
    setup_mlflow(EXPERIMENT)
    client = mlflow.MlflowClient()
    name = registered_name(target)
    champion = client.get_model_version_by_alias(name, CHAMPION)
    challenger = client.get_model_version(name, version)
    if str(champion.version) == str(version):
        return {"decision": "noop", "reason": f"version {version} already champion"}
    result, window = compare(
        backtest_predictions(str(champion.run_id)),
        backtest_predictions(str(challenger.run_id)),
        tests_passed,
    )
    decision = "promoted" if result.promote else "rejected"
    with mlflow.start_run(run_name=f"promotion {name} v{version} vs v{champion.version}"):
        mlflow.set_tags({"kind": "promotion", "target": target, "decision": decision,
                         "reason": result.reason, "champion_version": str(champion.version),
                         "challenger_version": str(version)})  # fmt: skip
        mlflow.log_params({"window_start": str(window[0]), "window_end": str(window[-1]),
                           "window_days": len(window), "tests_passed": tests_passed,
                           **settings.promotion.model_dump()})  # fmt: skip
        mlflow.log_metrics(result.metrics)
    for key, value in (("promotion_decision", decision), ("promotion_reason", result.reason),
                       ("promotion_window", f"{window[0]}..{window[-1]}")):  # fmt: skip
        client.set_model_version_tag(name, str(version), key, value)
    if result.promote:
        set_alias(name, PREVIOUS_CHAMPION, str(champion.version))
        set_alias(name, CHAMPION, str(version))
        client.delete_registered_model_alias(name, CHALLENGER)
    log.info("%s v%s %s: %s", name, version, decision, result.reason)
    return {"decision": decision, "reason": result.reason, "champion": str(champion.version),
            "challenger": str(version), "window": f"{window[0]}..{window[-1]}",
            **{k: round(v, 4) for k, v in result.metrics.items()}}  # fmt: skip


def rollback(target: str, version: str, reason: str = "manual rollback") -> dict[str, str]:
    """Point ``champion`` back to ``version`` and log who/when/why."""
    setup_mlflow(EXPERIMENT)
    client = mlflow.MlflowClient()
    name = registered_name(target)
    client.get_model_version(name, version)  # raises if the version does not exist
    try:
        current = str(client.get_model_version_by_alias(name, CHAMPION).version)
    except mlflow.exceptions.MlflowException:
        current = "none"
    if current == str(version):
        return {"decision": "noop", "champion": current}
    if current != "none":
        set_alias(name, PREVIOUS_CHAMPION, current)
    set_alias(name, CHAMPION, str(version))
    user = getpass.getuser()
    when = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(name, str(version), "rollback", f"{when} by {user}: {reason}")
    with mlflow.start_run(run_name=f"rollback {name} v{current} -> v{version}"):
        mlflow.set_tags({"kind": "rollback", "target": target, "from_version": current,
                         "to_version": str(version), "reason": reason, "user": user})  # fmt: skip
    log.info("%s: champion v%s -> v%s (%s)", name, current, version, reason)
    return {"decision": "rolled back", "from": current, "to": str(version)}


def main(argv: list[str] | None = None) -> None:
    """Command line: ``gate`` or ``rollback``."""
    parser = argparse.ArgumentParser(description="Promotion gate and rollback (spec 17)")
    sub = parser.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("gate", help="run the gate for a challenger version")
    back = sub.add_parser("rollback", help="move the champion alias to a version")
    for p in (gate, back):
        p.add_argument("--target", choices=["price", "ren_share"], default="price")
        p.add_argument("--version", required=True)
    gate.add_argument("--tests-passed", action="store_true")
    back.add_argument("--reason", default="manual rollback")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # MLflow prints emoji; Windows consoles are cp1252
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.command == "gate":
        print(decide(args.target, args.version, args.tests_passed))
    else:
        print(rollback(args.target, args.version, args.reason))


if __name__ == "__main__":
    main()
