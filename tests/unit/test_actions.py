"""Alerts and the retrain decision (Step 8.3). No network: the HTTP post is faked."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gridsense.monitoring.actions import (
    decide_retrain,
    dispatch_workflow,
    format_alert,
    retrain_reasons,
    send_alert,
)

NOW = datetime(2026, 12, 7, 16, 10, tzinfo=UTC)
ALERTING = {"mae_7d": 160.7, "ratio": 5.8, "backtest_mae": 27.71, "streak": 4, "alert": True}


class Recorder:
    def __init__(self, status: int = 204) -> None:
        self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.status = status

    def __call__(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> int:
        self.calls.append((url, payload, headers))
        return self.status


def test_reasons_carry_the_metric_values() -> None:
    details = {"price": ALERTING, "ren_share": {"alert": False},
               "drift": {"retrain_suggested": True, "drift_share": 0.31, "n_drifted": 8,
                         "n_columns": 26, "threshold": 0.3}}  # fmt: skip
    assert retrain_reasons(details) == [
        "price: 7-day MAE 160.7 EUR/MWh = 5.80x backtest MAE 27.7, degraded 4 days in a row",
        "data drift: 31% of features drifted (8/26, threshold 30%)",
    ]
    assert retrain_reasons({"price": {"alert": False}, "drift": {}}) == []


def test_cooldown_blocks_a_second_retrain() -> None:
    assert decide_retrain([], None, NOW) == {"action": "none"}
    assert decide_retrain(["x"], None, NOW, 7)["action"] == "trigger"
    recent = decide_retrain(["x"], NOW - timedelta(days=2), NOW, 7)
    assert recent["action"] == "cooldown" and recent["next_possible"].startswith("2026-12-12")
    assert decide_retrain(["x"], NOW - timedelta(days=7), NOW, 7)["action"] == "trigger"


def test_alert_without_webhook_is_only_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    post = Recorder()
    assert send_alert("t", ["a"], url="", post=post) is False and post.calls == []


def test_alert_goes_to_discord_and_slack_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALERT_WEBHOOK_URL", " https://hooks.example/abc \n")
    post = Recorder()
    assert send_alert("monitor rule fired", ["a", "b"], url="https://run/1", post=post)
    url, payload, _ = post.calls[0]
    assert url == "https://hooks.example/abc"
    assert (
        payload["content"]
        == payload["text"]
        == "**GridSense: monitor rule fired**\n- a\n- b\nhttps://run/1"
    )


def test_broken_webhook_never_fails_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example/abc")

    def boom(url: str, payload: dict[str, Any], headers: dict[str, str]) -> int:
        raise OSError("connection refused")

    assert send_alert("t", ["a"], post=boom) is False


def test_dispatch_uses_the_job_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    post = Recorder()
    dispatch_workflow("retrain.yml", {"force": "true", "reason": "r"}, post=post)
    url, payload, headers = post.calls[0]
    assert url == "https://api.github.com/repos/owner/repo/actions/workflows/retrain.yml/dispatches"
    assert payload == {"ref": "main", "inputs": {"force": "true", "reason": "r"}}
    assert headers["Authorization"] == "Bearer tok"
    with pytest.raises(RuntimeError, match="HTTP 403"):
        dispatch_workflow("retrain.yml", {}, post=Recorder(403))
    monkeypatch.delenv("GITHUB_TOKEN")
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        dispatch_workflow("retrain.yml", {}, post=post)


def test_format_alert_without_link() -> None:
    assert format_alert("x", ["y"]) == "**GridSense: x**\n- y"
