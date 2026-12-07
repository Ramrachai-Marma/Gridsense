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


def test_alert_without_any_channel_is_only_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    post = Recorder()
    assert send_alert("t", ["a"], url="", post=post) is False and post.calls == []


def github_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")


def test_without_webhook_the_alert_opens_the_github_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    """GitHub e-mails new issues and comments to the repository owner."""
    github_env(monkeypatch)
    post = Recorder(201)
    other = [{"number": 3, "title": "something else"},
             {"number": 4, "title": "GridSense alerts", "pull_request": {}}]  # fmt: skip
    assert send_alert("monitor rule fired", ["a"], url="", post=post, get=lambda u, h: other)
    url, payload, headers = post.calls[0]
    assert url == "https://api.github.com/repos/owner/repo/issues"
    assert payload["title"] == "GridSense alerts" and payload["body"].startswith(
        "**GridSense: monitor rule fired**\n- a\n\n_Further alerts"
    )
    assert headers["Authorization"] == "Bearer tok"


def test_later_alerts_comment_on_the_open_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    github_env(monkeypatch)
    post = Recorder(201)
    open_issue = [{"number": 7, "title": "GridSense alerts"}]
    assert send_alert("retrain", ["b"], url="", post=post, get=lambda u, h: open_issue)
    url, payload, _ = post.calls[0]
    assert url == "https://api.github.com/repos/owner/repo/issues/7/comments"
    assert payload == {"body": "**GridSense: retrain**\n- b"}


def test_github_issue_failure_never_fails_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    github_env(monkeypatch)

    def forbidden(url: str, headers: dict[str, str]) -> Any:
        raise OSError("HTTP 403")

    assert send_alert("t", ["a"], post=Recorder(), get=forbidden) is False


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
