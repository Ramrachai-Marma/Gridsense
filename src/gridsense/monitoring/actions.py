"""Alerts and the retrain trigger: monitoring turned into action (spec Section 18, Step 8.3).

* :func:`send_alert` posts a short message to ``ALERT_WEBHOOK_URL`` (Discord or Slack incoming
  webhook; the payload carries both ``content`` and ``text``). Without a webhook it goes to the
  GitHub issue "GridSense alerts" of the repository (a comment on the open one, or a new issue),
  so GitHub e-mails it to the repository owner (decision #66). A failing channel is logged but
  never fails a job.
* :func:`retrain_reasons` reads a monitor result: the error rule (7-day MAE above
  ``mae_alert_ratio`` x backtest MAE for ``consecutive_days`` days) and the drift rule
  (``retrain_suggested``).
* :func:`decide_retrain` applies the cooldown (``monitoring.retrain_cooldown_days``): no new
  retrain if one succeeded or was triggered within that time, so a lasting alert does not start
  a multi-hour retrain every evening.
* :func:`dispatch_workflow` starts a GitHub workflow (``workflow_dispatch``) with the job's own
  ``GITHUB_TOKEN`` (needs ``actions: write``); dispatch is the one event a GITHUB_TOKEN may start.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Engine, text

from gridsense.config import settings

log = logging.getLogger(__name__)

ALERT_ENV = "ALERT_WEBHOOK_URL"
TARGETS = ("price", "ren_share")
UNITS = {"price": "EUR/MWh", "ren_share": "pp"}
ISSUE_TITLE = "GridSense alerts"
API = "https://api.github.com"
Poster = Callable[[str, dict[str, Any], dict[str, str]], int]
Getter = Callable[[str, dict[str, str]], Any]


def http_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> int:
    """POST JSON; returns the HTTP status (raises on 4xx/5xx and network errors)."""
    data = json.dumps(payload).encode()
    all_headers = {"Content-Type": "application/json", "User-Agent": "gridsense-monitor", **headers}
    req = urllib.request.Request(url, data=data, method="POST", headers=all_headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https URLs
        return int(resp.status)


def http_get(url: str, headers: dict[str, str]) -> Any:
    """GET JSON (raises on 4xx/5xx and network errors)."""
    req = urllib.request.Request(url, headers={"User-Agent": "gridsense-monitor", **headers})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https URLs
        return json.loads(resp.read())


def github() -> tuple[str, dict[str, str]] | None:
    """(repository, API headers) from the job's GITHUB_TOKEN; None outside Actions."""
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not (token and repo):
        return None
    return repo, {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
                  "X-GitHub-Api-Version": "2022-11-28"}  # fmt: skip


def post_issue(message: str, post: Poster = http_post, get: Getter = http_get) -> bool:
    """Comment on the open "GridSense alerts" issue, or open it; False without a token."""
    gh = github()
    if gh is None:
        return False
    repo, headers = gh
    issues = get(f"{API}/repos/{repo}/issues?state=open&per_page=100", headers)
    number = next((i["number"] for i in issues
                   if i.get("title") == ISSUE_TITLE and "pull_request" not in i), None)  # fmt: skip
    if number is None:
        body = (message + "\n\n_Further alerts are added as comments. Close this issue when "
                "handled; the next alert opens a new one._")  # fmt: skip
        post(f"{API}/repos/{repo}/issues", {"title": ISSUE_TITLE, "body": body}, headers)
    else:
        post(f"{API}/repos/{repo}/issues/{number}/comments", {"body": message}, headers)
    return True


def run_url() -> str | None:
    """Link to the current GitHub Actions run (None outside Actions)."""
    repo, run = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_RUN_ID")
    if not (repo and run):
        return None
    return f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run}"


def format_alert(title: str, lines: Iterable[str], url: str | None = None) -> str:
    body = [f"**GridSense: {title}**", *(f"- {line}" for line in lines)]
    if url:
        body.append(url)
    return "\n".join(body)


def send_alert(
    title: str,
    lines: Iterable[str],
    url: str | None = None,
    post: Poster = http_post,
    get: Getter = http_get,
) -> bool:
    """Send an alert (webhook, else GitHub issue); True if it was delivered."""
    message = format_alert(title, lines, url if url is not None else run_url())
    hook = os.environ.get(ALERT_ENV, "").strip()
    try:
        if hook:
            post(hook, {"content": message[:1900], "text": message}, {})
            return True
        if post_issue(message, post, get):
            return True
    except Exception:  # noqa: BLE001 - an alert must never fail the job
        log.exception("alert could not be delivered:\n%s", message)
        return False
    log.info("no %s and no GITHUB_TOKEN, alert only logged:\n%s", ALERT_ENV, message)
    return False


# ---------------------------------------------------------------------------- retrain trigger


def _fmt(value: Any, spec: str = ".1f") -> str:
    return "n/a" if value is None else format(value, spec)


def retrain_reasons(details: dict[str, Any]) -> list[str]:
    """Rules that fired in a monitor result, as readable lines with the metric values."""
    reasons = []
    for target in TARGETS:
        state = details.get(target) or {}
        if state.get("alert"):
            reasons.append(
                f"{target}: 7-day MAE {_fmt(state.get('mae_7d'))} {UNITS[target]} = "
                f"{_fmt(state.get('ratio'), '.2f')}x backtest MAE "
                f"{_fmt(state.get('backtest_mae'))}, degraded {state.get('streak')} days in a row"
            )
    drift = details.get("drift") or {}
    if drift.get("retrain_suggested"):
        reasons.append(
            f"data drift: {_fmt(drift.get('drift_share'), '.0%')} of features drifted "
            f"({drift.get('n_drifted')}/{drift.get('n_columns')}, threshold "
            f"{_fmt(drift.get('threshold'), '.0%')})"
        )
    return reasons


def last_retrain(engine: Engine) -> datetime | None:
    """Start of the latest successful retrain or of the latest triggered one."""
    with engine.connect() as conn:
        value = conn.execute(
            text(
                "SELECT max(started_at) FROM pipeline_runs WHERE "
                "(flow_name = 'retrain' AND status = 'success') "
                "OR (flow_name = 'monitor' AND details -> 'retrain' ->> 'action' = 'trigger' "
                "AND (details -> 'retrain' ->> 'dispatched')::boolean)"
            )
        ).scalar()
    return value


def decide_retrain(
    reasons: list[str], last: datetime | None, now: datetime, cooldown_days: int | None = None
) -> dict[str, Any]:
    """'none' (no rule fired), 'cooldown' (retrained recently) or 'trigger'."""
    days = settings.monitoring.retrain_cooldown_days if cooldown_days is None else cooldown_days
    if not reasons:
        return {"action": "none"}
    out: dict[str, Any] = {"reasons": reasons, "cooldown_days": days}
    if last is not None and now - last < timedelta(days=days):
        until = last + timedelta(days=days)
        return {**out, "action": "cooldown", "last_retrain": last.isoformat(),
                "next_possible": until.isoformat()}  # fmt: skip
    return {**out, "action": "trigger"}


def dispatch_workflow(workflow: str, inputs: dict[str, str], post: Poster = http_post) -> None:
    """Start ``workflow`` on the current branch via the GitHub API (workflow_dispatch)."""
    gh = github()
    if gh is None:
        raise RuntimeError("GITHUB_TOKEN / GITHUB_REPOSITORY missing: cannot start " + workflow)
    repo, headers = gh
    url = f"{API}/repos/{repo}/actions/workflows/{workflow}/dispatches"
    ref = os.environ.get("GITHUB_REF_NAME") or "main"
    status = post(url, {"ref": ref, "inputs": inputs}, headers)
    if status != 204:
        raise RuntimeError(f"dispatch of {workflow} answered HTTP {status}")
