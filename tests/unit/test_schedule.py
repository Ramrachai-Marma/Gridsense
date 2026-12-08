"""Berlin run windows of the scheduled jobs vs. GitHub's UTC cron (Step 7.2, decision #53)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from flows.schedule import RunContext, in_window, past, run_context, skip_reason
from gridsense.timeutils import local_tz

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
JOBS = {  # workflow file -> schedule window
    "ingest_forecasts": "ingest_forecasts",
    "forecast_daily": "forecast_daily",
    "ingest_prices": "ingest_prices",
    "monitor": "monitor",
    "retrain": "retrain",
}
WINTER, SUMMER = date(2026, 12, 6), date(2026, 7, 5)  # both Sundays (retrain)
DST_SPRING, DST_AUTUMN = date(2027, 3, 28), date(2026, 10, 25)  # switch days (Sundays)


def berlin(day: date, hh: int, mm: int = 0, ss: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=local_tz()).astimezone(UTC)


def _field(spec: str, top: int) -> list[int]:
    if spec == "*":
        return list(range(top + 1))
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def cron_times(expr: str, day: date) -> list[datetime]:
    """UTC fire times of a 'm h * * dow' cron expression on ``day`` (UTC calendar day)."""
    minute, hour, _, _, dow = expr.split()
    weekday = (day.weekday() + 1) % 7  # cron: Sunday = 0
    if dow != "*" and weekday not in _field(dow, 6):
        return []
    return [datetime(day.year, day.month, day.day, h, m, tzinfo=UTC)
            for h in _field(hour, 23) for m in _field(minute, 59)]  # fmt: skip


def workflow_crons(name: str) -> list[str]:
    doc = yaml.safe_load((WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8"))
    on = doc.get("on", doc.get(True))  # YAML 1.1 reads the key `on` as True
    return [entry["cron"] for entry in on["schedule"]]


@pytest.mark.parametrize("workflow", list(JOBS))
@pytest.mark.parametrize("day", [WINTER, SUMMER, DST_SPRING, DST_AUTUMN])
def test_cron_hits_the_berlin_window_all_year(workflow: str, day: date) -> None:
    """At least two attempts per day fall inside the Berlin window (one may start late)."""
    fires = [t for expr in workflow_crons(workflow) for d in (day - timedelta(days=1), day)
             for t in cron_times(expr, d)]  # fmt: skip
    inside = [t for t in fires if in_window(JOBS[workflow], t)
              and t.astimezone(local_tz()).date() == day]  # fmt: skip
    assert len(inside) >= 2, (workflow, day, [t.astimezone(local_tz()) for t in fires])


def test_ingest_forecasts_attempts_end_before_the_cutoff() -> None:
    for day in (WINTER, SUMMER):
        fires = cron_times(workflow_crons("ingest_forecasts")[0], day)
        times = [t.astimezone(local_tz()) for t in fires if in_window("ingest_forecasts", t)]
        assert times and all((t.hour, t.minute) < (10, 30) for t in times)


def test_ingest_prices_has_attempts_after_give_up_in_both_seasons() -> None:
    """The failure (alert) can only happen if some attempt runs after 16:00 Berlin."""
    for day in (WINTER, SUMMER):
        crons = workflow_crons("ingest_prices")
        late = [t for e in crons for t in cron_times(e, day)
                if in_window("ingest_prices", t) and past("ingest_prices", t)]  # fmt: skip
        early = [t for e in crons for t in cron_times(e, day)
                 if in_window("ingest_prices", t) and not past("ingest_prices", t)]  # fmt: skip
        assert len(early) >= 4 and late


def test_windows_follow_berlin_time_not_utc() -> None:
    # 09:15 UTC is 10:15 in winter (inside) and 11:15 in summer (outside the snapshot window)
    assert in_window("ingest_forecasts", datetime(2026, 12, 1, 9, 15, tzinfo=UTC))
    assert not in_window("ingest_forecasts", datetime(2026, 7, 1, 9, 15, tzinfo=UTC))
    assert in_window("forecast_daily", berlin(WINTER, 10, 40))
    assert not in_window("forecast_daily", berlin(WINTER, 10, 29))


def test_retrain_only_on_sunday() -> None:
    assert in_window("retrain", berlin(WINTER, 3))
    assert not in_window("retrain", berlin(WINTER - timedelta(days=1), 3))
    assert not in_window("retrain", berlin(WINTER, 2))  # before 02:30
    assert not in_window("retrain", berlin(WINTER + timedelta(days=1), 3))  # Monday


@pytest.mark.parametrize(
    ("job", "hour"),
    [("retrain", 9), ("ingest_prices", 20), ("monitor", 23), ("forecast_daily", 18)],
)
def test_late_github_start_still_runs(job: str, hour: int) -> None:
    """GitHub started these jobs 5-8 h late in Dec 2026; a late start must catch up (#59)."""
    assert in_window(job, berlin(WINTER, hour, 42))
    assert in_window(job, berlin(WINTER, 23, 59, 30))


def test_snapshot_never_after_cutoff() -> None:
    """The weather/provider snapshot is the one job that must not catch up after the cutoff."""
    assert not in_window("ingest_forecasts", berlin(WINTER, 15, 24))


def test_give_up_after_four() -> None:
    assert not past("ingest_prices", berlin(WINTER, 15, 59))
    assert past("ingest_prices", berlin(WINTER, 16, 0))
    assert not past("monitor", berlin(WINTER, 23))  # no give_up configured


def test_skip_reason_and_manual_override() -> None:
    late = RunContext(now=berlin(WINTER, 20))
    reason = skip_reason("ingest_forecasts", late)
    assert reason is not None and "07:00-10:30" in reason and "Sun 20:00" in reason
    assert skip_reason("ingest_forecasts", RunContext(now=late.now, manual=True)) is None
    assert skip_reason("forecast_daily", late) is None
    assert late.today == WINTER


def test_run_context_from_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    ctx = run_context("x", ["--now", "2026-12-06T10:15:00+01:00", "--force"])
    assert ctx.now == datetime(2026, 12, 6, 9, 15, tzinfo=UTC)
    assert ctx.force and not ctx.manual
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    assert run_context("x", []).manual
    with pytest.raises(SystemExit):
        run_context("x", ["--now", "2026-12-06T10:15:00"])  # no offset


def test_on_time_trigger_keeps_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """cron-job.org sends workflow_dispatch with scheduled=true: not manual (#61)."""
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    late = run_context("x", ["--scheduled", "--now", "2026-12-06T15:24:00+01:00"])
    assert not late.manual
    assert skip_reason("ingest_forecasts", late) is not None  # snapshot after the cutoff
    on_time = run_context("x", ["--scheduled", "--now", "2026-12-06T08:15:00+01:00"])
    assert skip_reason("ingest_forecasts", on_time) is None
    assert run_context("x", ["--scheduled", "--manual"]).manual  # explicit --manual still wins
