"""Keep ``weather_forecast`` small: delete the rows no feature will ever read (decision #70).

Features of delivery day D read only slots of D, and per (slot, location, variable) only the
latest issue at or before the cutoff of D (``features/build.py``). Once that cutoff has passed,
everything else for D is dead weight: earlier snapshots of the same day, snapshots issued after
the cutoff (the snapshot taken on D itself covers D as well), and variables that are not
features. With up to five snapshots a day of 6 variables x 3 days, that is ~95 % of what the
daily ingest stores (37k rows on 2026-12-08 vs ~2.3k read).

Pruning a day whose cutoff has passed never changes its features, so backtests, retraining and
drift reports give the same result before and after. Days whose cutoff is still ahead are left
alone: a later snapshot may still become the one that is read.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

from sqlalchemy import Engine, text

from gridsense.features.build import WEATHER_FEATURES
from gridsense.timeutils import forecast_cutoff, local_day_of, local_midnight_utc

log = logging.getLogger(__name__)

PRUNE_LOOKBACK_DAYS = 30  # each run re-checks this many days; a missed run is caught up
# Every forecast of day D is issued at most this many days before D (live snapshots cover
# ``weather.forecast_days`` days, history uses a 2-day lead). The primary key starts with
# issue_time_utc, so bounding the issue time keeps the query on the index instead of a scan
# of the whole table. Older rows are never deleted: they cannot supersede a newer issue.
ISSUE_LOOKBACK_DAYS = 4

_DELETE = text(
    """
    WITH day_rows AS (
      SELECT issue_time_utc, ts_utc, location, variable,
             max(issue_time_utc) FILTER (WHERE issue_time_utc <= :cutoff)
               OVER (PARTITION BY ts_utc, location, variable) AS read_issue
      FROM weather_forecast
      WHERE issue_time_utc >= :issued_from AND ts_utc >= :start AND ts_utc < :end
    )
    DELETE FROM weather_forecast w
    USING day_rows d
    WHERE w.issue_time_utc = d.issue_time_utc AND w.ts_utc = d.ts_utc
      AND w.location = d.location AND w.variable = d.variable
      AND (NOT (d.variable = ANY(:variables))
           OR d.issue_time_utc > :cutoff
           OR d.issue_time_utc < d.read_issue)
    """
)


def prune_day(engine: Engine, day: date) -> int:
    """Delete the unread weather rows of delivery ``day`` (its cutoff must have passed)."""
    start = local_midnight_utc(day)
    params = {
        "start": start,
        "end": local_midnight_utc(day + timedelta(days=1)),
        "issued_from": start - timedelta(days=ISSUE_LOOKBACK_DAYS),
        "cutoff": forecast_cutoff(day),
        "variables": list(WEATHER_FEATURES.values()),
    }
    with engine.begin() as conn:
        return int(conn.execute(_DELETE, params).rowcount or 0)


def prune_weather(engine: Engine, now: datetime, days: int = PRUNE_LOOKBACK_DAYS) -> int:
    """Prune every delivery day of the last ``days`` days whose cutoff is at or before ``now``."""
    last = local_day_of(now) + timedelta(days=1)  # tomorrow: its cutoff is today
    total = 0
    for back in range(days + 1):
        day = last - timedelta(days=back)
        if forecast_cutoff(day) <= now:
            total += prune_day(engine, day)
    log.info("weather_forecast: %d unread rows deleted", total)
    return total
