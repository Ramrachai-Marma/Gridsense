"""UTC/local time conversion, slots per local day and forecast cutoff (spec Section 9).

Rules:
- All timestamps are stored in UTC. Local time (Europe/Berlin) is used only to define the
  delivery day and for display.
- A local day has 92, 96 or 100 fifteen-minute slots because of daylight saving time.
  Never assume 96; always derive the slots from the local day.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from gridsense.config import settings

SLOT_MINUTES = 15


def local_tz() -> ZoneInfo:
    """Return the market's local time zone (Europe/Berlin by default)."""
    return ZoneInfo(settings.market.timezone)


def _require_aware(dt: datetime) -> None:
    """Raise if ``dt`` has no time zone; naive datetimes are ambiguous."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"naive datetime not allowed, add a time zone: {dt!r}")


def to_utc(dt: datetime) -> datetime:
    """Convert a time-zone-aware datetime to UTC."""
    _require_aware(dt)
    return dt.astimezone(UTC)


def to_local(dt: datetime) -> datetime:
    """Convert a time-zone-aware datetime to the local market time zone."""
    _require_aware(dt)
    return dt.astimezone(local_tz())


def local_midnight_utc(day: date) -> datetime:
    """Return the UTC instant of local midnight at the start of ``day``."""
    return datetime(day.year, day.month, day.day, tzinfo=local_tz()).astimezone(UTC)


def slots_for_local_day(day: date, resolution_min: int = SLOT_MINUTES) -> list[datetime]:
    """Return the UTC start of every slot of the local delivery day ``day``.

    The day runs from local midnight to the next local midnight, so it has 92, 96 or 100
    fifteen-minute slots (23, 24 or 25 hours).
    """
    start = local_midnight_utc(day)
    end = local_midnight_utc(day + timedelta(days=1))
    step = timedelta(minutes=resolution_min)
    n = int((end - start) / step)
    return [start + i * step for i in range(n)]


def local_day_of(ts: datetime) -> date:
    """Return the local delivery day that contains the instant ``ts``."""
    return to_local(ts).date()


def forecast_cutoff(target_day: date) -> datetime:
    """Return the forecast cutoff for delivery day D in UTC: D-1 at the configured local time."""
    d_minus_1 = target_day - timedelta(days=1)
    cutoff_local = datetime.combine(
        d_minus_1, settings.forecast.cutoff_local_time, tzinfo=local_tz()
    )
    return cutoff_local.astimezone(UTC)


def price_available_at(delivery_day: date) -> datetime:
    """When the day-ahead prices of ``delivery_day`` become known (UTC): D-1 after the auction."""
    d_minus_1 = delivery_day - timedelta(days=1)
    published = datetime.combine(
        d_minus_1, settings.market.price_publication_local_time, tzinfo=local_tz()
    )
    return published.astimezone(UTC)
