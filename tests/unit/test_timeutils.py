"""Tests for time utilities: DST days, UTC/local conversion and the forecast cutoff."""

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from gridsense.timeutils import (
    forecast_cutoff,
    local_day_of,
    slots_for_local_day,
    to_local,
    to_utc,
)

NORMAL_DAY = date(2026, 12, 1)
SPRING_FORWARD = date(2026, 3, 29)  # last Sunday of March: 23 h
FALL_BACK = date(2026, 10, 25)  # last Sunday of October: 25 h


@pytest.mark.parametrize(
    ("day", "n_slots"),
    [(NORMAL_DAY, 96), (SPRING_FORWARD, 92), (FALL_BACK, 100)],
)
def test_slot_count(day: date, n_slots: int) -> None:
    """A local day has 96 slots normally, 92 in spring and 100 in autumn."""
    assert len(slots_for_local_day(day)) == n_slots


@pytest.mark.parametrize("day", [NORMAL_DAY, SPRING_FORWARD, FALL_BACK])
def test_slots_are_utc_contiguous_and_unique(day: date) -> None:
    """Slots are UTC, 15 minutes apart, without gaps or duplicates."""
    slots = slots_for_local_day(day)
    assert all(s.tzinfo == UTC for s in slots)
    assert len(set(slots)) == len(slots)
    assert all(b - a == timedelta(minutes=15) for a, b in zip(slots, slots[1:], strict=False))


def test_normal_winter_day_boundaries() -> None:
    """In winter (UTC+1) local midnight is 23:00 UTC the day before."""
    slots = slots_for_local_day(NORMAL_DAY)
    assert slots[0] == datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
    assert slots[-1] == datetime(2026, 12, 1, 22, 45, tzinfo=UTC)


def test_dst_day_boundaries() -> None:
    """DST days start at the offset of the previous night and end at the new offset."""
    spring = slots_for_local_day(SPRING_FORWARD)
    assert spring[0] == datetime(2026, 3, 28, 23, 0, tzinfo=UTC)  # 00:00 CET
    assert spring[-1] == datetime(2026, 3, 29, 21, 45, tzinfo=UTC)  # 23:45 CEST
    fall = slots_for_local_day(FALL_BACK)
    assert fall[0] == datetime(2026, 10, 24, 22, 0, tzinfo=UTC)  # 00:00 CEST
    assert fall[-1] == datetime(2026, 10, 25, 22, 45, tzinfo=UTC)  # 23:45 CET


def test_hourly_resolution() -> None:
    """With 60-minute resolution a normal day has 24 slots."""
    assert len(slots_for_local_day(NORMAL_DAY, resolution_min=60)) == 24


def test_to_utc_and_to_local_roundtrip() -> None:
    """UTC <-> local conversion keeps the instant and uses the right offset."""
    summer_utc = datetime(2026, 7, 1, 10, 0, tzinfo=UTC)
    local = to_local(summer_utc)
    assert local.hour == 12  # CEST = UTC+2
    assert to_utc(local) == summer_utc
    winter_local = to_local(datetime(2026, 1, 1, 10, 0, tzinfo=UTC))
    assert winter_local.hour == 11  # CET = UTC+1


def test_to_utc_from_other_offset() -> None:
    """Any aware datetime is converted to UTC."""
    dt = datetime(2026, 1, 1, 5, 0, tzinfo=timezone(timedelta(hours=-5)))
    assert to_utc(dt) == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def test_naive_datetime_rejected() -> None:
    """Naive datetimes are rejected instead of silently guessed."""
    with pytest.raises(ValueError):
        to_utc(datetime(2026, 1, 1, 10, 0))
    with pytest.raises(ValueError):
        to_local(datetime(2026, 1, 1, 10, 0))


def test_local_day_of() -> None:
    """23:30 UTC on 30 Nov is already 1 Dec in Berlin."""
    assert local_day_of(datetime(2026, 11, 30, 23, 30, tzinfo=UTC)) == date(2026, 12, 1)


@pytest.mark.parametrize(
    ("target_day", "expected_utc"),
    [
        (date(2026, 12, 1), datetime(2026, 11, 30, 9, 30, tzinfo=UTC)),  # winter
        (date(2026, 7, 2), datetime(2026, 7, 1, 8, 30, tzinfo=UTC)),  # summer
        (date(2026, 3, 30), datetime(2026, 3, 29, 8, 30, tzinfo=UTC)),  # D-1 is DST day (CEST)
        (date(2026, 3, 29), datetime(2026, 3, 28, 9, 30, tzinfo=UTC)),  # D is DST day (CET)
    ],
)
def test_forecast_cutoff(target_day: date, expected_utc: datetime) -> None:
    """Cutoff is D-1 at 10:30 Europe/Berlin, returned in UTC."""
    cutoff = forecast_cutoff(target_day)
    assert cutoff == expected_utc
    assert cutoff.tzinfo == UTC


def test_cutoff_before_target_day() -> None:
    """The cutoff is always before the first slot of the target day."""
    for day in [NORMAL_DAY, SPRING_FORWARD, FALL_BACK]:
        assert forecast_cutoff(day) < slots_for_local_day(day)[0]
