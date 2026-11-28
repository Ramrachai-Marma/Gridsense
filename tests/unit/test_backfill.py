"""Backfill chunking and resume logic (loaders are fakes; no network, no database)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from flows.backfill import Checkpoint, month_chunks, run_backfill


def test_month_chunks() -> None:
    """Chunks follow calendar months and clip to start/end."""
    assert month_chunks(date(2022, 1, 15), date(2022, 3, 10)) == [
        (date(2022, 1, 15), date(2022, 1, 31)),
        (date(2022, 2, 1), date(2022, 2, 28)),
        (date(2022, 3, 1), date(2022, 3, 10)),
    ]
    assert len(month_chunks(date(2022, 1, 1), date(2026, 11, 28))) == 59


class FakeLoaders(dict):  # type: ignore[type-arg]
    """Loaders that record calls and can fail on a given chunk."""

    def __init__(self, sources: list[str], fail_on: tuple[str, date] | None = None) -> None:
        self.calls: list[tuple[str, date, bool]] = []
        self.fail_on = fail_on
        super().__init__({s: self._make(s) for s in sources})

    def _make(self, source: str):  # type: ignore[no-untyped-def]
        def load(start: date, end: date, refresh: bool) -> int:
            if self.fail_on == (source, start):
                raise ConnectionError("simulated outage")
            self.calls.append((source, start, refresh))
            return 10

        return load


SOURCES = ["prices", "weather"]
START, END, TODAY = date(2026, 8, 1), date(2026, 11, 28), date(2026, 11, 28)


def test_full_run_marks_closed_months(tmp_path: Path) -> None:
    """All chunks load; closed months are checkpointed, the open month is refreshed."""
    cp = Checkpoint.load(tmp_path / "cp.json")
    loaders = FakeLoaders(SOURCES)
    summary = run_backfill(loaders, cp, START, END, TODAY)
    assert summary["loaded"] == 4 * 2 and summary["skipped"] == 0
    assert cp.done == {"prices": "2026-10-31", "weather": "2026-10-31"}
    refreshed = [c for c in loaders.calls if c[2]]
    assert refreshed == [("prices", date(2026, 11, 1), True), ("weather", date(2026, 11, 1), True)]


def test_resume_after_interruption(tmp_path: Path) -> None:
    """Stop halfway (outage in October), restart: finished months are not loaded again."""
    path = tmp_path / "cp.json"
    first = FakeLoaders(SOURCES, fail_on=("prices", date(2026, 10, 1)))
    with pytest.raises(ConnectionError):
        run_backfill(first, Checkpoint.load(path), START, END, TODAY)
    assert Checkpoint.load(path).done == {"prices": "2026-09-30", "weather": "2026-09-30"}

    second = FakeLoaders(SOURCES)
    summary = run_backfill(second, Checkpoint.load(path), START, END, TODAY)
    assert {c[1] for c in second.calls} == {date(2026, 10, 1), date(2026, 11, 1)}
    assert summary["skipped"] == 2 * 2  # Aug + Sep for both sources

    third = FakeLoaders(SOURCES)
    run_backfill(third, Checkpoint.load(path), START, END, TODAY)
    assert [c[1] for c in third.calls] == [date(2026, 11, 1)] * 2  # only the open month


def test_only_selected_sources(tmp_path: Path) -> None:
    """--sources restricts what is loaded."""
    loaders = FakeLoaders(SOURCES)
    run_backfill(loaders, Checkpoint.load(tmp_path / "cp.json"), START, END, TODAY, ["weather"])
    assert {c[0] for c in loaders.calls} == {"weather"}
