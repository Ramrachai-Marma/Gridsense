"""keep_awake sets and clears the Windows execution state (no-op elsewhere)."""

from __future__ import annotations

import sys

import pytest

from gridsense import system


def test_keep_awake_sets_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class Kernel32:
        def SetThreadExecutionState(self, flags: int) -> int:  # noqa: N802 - Win32 name
            calls.append(flags)
            return 1

    class WinDLL:
        kernel32 = Kernel32()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(system.ctypes, "windll", WinDLL(), raising=False)
    with system.keep_awake():
        assert calls == [system.ES_CONTINUOUS | system.ES_SYSTEM_REQUIRED]
    assert calls[-1] == system.ES_CONTINUOUS


def test_keep_awake_noop_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    with system.keep_awake():
        pass
