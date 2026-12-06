"""Post-deploy smoke test (Step 7.6): cold start, old version, timeout. No network."""

from __future__ import annotations

import pytest

from scripts.smoke_test import Probe, main, matches, wait_healthy

SHA = "717f293c0ffee0000000000000000000000000aa"


class Fake:
    """Answers from a script of probes and a fake clock that advances on sleep."""

    def __init__(self, probes: list[Probe]) -> None:
        self.probes = probes
        self.now = 0.0
        self.urls: list[str] = []

    def get(self, url: str, timeout: float) -> Probe:
        self.urls.append(url)
        return self.probes.pop(0) if len(self.probes) > 1 else self.probes[0]

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def clock(self) -> float:
        return self.now


def run(fake: Fake, expected: str = SHA, timeout: float = 300.0) -> Probe:
    return wait_healthy("https://api.example.org/", expected, timeout=timeout, interval=20,
                        get=fake.get, sleep=fake.sleep, clock=fake.clock)  # fmt: skip


def test_cold_start_then_new_version() -> None:
    fake = Fake([Probe(0, None, "TimeoutError"), Probe(502, None, "not JSON"),
                 Probe(200, {"version": "0ld0ld0ld"}), Probe(200, {"version": SHA})])  # fmt: skip
    assert run(fake).body == {"version": SHA}
    assert fake.urls[0] == "https://api.example.org/api/v1/health" and len(fake.urls) == 4


def test_old_version_until_timeout_fails() -> None:
    fake = Fake([Probe(200, {"version": "0ld0ld0ld"})])
    with pytest.raises(TimeoutError, match="still version 0ld0ld0ld"):
        run(fake, timeout=100)
    assert len(fake.urls) == 6  # t = 0, 20, ..., 100 (the deadline)


def test_degraded_api_is_not_healthy() -> None:
    fake = Fake([Probe(503, {"status": "degraded", "version": SHA})])
    with pytest.raises(TimeoutError, match="HTTP 503"):
        run(fake, timeout=40)


@pytest.mark.parametrize(
    ("version", "expected", "ok"),
    [(SHA, SHA, True), (SHA[:7], SHA, True), (SHA, SHA[:7], True), ("dev", SHA, False),
     (None, SHA, False), ("abcdef0123", SHA, False), ("anything", "", True)],
)  # fmt: skip
def test_version_matching(version: object, expected: str, ok: bool) -> None:
    assert matches(version, expected) is ok


def test_main_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("scripts.smoke_test.fetch", lambda url, t: Probe(0, None, "URLError"))
    monkeypatch.setattr("scripts.smoke_test.time.sleep", lambda s: None)
    assert main(["--url", "https://x.example", "--timeout", "0", "--interval", "1"]) == 1
    assert "::error title=smoke test failed::" in capsys.readouterr().out
