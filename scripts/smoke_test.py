"""Post-deploy smoke test for the Render API (Step 7.6, decision #62).

Polls ``GET /api/v1/health`` until it returns 200 *and* reports the expected commit in
``version``, then exits 0. A free Render service may be asleep (cold start up to a minute) and
a Docker build on the free plan takes several minutes, so connection errors, timeouts, 502/503
from the platform and an older ``version`` are all retried until ``--timeout``::

    uv run python scripts/smoke_test.py --url https://gridsense-api-du5t.onrender.com \
        --expect-version 717f293...

Only the URL and HTTP status are printed, never headers or secrets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

HEALTH_PATH = "/api/v1/health"


@dataclass(frozen=True)
class Probe:
    """One health call: HTTP status (0 = no answer) and the parsed body (if JSON)."""

    status: int
    body: dict[str, object] | None
    error: str = ""


Fetch = Callable[[str, float], Probe]


def fetch(url: str, timeout: float) -> Probe:
    """GET ``url``; never raises."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (https URL)
            raw = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return Probe(0, None, type(exc).__name__)
    try:
        body = json.loads(raw)
    except ValueError:
        return Probe(status, None, "not JSON")
    return Probe(status, body if isinstance(body, dict) else None)


def matches(version: object, expected: str) -> bool:
    """True if the running ``version`` is the expected commit (full or short SHA)."""
    if not expected:
        return True
    if not isinstance(version, str) or len(version) < 7:
        return False
    return expected.startswith(version) or version.startswith(expected)


def wait_healthy(
    base_url: str,
    expected_version: str = "",
    timeout: float = 1200.0,
    interval: float = 20.0,
    request_timeout: float = 90.0,
    get: Fetch = fetch,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Probe:
    """Poll until healthy with the expected version; raises TimeoutError otherwise."""
    url = base_url.rstrip("/") + HEALTH_PATH
    deadline = clock() + timeout
    attempt = 0
    while True:
        attempt += 1
        probe = get(url, request_timeout)
        version = (probe.body or {}).get("version")
        if probe.status == 200 and matches(version, expected_version):
            print(f"attempt {attempt}: 200, version {version} -> healthy", flush=True)
            return probe
        why = probe.error or f"HTTP {probe.status}"
        if probe.status == 200:
            why = f"still version {version}, waiting for {expected_version[:12]}"
        print(f"attempt {attempt}: {why}", flush=True)
        if clock() + interval > deadline:
            raise TimeoutError(f"{url} not healthy with version {expected_version[:12]} "
                               f"after {timeout:.0f} s (last: {why})")  # fmt: skip
        sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wait for the deployed API to be healthy")
    parser.add_argument("--url", required=True, help="base URL of the API")
    parser.add_argument("--expect-version", default="", help="commit SHA that must be live")
    parser.add_argument("--timeout", type=float, default=1200.0, help="seconds (default 1200)")
    parser.add_argument("--interval", type=float, default=20.0, help="seconds between attempts")
    args = parser.parse_args(argv)
    try:
        wait_healthy(args.url, args.expect_version, args.timeout, args.interval,
                     get=fetch, sleep=time.sleep)  # fmt: skip
    except TimeoutError as exc:
        print(f"::error title=smoke test failed::{exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
