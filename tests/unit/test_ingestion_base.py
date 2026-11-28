"""Tests for the base API client using mocked HTTP responses (no network)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from gridsense.ingestion.base import (
    ApiClient,
    ApiError,
    RateLimiter,
    RetryableError,
    params_hash,
    parse_retry_after,
)

BODY = {"unix_seconds": [1], "price": [50.0], "license": "CC BY 4.0"}


class FakeClock:
    """Deterministic clock; ``sleep`` advances time and records the durations."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    clock: FakeClock,
    max_calls: int = 2,
) -> ApiClient:
    """ApiClient with a mock transport, fake clock and temp cache folder."""
    return ApiClient(
        source="energy_charts",
        base_url="https://api.example.test",
        max_calls_per_minute=max_calls,
        data_dir=tmp_path,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        limiter=RateLimiter(max_calls, clock=clock, sleep=clock.sleep),
    )


def sequence(
    *responses: httpx.Response,
) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    """Handler that returns ``responses`` in order and records the requests."""
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    return handler, seen


# --------------------------------------------------------------------------- limiter
def test_rate_limiter_blocks_third_call_in_window() -> None:
    """With 2 calls/min the third call waits until the first is 60 s old."""
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock, sleep=clock.sleep)
    assert limiter.acquire("/price") == 0
    clock.now = 10
    assert limiter.acquire("/price") == 0
    assert limiter.acquire("/price") == pytest.approx(50)  # 60 - 10
    assert clock.now == pytest.approx(60)


def test_rate_limiter_is_per_endpoint() -> None:
    """Different endpoints have separate budgets."""
    clock = FakeClock()
    limiter = RateLimiter(1, clock=clock, sleep=clock.sleep)
    limiter.acquire("/price")
    assert limiter.acquire("/public_power") == 0
    assert clock.sleeps == []


def test_rate_limiter_rejects_zero() -> None:
    """A limit below 1 is a configuration error."""
    with pytest.raises(ValueError):
        RateLimiter(0)


# --------------------------------------------------------------------------- retries
def test_429_honours_retry_after(tmp_path: Path) -> None:
    """HTTP 429 with Retry-After: 7 waits 7 s, then succeeds."""
    clock = FakeClock()
    handler, seen = sequence(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(200, json=BODY),
    )
    client = make_client(tmp_path, handler, clock, max_calls=100)
    resp = client.get("/v2/price", {"bzn": "DE-LU"})
    assert resp.data == BODY
    assert len(seen) == 2
    assert clock.sleeps == [7.0]


def test_429_without_header_uses_exponential_backoff(tmp_path: Path) -> None:
    """Without Retry-After the waits grow 1, 2, 4 s."""
    clock = FakeClock()
    handler, _ = sequence(
        httpx.Response(429),
        httpx.Response(503),
        httpx.Response(429),
        httpx.Response(200, json=BODY),
    )
    client = make_client(tmp_path, handler, clock, max_calls=100)
    client.get("/v2/price", {"bzn": "DE-LU"})
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_network_error_is_retried(tmp_path: Path) -> None:
    """Transport errors are retried."""
    clock = FakeClock()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json=BODY)

    client = make_client(tmp_path, handler, clock, max_calls=100)
    assert client.get("/v2/price", {"bzn": "DE-LU"}).data == BODY
    assert calls["n"] == 2


def test_retries_exhausted_raises(tmp_path: Path) -> None:
    """After max_attempts the last retryable error is raised."""
    clock = FakeClock()
    handler, seen = sequence(*[httpx.Response(429, headers={"Retry-After": "1"})] * 6)
    client = make_client(tmp_path, handler, clock, max_calls=100)
    with pytest.raises(RetryableError) as info:
        client.get("/v2/price", {"bzn": "DE-LU"})
    assert info.value.status == 429
    assert len(seen) == 6


def test_client_error_not_retried(tmp_path: Path) -> None:
    """A 404 fails immediately without retries."""
    clock = FakeClock()
    handler, seen = sequence(httpx.Response(404, text="not found"))
    client = make_client(tmp_path, handler, clock, max_calls=100)
    with pytest.raises(ApiError) as info:
        client.get("/v2/price", {"bzn": "XX"})
    assert info.value.status == 404
    assert len(seen) == 1
    assert clock.sleeps == []


def test_retries_respect_rate_limit(tmp_path: Path) -> None:
    """Retries also go through the rate limiter (2 calls/min)."""
    clock = FakeClock()
    handler, _ = sequence(
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(200, json=BODY),
    )
    client = make_client(tmp_path, handler, clock, max_calls=2)
    client.get("/v2/price", {"bzn": "DE-LU"})
    # third HTTP call must wait for the 60 s window: 1 + 1 + 58
    assert sum(clock.sleeps) == pytest.approx(60)


# --------------------------------------------------------------------------- cache
def test_cache_layout_and_reuse(tmp_path: Path) -> None:
    """Responses are cached under data/raw/{source}/{endpoint}/YYYY/MM and reused."""
    clock = FakeClock()
    handler, seen = sequence(httpx.Response(200, json=BODY), httpx.Response(200, json=BODY))
    client = make_client(tmp_path, handler, clock)
    params = {"bzn": "DE-LU", "start": "2026-11-01", "end": "2026-11-07"}

    first = client.get("/v2/price", params)
    assert not first.from_cache
    rel = first.storage_path.relative_to(tmp_path)
    now = datetime.now(UTC)
    assert rel.parts[:3] == ("raw", "energy_charts", "v2_price")
    assert rel.parts[3] in {f"{now:%Y}", f"{now - timedelta(days=1):%Y}"}
    assert rel.name.endswith(f"_{params_hash('/v2/price', params)}.json")
    saved = json.loads(first.storage_path.read_text())
    assert saved["params"] == params and saved["body"] == BODY

    second = client.get("/v2/price", params)
    assert second.from_cache and second.data == BODY
    assert len(seen) == 1  # no second HTTP call

    third = client.get("/v2/price", params, refresh=True)
    assert not third.from_cache
    assert len(seen) == 2


def test_cache_key_depends_on_params() -> None:
    """Different parameters give different cache keys; order does not matter."""
    a = params_hash("/v2/price", {"start": "1", "end": "2"})
    assert a == params_hash("/v2/price", {"end": "2", "start": "1"})
    assert a != params_hash("/v2/price", {"start": "1", "end": "3"})


def test_license_extracted(tmp_path: Path) -> None:
    """The license field of the body is returned."""
    clock = FakeClock()
    handler, _ = sequence(httpx.Response(200, json=BODY))
    client = make_client(tmp_path, handler, clock)
    assert client.get("/v2/price", {"bzn": "DE-LU"}).license == "CC BY 4.0"


# --------------------------------------------------------------------------- helpers
def test_parse_retry_after() -> None:
    """Retry-After accepts seconds or an HTTP date."""
    assert parse_retry_after("30") == 30.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("garbage") is None
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    assert parse_retry_after("Sat, 28 Nov 2026 12:00:45 GMT", now=now) == 45.0


def test_default_license_when_body_has_none(tmp_path: Path) -> None:
    """Sources without a license field (Open-Meteo) use the documented default."""
    clock = FakeClock()
    handler, _ = sequence(httpx.Response(200, json=[{"x": 1}]))
    client = make_client(tmp_path, handler, clock)
    client.default_license = "CC BY 4.0 (Open-Meteo.com)"
    assert client.get("/v1/forecast", {"a": 1}).license == "CC BY 4.0 (Open-Meteo.com)"
