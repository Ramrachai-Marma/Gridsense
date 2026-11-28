"""Base HTTP client: per-endpoint rate limiter, retries, raw response cache and audit log.

Every external source client (Energy-Charts, SMARD, Open-Meteo) uses :class:`ApiClient`:

- **Rate limiter** - at most ``max_calls_per_minute`` calls per endpoint in any 60 s window.
- **Retries** - HTTP 429, 5xx and network errors are retried with exponential backoff; on 429
  the ``Retry-After`` header is honoured.
- **Raw cache** - every successful response body is saved as JSON under
  ``{data_dir}/raw/{source}/{endpoint}/{YYYY}/{MM}/{fetch_ts}_{params_hash}.json`` and is
  reused for the same endpoint + parameters unless ``refresh=True``.
- **Audit log** - every HTTP call is written to ``raw_api_responses`` with its license.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, text
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
)

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
JsonParams = Mapping[str, str | int | float]


class ApiError(RuntimeError):
    """A request failed and will not be retried (or retries were exhausted)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RetryableError(ApiError):
    """A request failed in a way that may succeed later (429, 5xx, network)."""

    def __init__(self, message: str, status: int | None, retry_after: float | None) -> None:
        super().__init__(message, status)
        self.retry_after = retry_after


@dataclass(frozen=True)
class ApiResponse:
    """Result of :meth:`ApiClient.get`."""

    data: Any
    storage_path: Path
    from_cache: bool
    license: str | None
    fetched_at: datetime


class RateLimiter:
    """Sliding-window limiter: at most ``max_calls`` per ``period`` seconds per key."""

    def __init__(
        self,
        max_calls: int,
        period: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be >= 1")
        self.max_calls = max_calls
        self.period = period
        self._clock = clock
        self._sleep = sleep
        self._calls: dict[str, deque[float]] = {}

    def acquire(self, key: str) -> float:
        """Block until a call for ``key`` is allowed; return the seconds waited."""
        calls = self._calls.setdefault(key, deque())
        waited = 0.0
        while True:
            now = self._clock()
            while calls and now - calls[0] >= self.period:
                calls.popleft()
            if len(calls) < self.max_calls:
                calls.append(now)
                return waited
            wait = self.period - (now - calls[0])
            log.info("rate limit for %s: waiting %.1f s", key, wait)
            self._sleep(wait)
            waited += wait


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Parse a Retry-After header (seconds or HTTP date) into seconds; None if absent/invalid."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


def params_hash(endpoint: str, params: JsonParams) -> str:
    """Stable short hash of endpoint + sorted parameters (the cache key)."""
    canonical = json.dumps({"endpoint": endpoint, "params": dict(params)}, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class ApiClient:
    """Rate-limited, retrying, caching HTTP client for one data source."""

    def __init__(
        self,
        source: str,
        base_url: str,
        max_calls_per_minute: int,
        data_dir: Path | str,
        engine: Engine | None = None,
        http: httpx.Client | None = None,
        max_attempts: int = 6,
        backoff_base: float = 2.0,
        backoff_max: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        limiter: RateLimiter | None = None,
        timeout: float = 60.0,
        default_license: str | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.source = source
        self._clock = clock
        self.default_license = default_license
        self.base_url = base_url.rstrip("/")
        self.data_dir = Path(data_dir)
        self.engine = engine
        self.http = http or httpx.Client(timeout=timeout, follow_redirects=True)
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self._sleep = sleep
        self.limiter = limiter or RateLimiter(max_calls_per_minute, sleep=sleep)

    # ----------------------------------------------------------------- cache
    def _endpoint_dir(self, endpoint: str) -> Path:
        return self.data_dir / "raw" / self.source / endpoint.strip("/").replace("/", "_")

    def cached_path(self, endpoint: str, params: JsonParams) -> Path | None:
        """Return the newest cached file for endpoint + params, or None."""
        key = params_hash(endpoint, params)
        matches = sorted(self._endpoint_dir(endpoint).glob(f"*/*/*_{key}.json"))
        return matches[-1] if matches else None

    def _save(self, endpoint: str, params: JsonParams, fetched_at: datetime, body: Any) -> Path:
        key = params_hash(endpoint, params)
        folder = self._endpoint_dir(endpoint) / f"{fetched_at:%Y}" / f"{fetched_at:%m}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{fetched_at:%Y%m%dT%H%M%S%fZ}_{key}.json"
        record = {
            "source": self.source,
            "endpoint": endpoint,
            "params": dict(params),
            "fetched_at": fetched_at.isoformat(),
            "body": body,
        }
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def _license(self, body: Any) -> str | None:
        """License from the response body, else the source's documented default."""
        if isinstance(body, dict):
            lic = body.get("license")
            if lic is not None:
                return lic if isinstance(lic, str) else json.dumps(lic)
        return self.default_license

    # ------------------------------------------------------------- audit log
    def _log_call(
        self,
        endpoint: str,
        params: JsonParams,
        fetched_at: datetime,
        status: int,
        license_: str | None,
        storage_path: str,
    ) -> None:
        if self.engine is None:
            return
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO raw_api_responses (source, endpoint, params, fetched_at, "
                    "http_status, license, storage_path) VALUES (:source, :endpoint, "
                    "CAST(:params AS JSONB), :fetched_at, :status, :license, :path)"
                ),
                {
                    "source": self.source,
                    "endpoint": endpoint,
                    "params": json.dumps(dict(params)),
                    "fetched_at": fetched_at,
                    "status": status,
                    "license": license_,
                    "path": storage_path,
                },
            )

    # --------------------------------------------------------------- request
    def _wait(self, state: RetryCallState) -> float:
        """Retry-After if the server sent one, otherwise exponential backoff."""
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, RetryableError) and exc.retry_after is not None:
            return min(exc.retry_after, self.backoff_max)
        return float(min(self.backoff_base ** (state.attempt_number - 1), self.backoff_max))

    def _request_once(
        self, endpoint: str, params: JsonParams
    ) -> tuple[Any, Path, str | None, datetime]:
        self.limiter.acquire(endpoint)
        fetched_at = self._clock()
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            resp = self.http.get(url, params=dict(params))
        except httpx.TransportError as exc:
            log.warning("%s %s network error: %s", self.source, endpoint, exc)
            raise RetryableError(f"network error: {exc}", None, None) from exc

        if resp.status_code != 200:
            self._log_call(endpoint, params, fetched_at, resp.status_code, None, "")
            msg = f"{self.source} {endpoint} {dict(params)} -> HTTP {resp.status_code}"
            if resp.status_code in RETRYABLE_STATUS:
                retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                log.warning("%s (retry after %s s)", msg, retry_after)
                raise RetryableError(msg, resp.status_code, retry_after)
            raise ApiError(f"{msg}: {resp.text[:300]}", resp.status_code)

        body = resp.json()
        license_ = self._license(body)
        path = self._save(endpoint, params, fetched_at, body)
        self._log_call(endpoint, params, fetched_at, 200, license_, str(path))
        log.info("%s %s %s -> 200, saved %s", self.source, endpoint, dict(params), path.name)
        return body, path, license_, fetched_at

    def get(self, endpoint: str, params: JsonParams, refresh: bool = False) -> ApiResponse:
        """GET ``endpoint`` with ``params``; use the raw cache unless ``refresh`` is True."""
        if not refresh:
            cached = self.cached_path(endpoint, params)
            if cached is not None:
                record = json.loads(cached.read_text(encoding="utf-8"))
                body = record["body"]
                fetched = datetime.fromisoformat(record["fetched_at"])
                return ApiResponse(body, cached, True, self._license(body), fetched)

        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=self._wait,
            retry=retry_if_exception(lambda e: isinstance(e, RetryableError)),
            sleep=self._sleep,
            reraise=True,
        )
        body, path, license_, fetched_at = retrying(self._request_once, endpoint, params)
        return ApiResponse(body, path, False, license_, fetched_at)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self.http.close()
