"""Every HTTP call is written to raw_api_responses, including the license field."""

from __future__ import annotations

from pathlib import Path

import httpx
from sqlalchemy import Engine, text

from gridsense.ingestion.base import ApiClient, RateLimiter


def test_calls_logged_with_license(tmp_path: Path, migrated_engine: Engine) -> None:
    """A 429 and the following 200 both get an audit row; the 200 has license + path."""
    responses = [
        httpx.Response(429, headers={"Retry-After": "0"}),
        httpx.Response(200, json={"price": [1.0], "license": "CC BY 4.0"}),
    ]
    client = ApiClient(
        source="energy_charts",
        base_url="https://api.example.test",
        max_calls_per_minute=100,
        data_dir=tmp_path,
        engine=migrated_engine,
        http=httpx.Client(transport=httpx.MockTransport(lambda r: responses.pop(0))),
        sleep=lambda s: None,
        limiter=RateLimiter(100, sleep=lambda s: None),
    )
    client.get("/v2/price", {"bzn": "DE-LU", "start": "2026-11-01"})

    with migrated_engine.begin() as c:
        rows = c.execute(
            text(
                "SELECT source, endpoint, params, http_status, license, storage_path "
                "FROM raw_api_responses ORDER BY id"
            )
        ).all()
        c.execute(text("DELETE FROM raw_api_responses"))

    assert [r.http_status for r in rows] == [429, 200]
    ok = rows[1]
    assert ok.source == "energy_charts"
    assert ok.endpoint == "/v2/price"
    assert ok.params == {"bzn": "DE-LU", "start": "2026-11-01"}
    assert ok.license == "CC BY 4.0"
    assert Path(ok.storage_path).exists()
    assert rows[0].storage_path == ""
