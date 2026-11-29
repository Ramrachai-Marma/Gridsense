"""Resumable historical backfill (spec Sections 6.1, 14 and Step 2.7).

Downloads history from ``ingestion.backfill_start`` to today in monthly chunks for every
source and stores it:

- ``prices``              Energy-Charts /v2/price (hourly before 2025-10-01 -> up-sampled)
- ``generation``          Energy-Charts /v2/public_power (+ actual renewable share)
- ``provider_forecasts``  Energy-Charts /v2/public_power_forecast day-ahead (assumed issue)
- ``weather``             Open-Meteo previous runs (from ``weather.history_start``)

Resumable: after each finished (closed) month the source's checkpoint is saved to
``{data_dir}/backfill_checkpoint.json``; a restart skips finished months. Raw responses are
cached on disk, so even without the checkpoint nothing is downloaded twice. The month that
contains today is always re-downloaded (it is still changing) and never checkpointed.

    uv run python -m flows.backfill                      # everything
    uv run python -m flows.backfill --start 2026-09-01 --sources prices weather
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger
from sqlalchemy import Engine

from gridsense.config import settings
from gridsense.db import get_engine, pipeline_run
from gridsense.ingestion.energy_charts import (
    EnergyChartsClient,
    load_forecast_history,
    load_generation,
    load_prices,
)
from gridsense.ingestion.weather import OpenMeteoClient, load_weather_history
from gridsense.system import keep_awake
from gridsense.timeutils import local_day_of

SOURCES = ["prices", "generation", "provider_forecasts", "weather"]
log = logging.getLogger("gridsense.backfill")

Loader = Callable[[date, date, bool], Any]


def month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split ``start``..``end`` (inclusive) into calendar-month chunks."""
    chunks = []
    cur = start
    while cur <= end:
        next_month = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        chunk_end = min(next_month - timedelta(days=1), end)
        chunks.append((cur, chunk_end))
        cur = next_month
    return chunks


@dataclass
class Checkpoint:
    """Last finished chunk end per source, persisted as JSON."""

    path: Path
    done: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> Checkpoint:
        """Read the checkpoint file (empty if missing)."""
        done = json.loads(path.read_text()) if path.exists() else {}
        return cls(path, done)

    def is_done(self, source: str, chunk_end: date) -> bool:
        """True if ``source`` already finished a chunk ending on/after ``chunk_end``."""
        last = self.done.get(source)
        return last is not None and date.fromisoformat(last) >= chunk_end

    def mark(self, source: str, chunk_end: date) -> None:
        """Record a finished chunk and save immediately (crash-safe resume point)."""
        self.done[source] = chunk_end.isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.done, indent=2, sort_keys=True))
        tmp.replace(self.path)


def default_loaders(engine: Engine) -> dict[str, Loader]:
    """Real loaders for every source (clients log every call to raw_api_responses)."""
    ec = EnergyChartsClient.from_settings(engine=engine)
    om = OpenMeteoClient.from_settings(engine=engine)
    return {
        "prices": lambda s, e, r: load_prices(ec, engine, s, e, refresh=r),
        "generation": lambda s, e, r: load_generation(ec, engine, s, e, refresh=r),
        "provider_forecasts": lambda s, e, r: load_forecast_history(ec, engine, s, e, refresh=r),
        "weather": lambda s, e, r: load_weather_history(om, engine, s, e, refresh=r),
    }


def run_backfill(
    loaders: dict[str, Loader],
    checkpoint: Checkpoint,
    start: date,
    end: date,
    today: date,
    sources: list[str] | None = None,
    logger: logging.Logger | logging.LoggerAdapter[logging.Logger] = log,
) -> dict[str, Any]:
    """Run the backfill chunk by chunk; returns a summary for ``pipeline_runs``."""
    sources = sources or list(loaders)
    chunks = month_chunks(start, end)
    summary: dict[str, Any] = {"chunks": len(chunks), "loaded": 0, "skipped": 0, "rows": {}}
    t0 = time.monotonic()
    for i, (c_start, c_end) in enumerate(chunks, 1):
        is_open = c_end >= today  # current month is still changing
        for source in sources:
            if not is_open and checkpoint.is_done(source, c_end):
                summary["skipped"] += 1
                logger.info("skip %s %s..%s (already done)", source, c_start, c_end)
                continue
            rows = loaders[source](c_start, c_end, is_open)
            summary["loaded"] += 1
            summary["rows"][source] = summary["rows"].get(source, 0) + _count(rows)
            if not is_open:
                checkpoint.mark(source, c_end)
        elapsed = time.monotonic() - t0
        eta = elapsed / i * (len(chunks) - i)
        logger.info(
            "backfill %d/%d %s..%s done (elapsed %.0f s, eta %.0f s)",
            i, len(chunks), c_start, c_end, elapsed, eta,
        )  # fmt: skip
    return summary


def _count(rows: Any) -> int:
    """Row count from a loader result (int or tuple of ints)."""
    if isinstance(rows, tuple):
        return int(sum(rows))
    return int(rows or 0)


def checkpoint_path() -> Path:
    """Location of the resume file inside the data folder."""
    return Path(settings.gridsense_data_dir) / "backfill_checkpoint.json"


@flow(name="backfill")
def backfill(
    start: date | None = None, end: date | None = None, sources: list[str] | None = None
) -> dict[str, Any]:
    """Chunked, rate-limited, resumable history download (manual flow)."""
    logger = get_run_logger()
    engine = get_engine()
    today = local_day_of(datetime.now(UTC))
    start = start or settings.ingestion.backfill_start
    end = end or today
    with pipeline_run(engine, "backfill") as details:
        details.update({"start": start, "end": end, "sources": sources or SOURCES})
        details.update(
            run_backfill(
                default_loaders(engine),
                Checkpoint.load(checkpoint_path()),
                start,
                end,
                today,
                sources,
            )  # fmt: skip
        )
        logger.info("backfill finished: %s", details)
        return dict(details)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--sources", nargs="+", choices=SOURCES)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with keep_awake():
        backfill(args.start, args.end, args.sources)


if __name__ == "__main__":
    main()
