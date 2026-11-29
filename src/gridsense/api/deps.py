"""FastAPI dependencies: data store, champion lookup and API key.

Routes never talk to SQL or MLflow directly; they get a :class:`Store` and a champion lookup
via ``Depends``, so tests can swap both (``app.dependency_overrides``).
"""

from __future__ import annotations

import hmac
import os
import time
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, Header, HTTPException
from sqlalchemy import Engine, text

from gridsense.config import settings
from gridsense.models.baselines import day_index
from gridsense.validation.schemas import TS_UNIT

CHAMPION_TTL_S = 300.0


class Store:
    """Read access to the GridSense database for the API."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def ping(self) -> bool:
        """True if the database answers."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:  # noqa: BLE001 - any failure means "not reachable"
            return False
        return True

    def latest_forecast(self, target: str, day: date) -> tuple[pd.DataFrame, str, pd.Timestamp]:
        """Slots of the most recent issue for ``day``: (rows, model_version, issue_time).

        Rows are indexed by every slot of the local day (missing slots are NaN). Raises
        ``LookupError`` if nothing is stored.
        """
        slots = day_index(day)
        first, end = slots[0], slots[-1] + pd.Timedelta(minutes=15)
        params: dict[str, Any] = {
            "target": target, "first": first.to_pydatetime(), "end": end.to_pydatetime()
        }  # fmt: skip
        with self.engine.connect() as conn:
            latest = conn.execute(
                text(
                    "SELECT issue_time_utc, model_version FROM predictions "
                    "WHERE target = :target AND ts_utc >= :first AND ts_utc < :end "
                    "ORDER BY issue_time_utc DESC, created_at DESC LIMIT 1"
                ),
                params,
            ).first()
            if latest is None:
                raise LookupError(f"no {target} forecast stored for {day.isoformat()}")
            issue, version = latest
            rows = pd.read_sql(
                text(
                    "SELECT ts_utc, p10, p50, p90 FROM predictions WHERE target = :target "
                    "AND ts_utc >= :first AND ts_utc < :end AND issue_time_utc = :issue "
                    "AND model_version = :version"
                ),
                conn,
                params={**params, "issue": issue, "version": version},
            )
        rows.index = pd.DatetimeIndex(pd.to_datetime(rows.pop("ts_utc"), utc=True)).as_unit(TS_UNIT)
        return rows.reindex(slots), str(version), pd.Timestamp(issue)


@lru_cache
def _store() -> Store:
    from gridsense.db import get_engine

    return Store(get_engine())


def get_store() -> Store:
    """Dependency: the shared store."""
    return _store()


ChampionLookup = Callable[[str], str | None]
_champion_cache: dict[str, tuple[float, str | None]] = {}


def _mlflow_champion(target: str) -> str | None:
    """``name:version`` of the champion, cached for a few minutes; None if MLflow is down."""
    hit = _champion_cache.get(target)
    if hit and time.monotonic() - hit[0] < CHAMPION_TTL_S:
        return hit[1]
    # fail fast instead of MLflow's default minutes of retries
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    from gridsense.models.forecast import registered_name
    from gridsense.models.registry import CHAMPION, alias_version, setup_mlflow

    name = registered_name(target)
    try:
        setup_mlflow("gridsense-forecasts")
        version = alias_version(name, CHAMPION)
        value = f"{name}:{version}" if version else None
    except Exception:  # noqa: BLE001 - registry unreachable: report unknown, do not fail
        value = None
    _champion_cache[target] = (time.monotonic(), value)
    return value


def get_champion() -> ChampionLookup:
    """Dependency: target -> champion ``name:version`` (or None)."""
    return _mlflow_champion


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Dependency for write/expensive endpoints: checks X-API-Key if a key is configured."""
    expected = settings.gridsense_api_key
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


StoreDep = Annotated[Store, Depends(get_store)]
ChampionDep = Annotated[ChampionLookup, Depends(get_champion)]
