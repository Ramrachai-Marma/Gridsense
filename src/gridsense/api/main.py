"""FastAPI application and routes (spec Section 15).

uv run uvicorn gridsense.api.main:app --port 8000      # or: make serve
open http://localhost:8000/docs
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from gridsense.api.deps import ChampionDep, StoreDep
from gridsense.api.schemas import UNITS, ErrorMessage, Forecast, Health, Slot, Target
from gridsense.config import settings
from gridsense.models.forecast import tomorrow
from gridsense.timeutils import local_tz

app = FastAPI(
    title="GridSense API",
    version="1.0.0",
    description="Day-ahead price and renewable-share forecasts for DE-LU (15-minute slots) "
    "and load-shifting recommendations. Data: Bundesnetzagentur | SMARD.de, "
    "energy-charts.info, Open-Meteo.",
)
router = APIRouter(prefix="/api/v1")


def _num(value: float | None) -> float | None:
    return None if value is None or math.isnan(value) else round(float(value), 3)


@router.get("/health", response_model=Health, responses={503: {"model": Health}})
def health(store: StoreDep, champion: ChampionDep) -> Health | JSONResponse:
    """Liveness + database check + champion model versions."""
    db_ok = store.ping()
    body = Health(
        status="ok" if db_ok else "degraded",
        database="ok" if db_ok else "unreachable",
        champion={t.value: champion(t.value) for t in Target},
        time=datetime.now(UTC).astimezone(local_tz()),
    )
    if not db_ok:
        return JSONResponse(status_code=503, content=body.model_dump(mode="json"))
    return body


@router.get("/forecast", response_model=Forecast, responses={404: {"model": ErrorMessage}})
def forecast(
    store: StoreDep,
    date_: Annotated[
        date | None,
        Query(alias="date", description="local delivery date YYYY-MM-DD (default: tomorrow)"),
    ] = None,
    target: Target = Target.price,
) -> Forecast:
    """Stored forecast (latest issue) for a local delivery date."""
    day = date_ or tomorrow()
    try:
        rows, version, issue = store.latest_forecast(target.value, day)
    except LookupError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    tz = local_tz()
    starts = pd.DatetimeIndex(rows.index).tz_convert(tz)
    slots = [
        Slot(start=start.to_pydatetime(), p10=_num(p10), p50=_num(p50), p90=_num(p90))
        for start, p10, p50, p90 in zip(starts, rows["p10"], rows["p50"], rows["p90"], strict=True)
    ]
    return Forecast(
        delivery_date=day,
        bzn=settings.market.bzn,
        target=target,
        unit=UNITS[target],
        model_version=version,
        issue_time=issue.tz_convert(tz).to_pydatetime(),
        slots=slots,
    )


app.include_router(router)
