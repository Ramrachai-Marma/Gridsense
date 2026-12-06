"""FastAPI application and routes (spec Section 15).

uv run uvicorn gridsense.api.main:app --port 8000      # or: make serve
open http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from gridsense.api.deps import (
    RegistryDep,
    Store,
    StoreDep,
    get_registry,
    require_api_key,
    warm_up,
)
from gridsense.api.schemas import (
    UNITS,
    DailyMetric,
    DailyMetrics,
    DriftStatus,
    ErrorMessage,
    Forecast,
    Health,
    ModelInfo,
    Monitoring,
    PipelineRun,
    RecommendResponse,
    Slot,
    Target,
)
from gridsense.config import settings
from gridsense.decision.optimizer import LoadRequest, OptimizerError, recommend
from gridsense.models.forecast import tomorrow
from gridsense.monitoring.performance import assess, current_state, latest_per_day
from gridsense.timeutils import local_tz

PUBLISHED = "published day-ahead prices"

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start-up: load the champions in a background thread (Render cold start, Step 7.4).

    The port opens at once, so the platform's health check passes while MLflow (DagsHub) and
    Neon wake up; requests before the warm-up finishes simply load on demand.
    """
    app.state.warmup = {"status": "running"}
    if os.environ.get("GRIDSENSE_WARMUP", "1") != "0":
        factory = app.dependency_overrides.get(get_registry, get_registry)

        def run() -> None:
            t0 = time.monotonic()
            loaded = warm_up(factory())
            app.state.warmup = {"status": "done", "loaded": loaded,
                                "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
            log.info("champions loaded: %s", app.state.warmup)

        threading.Thread(target=run, name="warm-up", daemon=True).start()
    else:
        app.state.warmup = {"status": "disabled"}
    yield


app = FastAPI(
    lifespan=lifespan,
    title="GridSense API",
    version="1.0.0",
    description="Day-ahead price and renewable-share forecasts for DE-LU (15-minute slots) "
    "and load-shifting recommendations. Data: Bundesnetzagentur | SMARD.de, "
    "energy-charts.info, Open-Meteo.",
)
router = APIRouter(prefix="/api/v1")


def _num(value: float | None, digits: int = 3) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), digits)


def running_version() -> str:
    """Git commit of the running build (Render sets RENDER_GIT_COMMIT), else "dev"."""
    return os.environ.get("RENDER_GIT_COMMIT", "").strip() or "dev"


@router.get("/health", response_model=Health, responses={503: {"model": Health}})
def health(store: StoreDep, registry: RegistryDep) -> Health | JSONResponse:
    """Liveness + database check + champion model versions + latest pipeline runs."""
    db_ok = store.ping()
    runs = store.pipeline_status() if db_ok else []
    reports = [(r["started_at"], (r.get("details") or {}).get("report_url")) for r in runs]
    drift = max((r for r in reports if r[1]), default=(None, None))[1]
    latest = store.latest_drift() if db_ok else None
    if latest and latest.get("report_url"):
        drift = latest["report_url"]
    body = Health(
        status="ok" if db_ok else "degraded",
        database="ok" if db_ok else "unreachable",
        version=running_version(),
        champion={t.value: registry.champion(t.value) for t in Target},
        time=datetime.now(UTC).astimezone(local_tz()),
        pipelines=[PipelineRun(**{k: r[k] for k in PipelineRun.model_fields}) for r in runs],
        drift_report=drift,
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


def window_inputs(store: Store, req: LoadRequest) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prices, renewable share and model versions for every slot the load could use.

    Published auction prices are certain, so they are used as p10 = p50 = p90. All other
    slots come from the latest stored forecast. The renewable share is the GridSense forecast,
    with gaps filled from Energy-Charts' provider forecast.
    """
    first = pd.Timestamp(req.earliest_start).tz_convert("UTC").floor("15min").to_pydatetime()
    end = pd.Timestamp(req.latest_end).tz_convert("UTC").to_pydatetime()
    fc = store.forecast_range(Target.price.value, first, end)
    known = store.published_prices(first, end)
    prices = fc.reindex(fc.index.union(known.index))
    versions = prices.pop("model_version").astype(object)
    for q in ("p10", "p50", "p90"):
        prices.loc[known.index, q] = known
    versions.loc[known.index] = PUBLISHED
    share = store.forecast_range(Target.ren_share.value, first, end)["p50"]
    provider = store.provider_renewable_share(first, end)
    share = share.combine_first(provider) if len(provider) else share
    return prices, share, versions


@router.post(
    "/recommend",
    response_model=RecommendResponse,
    responses={422: {"description": "invalid request or no forecast for the whole window"}},
    dependencies=[Depends(require_api_key)],
)
def recommend_load(req: LoadRequest, store: StoreDep) -> RecommendResponse:
    """Best start time for a flexible load (optimizer, spec Section 13)."""
    prices, share, versions = window_inputs(store, req)
    try:
        rec = recommend(req, prices, share if share.notna().any() else None,
                        latest_available=store.latest_slot(Target.price.value))  # fmt: skip
    except OptimizerError as err:
        raise HTTPException(status_code=err.status_code, detail=str(err)) from err
    start = pd.Timestamp(rec.recommended_start).tz_convert("UTC")
    used = versions.reindex(pd.date_range(start, periods=rec.n_slots, freq="15min"))
    models = sorted({str(v) for v in used.dropna() if v != PUBLISHED})
    cost_range = rec.cost_range_p10_p90_eur
    return RecommendResponse(
        recommended_start=rec.recommended_start,
        recommended_end=rec.recommended_end,
        expected_cost_eur=round(rec.expected_cost_eur, 2),
        cost_if_start_now_eur=round(rec.cost_if_start_now_eur, 2),
        expected_saving_eur=round(rec.expected_saving_eur, 2),
        expected_saving_pct=_num(rec.expected_saving_pct, 1),
        cost_range_p10_p90_eur=(round(cost_range[0], 2), round(cost_range[1], 2))
        if cost_range else None,
        mean_renewable_share_pct=_num(rec.mean_renewable_share_pct, 1),
        model_version=", ".join(models) if models else PUBLISHED,
        n_slots=rec.n_slots,
        risk_mode=rec.risk_mode,
        weight_cost=rec.weight_cost,
        known_price_slots=int((used == PUBLISHED).sum()),
    )  # fmt: skip


def _metric_rows(df: pd.DataFrame) -> list[DailyMetric]:
    if "skill" not in df and {"mae", "baseline_mae"} <= set(df.columns):
        df = df.assign(skill=1 - df["mae"] / df["baseline_mae"])
    fields = set(DailyMetric.model_fields)
    rows: list[DailyMetric] = []
    for record in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in record.items():
            if k in fields:
                clean[str(k)] = None if isinstance(v, float) and math.isnan(v) else v
        rows.append(DailyMetric(**clean))
    return rows


@router.get("/metrics/daily", response_model=DailyMetrics, responses={404: {"model": ErrorMessage}})
def metrics_daily(
    store: StoreDep,
    registry: RegistryDep,
    days: Annotated[int, Query(ge=1, le=365)] = 30,
    target: Target = Target.price,
    source: Literal["live", "backtest"] = "live",
) -> DailyMetrics:
    """Recent daily metrics: live evaluation of stored forecasts, or the champion's backtest."""
    if source == "live":
        since = datetime.now(UTC).astimezone(local_tz()).date() - timedelta(days=days)
        evals = latest_per_day(store.evaluation_daily(target.value, since - timedelta(days=7)))
        info = registry.info(target.value)
        backtest = (info or {}).get("backtest_metrics", {}).get("mae")
        assessed = assess(evals, backtest)
        state = current_state(assessed)
        rule = settings.monitoring
        monitoring = Monitoring(backtest_mae=backtest, alert_ratio=rule.mae_alert_ratio,
                                consecutive_days=rule.consecutive_days,
                                status=state["state"], streak=state["streak"])  # fmt: skip
        df = assessed[assessed["delivery_date"] > since] if len(assessed) else assessed
        return DailyMetrics(target=target, source=source, days=_metric_rows(df),
                            monitoring=monitoring)  # fmt: skip
    else:
        found = registry.backtest_daily(target.value)
        if found is None:
            raise HTTPException(status_code=404, detail=f"no {target.value} champion backtest")
        df, version = found
        df = df.sort_values("delivery_date").tail(days).assign(model_version=version)
    return DailyMetrics(target=target, source=source, days=_metric_rows(df))


@router.get("/model", response_model=ModelInfo, responses={404: {"model": ErrorMessage}})
def model_info(registry: RegistryDep, store: StoreDep, target: Target = Target.price) -> ModelInfo:
    """Champion model info: version, train date, backtest metrics, features, latest drift."""
    info = registry.info(target.value)
    if info is None:
        raise HTTPException(status_code=404, detail=f"no {target.value} champion registered")
    try:
        found = store.latest_drift()
    except Exception:  # noqa: BLE001 - the model card works without the database
        log.warning("latest drift check unavailable", exc_info=True)
        found = None
    fields = set(DriftStatus.model_fields)
    drift = DriftStatus(**{k: v for k, v in found.items() if k in fields}) if found else None
    return ModelInfo(**info, drift=drift)


app.include_router(router)
