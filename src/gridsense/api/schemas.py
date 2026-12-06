"""Pydantic request and response models of the API (spec Section 15)."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Target(StrEnum):
    """Forecast targets."""

    price = "price"
    ren_share = "ren_share"


UNITS = {Target.price: "EUR/MWh", Target.ren_share: "%"}


class PipelineRun(BaseModel):
    """Latest run of one flow (``pipeline_runs``)."""

    flow_name: str
    status: str
    started_at: datetime
    finished_at: datetime | None


class Health(BaseModel):
    """Liveness, database check, champion versions and the latest pipeline runs."""

    status: str = Field(description='"ok" or "degraded" (database unreachable)')
    database: str
    version: str = Field(default="dev", description="git commit of the running build")
    champion: dict[str, str | None]
    time: datetime
    pipelines: list[PipelineRun] = Field(default_factory=list)
    drift_report: str | None = Field(default=None, description="link to the last drift report")


class Slot(BaseModel):
    """One 15-minute slot of a forecast."""

    start: datetime
    p10: float | None
    p50: float | None
    p90: float | None


class Forecast(BaseModel):
    """Stored forecast of one local delivery day."""

    delivery_date: date
    bzn: str
    target: Target
    unit: str
    model_version: str
    issue_time: datetime
    slots: list[Slot]


class ErrorMessage(BaseModel):
    """Error body for 404 / 422 raised by the application (not by validation)."""

    detail: str


class RecommendResponse(BaseModel):
    """Best start time for a load (spec Section 15 example)."""

    recommended_start: datetime
    recommended_end: datetime
    expected_cost_eur: float
    cost_if_start_now_eur: float
    expected_saving_eur: float
    expected_saving_pct: float | None
    cost_range_p10_p90_eur: tuple[float, float] | None
    mean_renewable_share_pct: float | None
    model_version: str
    n_slots: int
    risk_mode: str
    weight_cost: float
    known_price_slots: int = Field(description="window slots priced with published auction results")


class DailyMetric(BaseModel):
    """Evaluation of one delivery day."""

    delivery_date: date
    model_version: str | None = None
    mae: float | None = None
    rmse: float | None = None
    pinball_p10: float | None = None
    pinball_p50: float | None = None
    pinball_p90: float | None = None
    coverage_p10_p90: float | None = None
    baseline_mae: float | None = None
    skill: float | None = None
    top_k_hit_rate: float | None = None
    n_slots: int | None = None
    saving_eur: float | None = Field(default=None, description="simulated reference-load saving")


class DailyMetrics(BaseModel):
    """Recent daily evaluation metrics."""

    target: Target
    source: str = Field(description='"live" (evaluation flow) or "backtest" (walk-forward)')
    days: list[DailyMetric]


class Driver(BaseModel):
    """A SHAP driver of the p50 model."""

    feature: str
    mean_abs_shap: float


class ModelInfo(BaseModel):
    """Champion model information."""

    target: Target
    model_version: str
    run_id: str
    trained_at: datetime
    registered_at: datetime
    train_window: list[str | None]
    backtest_window: list[str | None]
    backtest_metrics: dict[str, float]
    feature_version: str | None
    features: list[str]
    top_drivers: list[Driver]
    git_sha: str | None
    config_hash: str | None
    dvc_snapshot_id: str | None
