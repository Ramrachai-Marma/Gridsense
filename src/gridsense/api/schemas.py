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


class Health(BaseModel):
    """Liveness, database check and champion versions."""

    status: str = Field(description='"ok" or "degraded" (database unreachable)')
    database: str
    champion: dict[str, str | None]
    time: datetime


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
