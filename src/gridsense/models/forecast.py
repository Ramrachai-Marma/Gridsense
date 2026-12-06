"""Daily D+1 forecast with the champion models (stored in ``predictions``).

For delivery day D the features are built as of the forecast cutoff (D-1 10:00 local), or
as of "now" if the job runs earlier. Each registered champion (price, renewable share)
predicts P10/P50/P90 for every slot. The interval is then re-calibrated with the same rolling
conformal step as the backtest (decision #41). That step needs the champion's raw forecasts
of the previous ``calibration_window_days`` days, which are rebuilt from the feature table
(~6 s for 56 days), and the actuals that are public at the cutoff. The rows go to
``predictions`` (idempotent upsert), where the API reads them::

    uv run python -m gridsense.models.forecast                # tomorrow
    uv run python -m gridsense.models.forecast --date 2026-12-01
"""

from __future__ import annotations

import argparse
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings
from gridsense.models.calibration import RollingConformal
from gridsense.timeutils import forecast_cutoff, local_tz

log = logging.getLogger(__name__)
TARGETS = ("price", "ren_share")


@dataclass
class Champion:
    """A loaded champion: something with ``predict(features) -> p10/p50/p90`` and its name."""

    model: Any
    version: str  # e.g. "gridsense-price:1"


ChampionLoader = Callable[[str], Champion | None]


def registered_name(target: str) -> str:
    """Registered MLflow model of a target."""
    from gridsense.models.registry import PRICE_MODEL, RENSHARE_MODEL

    return {"price": PRICE_MODEL, "ren_share": RENSHARE_MODEL}[target]


def load_champion(target: str) -> Champion | None:
    """The pyfunc behind the ``champion`` alias, or None if there is none."""
    from gridsense.models.registry import CHAMPION, alias_version, load_alias, setup_mlflow

    setup_mlflow("gridsense-forecasts")
    name = registered_name(target)
    version = alias_version(name, CHAMPION)
    if version is None:
        return None
    return Champion(load_alias(name, CHAMPION), f"{name}:{version}")


def tomorrow(now: datetime | None = None) -> date:
    """The next local delivery day."""
    current = (now or datetime.now(UTC)).astimezone(local_tz())
    return current.date() + timedelta(days=1)


def predict(champion: Champion, features: pd.DataFrame) -> pd.DataFrame:
    """Raw champion output per slot: ts_utc index, delivery_date, p10/p50/p90."""
    from gridsense.models.registry import model_input

    out = champion.model.predict(model_input(features))
    out = pd.DataFrame(out, columns=["p10", "p50", "p90"]).set_axis(features.index)
    out["delivery_date"] = features["delivery_date"].to_numpy()
    out.index = pd.DatetimeIndex(pd.to_datetime(features["ts_utc"], utc=True))
    return out.rename_axis("ts_utc")


SHARE_RANGE = (0.0, 100.0)  # renewable share in % of load (decision #59)


def clip_to_range(fc: pd.DataFrame, target: str) -> pd.DataFrame:
    """Keep a share forecast inside 0-100 %; prices stay unbounded (they can be negative)."""
    if target != "ren_share":
        return fc
    out = fc.copy()
    cols = [c for c in ("p10", "p50", "p90") if c in out]
    out[cols] = out[cols].clip(*SHARE_RANGE)
    return out


def calibrate(
    forecast: pd.DataFrame, past: pd.DataFrame, actual: pd.DataFrame, as_of: datetime, day: date
) -> pd.DataFrame:
    """Rolling conformal P10/P90 from the past raw forecasts and the actuals known at ``as_of``."""
    from gridsense.evaluation.backtest import known_at

    known = known_at(actual, as_of)["y"]
    history = past.assign(actual=known.reindex(past.index).to_numpy())
    return RollingConformal().adjust(forecast, history, day)


def write_predictions(
    engine: Engine,
    rows: pd.DataFrame,
    target: str,
    model_version: str,
    issue_time: datetime,
    run_id: str,
) -> int:
    """Upsert forecast rows (re-running the same issue replaces them)."""
    records = [
        {"run_id": run_id, "model_version": model_version, "target": target,
         "issue_time_utc": issue_time, "ts_utc": ts.to_pydatetime(),
         "p10": float(p10), "p50": float(p50), "p90": float(p90)}
        for ts, p10, p50, p90 in zip(pd.DatetimeIndex(rows.index), rows["p10"], rows["p50"],
                                     rows["p90"], strict=True)
    ]  # fmt: skip
    sql = text(
        "INSERT INTO predictions (run_id, model_version, target, issue_time_utc, ts_utc, "
        "p10, p50, p90) VALUES (:run_id, :model_version, :target, :issue_time_utc, :ts_utc, "
        ":p10, :p50, :p90) ON CONFLICT (target, issue_time_utc, ts_utc, model_version) DO UPDATE "
        "SET run_id = EXCLUDED.run_id, p10 = EXCLUDED.p10, p50 = EXCLUDED.p50, "
        "p90 = EXCLUDED.p90, created_at = now()"
    )
    with engine.begin() as conn:
        conn.execute(sql, records)
    return len(records)


def forecast_daily(
    engine: Engine,
    target_day: date | None = None,
    now: datetime | None = None,
    targets: tuple[str, ...] = TARGETS,
    loader: ChampionLoader = load_champion,
) -> dict[str, Any]:
    """Forecast ``target_day`` (default tomorrow) for each target and store it; returns a summary.

    Only data public at ``as_of = min(now, cutoff of target_day)`` is used, and ``as_of`` is
    stored as the issue time.
    """
    from gridsense.evaluation.backtest import load_target
    from gridsense.features.build import build_feature_table, build_features

    now = now or datetime.now(UTC)
    day = target_day or tomorrow(now)
    as_of = min(now, forecast_cutoff(day))
    run_id = uuid.uuid4().hex
    window = settings.model.calibration_window_days
    features = build_features(day, as_of, engine)
    past_features: pd.DataFrame | None = None
    summary: dict[str, Any] = {"delivery_date": day.isoformat(), "issue_time": as_of.isoformat(),
                               "run_id": run_id}  # fmt: skip
    for target in targets:
        champion = loader(target)
        if champion is None:
            log.warning("%s: no champion registered, skipped", target)
            summary[target] = "no champion"
            continue
        fc = predict(champion, features)
        if settings.model.rolling_calibration:
            if past_features is None:
                past_features = build_feature_table(engine, day - timedelta(days=window),
                                                    day - timedelta(days=1))  # fmt: skip
            past = predict(champion, past_features)
            fc = calibrate(fc, past, load_target(engine, target), as_of, day)
        fc = clip_to_range(fc, target)
        n = write_predictions(engine, fc, target, champion.version, as_of, run_id)
        log.info("%s %s: %d slots stored (%s)", target, day, n, champion.version)
        summary[target] = {"model_version": champion.version, "slots": n,
                           "p50_mean": round(float(fc["p50"].mean()), 2)}  # fmt: skip
    return summary


def main() -> None:
    """Command-line entry point (``make forecast``)."""
    parser = argparse.ArgumentParser(description="Store the D+1 forecast of the champions")
    parser.add_argument("--date", type=date.fromisoformat, help="delivery day (default tomorrow)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from gridsense.db import get_engine

    print(forecast_daily(get_engine(), args.date))


if __name__ == "__main__":
    main()
