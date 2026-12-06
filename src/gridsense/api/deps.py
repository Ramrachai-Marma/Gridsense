"""FastAPI dependencies: data store, model registry and API key.

Routes never talk to SQL or MLflow directly. They get a :class:`Store` (database) and a
:class:`Registry` (MLflow) via ``Depends``, so tests can swap both with
``app.dependency_overrides``.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import tempfile
import time
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, Header, HTTPException
from sqlalchemy import Engine, text

from gridsense.config import settings
from gridsense.models.baselines import day_index
from gridsense.validation.schemas import TS_UNIT

log = logging.getLogger(__name__)
CACHE_TTL_S = 300.0
# a failed MLflow lookup is retried soon (DagsHub may just be slow after a cold start)
FAILURE_TTL_S = 30.0
# DagsHub answers in seconds, not milliseconds; 5 s timed out on Render (decision #57)
MLFLOW_TIMEOUT_S = "20"
QUANTILES = ["p10", "p50", "p90"]


def _utc_index(values: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit(TS_UNIT)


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

    def pipeline_status(self) -> list[dict[str, Any]]:
        """Latest run of every flow, plus the link of the last drift report (if any)."""
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        "SELECT DISTINCT ON (flow_name) flow_name, status, started_at, "
                        "finished_at, "
                        "details FROM pipeline_runs ORDER BY flow_name, started_at DESC"
                    )
                )
                .mappings()
                .all()
            )
        return [dict(r) for r in rows]

    def latest_drift(self) -> dict[str, Any] | None:
        """Summary of the latest monitor run that completed a drift check (Step 8.2)."""
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        "SELECT started_at, details FROM pipeline_runs WHERE flow_name = "
                        "'monitor' AND details ? 'drift' ORDER BY started_at DESC LIMIT 1"
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            return None
        details = row["details"] or {}
        drift = dict(details.get("drift") or {})
        drift["checked_at"] = row["started_at"]
        drift["report_url"] = drift.pop("latest_url", None) or details.get("report_url")
        return drift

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
        rows.index = _utc_index(rows.pop("ts_utc"))
        return rows.reindex(slots), str(version), pd.Timestamp(issue)

    def forecast_range(self, target: str, first: datetime, end: datetime) -> pd.DataFrame:
        """Latest stored forecast per slot in [first, end): p10/p50/p90 + model_version."""
        df = pd.read_sql(
            text(
                "SELECT DISTINCT ON (ts_utc) ts_utc, p10, p50, p90, model_version "
                "FROM predictions WHERE target = :target AND ts_utc >= :first AND ts_utc < :end "
                "ORDER BY ts_utc, issue_time_utc DESC, created_at DESC"
            ),
            self.engine,
            params={"target": target, "first": first, "end": end},
        )
        df.index = _utc_index(df.pop("ts_utc"))
        return df

    def latest_slot(self, target: str) -> pd.Timestamp | None:
        """Start of the latest slot with a stored forecast (or a published price)."""
        sql = "SELECT max(ts_utc) FROM predictions WHERE target = :target"
        if target == "price":
            sql = (
                "SELECT max(t) FROM (SELECT max(ts_utc) AS t FROM predictions WHERE "
                "target = :target UNION ALL SELECT max(ts_utc) FROM prices) AS latest"
            )
        with self.engine.connect() as conn:
            value = conn.execute(text(sql), {"target": target}).scalar()
        return pd.Timestamp(value).tz_convert("UTC") if value is not None else None

    def published_prices(self, first: datetime, end: datetime) -> pd.Series:
        """Day-ahead auction results in [first, end) (stored only once published)."""
        df = pd.read_sql(
            text(
                "SELECT ts_utc, price_eur_mwh FROM prices WHERE bzn = :bzn "
                "AND ts_utc >= :first AND ts_utc < :end"
            ),
            self.engine,
            params={"bzn": settings.market.bzn, "first": first, "end": end},
        )
        return pd.Series(df["price_eur_mwh"].to_numpy(dtype=float), index=_utc_index(df["ts_utc"]))

    def provider_renewable_share(self, first: datetime, end: datetime) -> pd.Series:
        """Energy-Charts' own renewable-share forecast (latest issue per slot)."""
        df = pd.read_sql(
            text(
                "SELECT DISTINCT ON (ts_utc) ts_utc, share_pct FROM renewable_share "
                "WHERE kind = 'provider_forecast' AND ts_utc >= :first AND ts_utc < :end "
                "ORDER BY ts_utc, issue_time_utc DESC NULLS LAST"
            ),
            self.engine,
            params={"first": first, "end": end},
        )
        return pd.Series(df["share_pct"].to_numpy(dtype=float), index=_utc_index(df["ts_utc"]))

    def evaluation_daily(self, target: str, since: date) -> pd.DataFrame:
        """Live daily evaluation rows (written by the evaluation flow) from ``since`` on."""
        return pd.read_sql(
            text(
                "SELECT * FROM evaluation_daily WHERE target = :target "
                "AND delivery_date >= :since ORDER BY delivery_date, model_version"
            ),
            self.engine,
            params={"target": target, "since": since},
        )


@lru_cache
def _store() -> Store:
    from gridsense.db import get_engine

    return Store(get_engine())


def get_store() -> Store:
    """Dependency: the shared store."""
    return _store()


class Registry:
    """Champion lookups in MLflow, cached for ``CACHE_TTL_S`` (artifacts per version)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, ...], tuple[float, Any]] = {}
        # fail fast instead of MLflow's default minutes of retries
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", MLFLOW_TIMEOUT_S)

    def _cached(self, key: tuple[str, ...], fetch: Any, ttl: float = CACHE_TTL_S) -> Any:
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < (ttl if hit[1] is not None else FAILURE_TTL_S):
            return hit[1]
        value = fetch()
        self._cache[key] = (time.monotonic(), value)
        return value

    def _version(self, target: str) -> Any | None:
        """MLflow ModelVersion behind the champion alias (None if missing or unreachable)."""
        import mlflow

        from gridsense.models.forecast import registered_name
        from gridsense.models.registry import CHAMPION, setup_mlflow

        def fetch() -> Any | None:
            try:
                setup_mlflow("gridsense-forecasts")
                client = mlflow.MlflowClient()
                return client.get_model_version_by_alias(registered_name(target), CHAMPION)
            except Exception as exc:  # noqa: BLE001 - registry unreachable or no champion
                # visible in the platform logs; the message never contains the token
                log.warning("champion lookup for %s failed: %s: %s",
                            target, type(exc).__name__, str(exc)[:300])  # fmt: skip
                return None

        return self._cached(("version", target), fetch)

    def champion(self, target: str) -> str | None:
        """``name:version`` of the champion, or None."""
        mv = self._version(target)
        return f"{mv.name}:{mv.version}" if mv is not None else None

    def _artifact(self, run_id: str, path: str) -> Path | None:
        import mlflow

        def fetch() -> Path | None:
            try:
                out = Path(tempfile.mkdtemp(prefix="gridsense-api-"))
                return Path(mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=path, dst_path=str(out)))  # fmt: skip
            except Exception:  # noqa: BLE001
                return None

        found: Path | None = self._cached(("artifact", run_id, path), fetch, ttl=float("inf"))
        return found

    def info(self, target: str) -> dict[str, Any] | None:
        """Champion version, training run facts, backtest metrics, features and SHAP drivers."""
        import mlflow

        mv = self._version(target)
        if mv is None:
            return None

        def fetch() -> dict[str, Any]:
            run = mlflow.MlflowClient().get_run(mv.run_id)
            features_file = self._artifact(mv.run_id, "training/features.json")
            shap_file = self._artifact(mv.run_id, "training/shap_importance_p50.csv")
            drivers: list[dict[str, Any]] = []
            if shap_file is not None:
                shap = pd.read_csv(shap_file, index_col=0)["mean_abs_shap"]
                drivers = [{"feature": str(k), "mean_abs_shap": round(float(v), 4)}
                           for k, v in shap.head(10).items()]  # fmt: skip
            params = run.data.params
            return {
                "target": target,
                "model_version": f"{mv.name}:{mv.version}",
                "run_id": mv.run_id,
                "trained_at": pd.Timestamp(run.info.start_time, unit="ms", tz="UTC"),
                "registered_at": pd.Timestamp(int(mv.creation_timestamp), unit="ms", tz="UTC"),
                "train_window": [
                    params.get("final_train_first_day"),
                    params.get("final_train_last_day"),
                ],  # fmt: skip
                "backtest_window": [params.get("test_start"), params.get("test_end")],
                "backtest_metrics": {
                    k.removeprefix("backtest_"): v
                    for k, v in sorted(run.data.metrics.items())
                    if k.startswith("backtest_")
                },  # fmt: skip
                "feature_version": run.data.tags.get("feature_version"),
                "features": json.loads(features_file.read_text()) if features_file else [],
                "top_drivers": drivers,
                "git_sha": run.data.tags.get("git_sha"),
                "config_hash": run.data.tags.get("config_hash"),
                "dvc_snapshot_id": run.data.tags.get("dvc_snapshot_id"),
            }

        return dict(self._cached(("info", target, str(mv.version)), fetch))

    def backtest_daily(self, target: str) -> tuple[pd.DataFrame, str] | None:
        """Walk-forward daily metrics of the champion (+ simulated saving for the price)."""
        import mlflow

        mv = self._version(target)
        if mv is None:
            return None
        path = self._artifact(mv.run_id, "training/backtest_daily.csv")
        if path is None:
            return None
        daily = pd.read_csv(path, parse_dates=["delivery_date"])
        daily["delivery_date"] = daily["delivery_date"].dt.date
        version = f"{mv.name}:{mv.version}"

        def business() -> pd.DataFrame | None:
            try:
                runs = mlflow.search_runs(
                    experiment_names=["gridsense-backtests"],
                    filter_string=f"tags.kind = 'business' AND tags.model = '{version}'",
                    order_by=["attributes.start_time DESC"], max_results=1,
                )  # fmt: skip
            except Exception:  # noqa: BLE001
                return None
            if not len(runs):
                return None
            file = self._artifact(str(runs["run_id"].iloc[0]), "business/business_daily.csv")
            return pd.read_csv(file) if file is not None else None

        saving = self._cached(("business", version), business)
        if saving is not None:
            saving = saving.assign(delivery_date=pd.to_datetime(saving["delivery_date"]).dt.date)
            daily = daily.merge(saving[["delivery_date", "saving_eur"]], on="delivery_date",
                                how="left")  # fmt: skip
        return daily, version


def warm_up(
    registry: Registry, targets: tuple[str, ...] = ("price", "ren_share")
) -> dict[str, Any]:
    """Load and cache the champions' version, info and backtest data (API start-up, Step 7.4).

    The API serves forecasts stored by ``forecast_daily``, so it needs the champion's metadata,
    not the LightGBM model itself (decision #55). Never raises: a sleeping registry is retried
    on the first request.
    """
    loaded: dict[str, Any] = {}
    for target in targets:
        try:
            info = registry.info(target)
            registry.backtest_daily(target)
            loaded[target] = info["model_version"] if info else None
        except Exception as exc:  # noqa: BLE001 - start-up must not fail
            loaded[target] = f"error: {type(exc).__name__}"
    return loaded


@lru_cache
def _registry() -> Registry:
    return Registry()


def get_registry() -> Registry:
    """Dependency: the shared MLflow registry access."""
    return _registry()


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Dependency for write/expensive endpoints: checks X-API-Key if a key is configured."""
    expected = settings.gridsense_api_key
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


StoreDep = Annotated[Store, Depends(get_store)]
RegistryDep = Annotated[Registry, Depends(get_registry)]
