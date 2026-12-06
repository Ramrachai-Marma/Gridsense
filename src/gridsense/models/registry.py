"""MLflow helpers: run metadata, the servable quantile model, registry and aliases (spec 17).

Every training run logs ``git_sha``, ``config_hash``, ``feature_version``/feature list and the
DVC ``snapshot_id`` of its training data. Models are registered as ``gridsense-price`` (and
``gridsense-renshare``) with the aliases ``champion`` / ``challenger``. The promotion gate
(:func:`promotion_gate`) and rollback live here and in ``models/promotion.py`` (Step 7.3).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.pyfunc.model import PythonModel

from gridsense.config import PROJECT_ROOT, settings

log = logging.getLogger(__name__)
PRICE_MODEL = "gridsense-price"
RENSHARE_MODEL = "gridsense-renshare"
CHAMPION = "champion"
CHALLENGER = "challenger"
SECRET_FIELDS = {
    "database_url",
    "mlflow_tracking_uri",
    "azure_storage_connection_string",
    "alert_webhook_url",
    "gridsense_api_key",
}


def git_sha(repo: Path = PROJECT_ROOT) -> str:
    """Current commit SHA, suffixed with ``-dirty`` if tracked files have local changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def config_hash() -> str:
    """SHA-256 (first 16 hex) of the effective configuration without secrets."""
    data = settings.model_dump(mode="json", exclude=SECRET_FIELDS)
    blob = json.dumps(data, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def run_metadata(feature_version: str, features: list[str], snapshot_id: str) -> dict[str, str]:
    """Tags every training/tuning run carries (spec 17)."""
    return {
        "git_sha": git_sha(),
        "config_hash": config_hash(),
        "feature_version": feature_version,
        "n_features": str(len(features)),
        "dvc_snapshot_id": snapshot_id,
        "env": settings.gridsense_env,
    }


MLFLOW_ENV = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")


def clean_secret(value: str) -> str:
    """A pasted secret without surrounding whitespace/newlines, quotes or a ``NAME=`` prefix.

    Values copied from a ``.env`` into a hosting dashboard often carry a trailing newline,
    quotes or the whole ``KEY=value`` line; MLflow sends them verbatim, so DagsHub answers 401
    (decision #58).
    """
    value = value.strip().strip("'\"").strip()
    key, sep, rest = value.partition("=")
    if sep and key.isupper() and key.replace("_", "").isalnum() and key != value:
        value = rest.strip().strip("'\"").strip()
    return value


def clean_mlflow_env() -> list[str]:
    """Clean the MLflow connection variables in place; return the names that changed."""
    changed = []
    for name in MLFLOW_ENV:
        raw = os.environ.get(name)
        if raw is not None and (clean := clean_secret(raw)) != raw:
            os.environ[name] = clean
            changed.append(name)
    if changed:  # names only - never the values
        log.warning("cleaned whitespace/quotes/prefix from %s", ", ".join(changed))
    return changed


def setup_mlflow(experiment: str) -> None:
    """Point MLflow at the configured server and select the experiment."""
    clean_mlflow_env()
    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(clean_secret(settings.mlflow_tracking_uri))
    mlflow.set_experiment(experiment)


class QuantileModel(PythonModel):
    """Servable wrapper: feature rows in, sorted ``p10, p50, p90`` out."""

    def __init__(
        self,
        models: dict[float, Any],
        feature_columns: list[str],
        target: str,
        offsets: dict[float, float] | None = None,
    ) -> None:
        self.models = models
        self.feature_columns = feature_columns
        self.target = target
        self.offsets = offsets or {}

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        """Predict every quantile for the given feature rows (missing columns -> NaN)."""
        X = model_input.reindex(columns=self.feature_columns).astype(float)
        qs = sorted(self.models)
        raw = [np.asarray(self.models[q].predict(X)) + self.offsets.get(q, 0.0) for q in qs]
        preds = np.sort(np.column_stack(raw), axis=1)
        names = {0.1: "p10", 0.5: "p50", 0.9: "p90"}
        return pd.DataFrame({names[q]: preds[:, i] for i, q in enumerate(qs)}, index=X.index)


def model_input(features: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Feature rows as the registered model expects them: the feature columns as float64.

    The model signature is float for every feature (flags and calendar columns included), so
    NaN can always be passed; MLflow refuses to cast int64 silently.
    """
    from gridsense.features.build import FEATURE_COLUMNS

    return features.reindex(columns=columns or FEATURE_COLUMNS).astype("float64")


def log_and_register(
    model: QuantileModel, registered_name: str, input_example: pd.DataFrame
) -> str:
    """Log the pyfunc model in the active run and register it; returns the new version."""
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=model,
        input_example=input_example,
        registered_model_name=registered_name,
    )
    return str(info.registered_model_version)


def set_alias(registered_name: str, alias: str, version: str) -> None:
    """Point ``alias`` (champion/challenger) at ``version``."""
    mlflow.MlflowClient().set_registered_model_alias(registered_name, alias, version)


def alias_version(registered_name: str, alias: str) -> str | None:
    """Version currently behind ``alias``, or None."""
    try:
        mv = mlflow.MlflowClient().get_model_version_by_alias(registered_name, alias)
    except mlflow.exceptions.MlflowException:
        return None
    return str(mv.version)


def load_alias(registered_name: str, alias: str = CHAMPION) -> Any:
    """Load the pyfunc model behind an alias (e.g. the champion for the daily forecast)."""
    return mlflow.pyfunc.load_model(f"models:/{registered_name}@{alias}")


# ------------------------------------------------------------------ promotion gate (Section 17)
PREVIOUS_CHAMPION = "previous_champion"
COVERAGE_TARGET = 0.80


@dataclass(frozen=True)
class GateResult:
    """Outcome of the promotion gate: decision, one reason per rule, and the numbers."""

    promote: bool
    reasons: list[str]
    metrics: dict[str, float]

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def promotion_gate(
    champion: dict[str, float],
    challenger: dict[str, float],
    tests_passed: bool,
    min_improvement: float | None = None,
    coverage_tolerance: float | None = None,
) -> GateResult:
    """Spec 17: promote only if all three rules hold on the same evaluation window.

    1. MAE_challenger <= MAE_champion * (1 - min_improvement)
    2. |coverage_challenger - 0.80| <= coverage_tolerance
    3. all data and model tests passed
    ``champion``/``challenger`` hold ``mae`` and ``coverage`` on that window.
    """
    cfg = settings.promotion
    improvement = cfg.min_improvement if min_improvement is None else min_improvement
    tolerance = cfg.coverage_tolerance if coverage_tolerance is None else coverage_tolerance
    limit = champion["mae"] * (1 - improvement)
    mae_ok = challenger["mae"] <= limit
    cov_gap = abs(challenger["coverage"] - COVERAGE_TARGET)
    cov_ok = cov_gap <= tolerance
    reasons = [
        f"MAE {challenger['mae']:.3f} {'<=' if mae_ok else '>'} {limit:.3f} "
        f"(champion {champion['mae']:.3f} - {improvement:.0%})",
        f"coverage {challenger['coverage']:.3f} {'within' if cov_ok else 'outside'} "
        f"{COVERAGE_TARGET:.2f} +/- {tolerance:.2f}",
        "tests passed" if tests_passed else "tests failed or not run",
    ]
    metrics = {
        "champion_mae": champion["mae"],
        "champion_coverage": champion["coverage"],
        "challenger_mae": challenger["mae"],
        "challenger_coverage": challenger["coverage"],
        "mae_limit": limit,
    }
    return GateResult(mae_ok and cov_ok and tests_passed, reasons, metrics)
