"""Smoke test: the package and all its modules import."""

import importlib

import pytest

MODULES = [
    "gridsense",
    "gridsense.config",
    "gridsense.timeutils",
    "gridsense.db",
    "gridsense.ingestion.base",
    "gridsense.ingestion.energy_charts",
    "gridsense.ingestion.smard",
    "gridsense.ingestion.weather",
    "gridsense.validation.schemas",
    "gridsense.features.build",
    "gridsense.models.baselines",
    "gridsense.models.lgbm",
    "gridsense.models.registry",
    "gridsense.evaluation.metrics",
    "gridsense.evaluation.backtest",
    "gridsense.decision.optimizer",
    "gridsense.monitoring.drift",
    "gridsense.monitoring.performance",
    "gridsense.api.main",
    "gridsense.api.schemas",
    "gridsense.api.deps",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    """Every module in src/gridsense can be imported."""
    assert importlib.import_module(name) is not None
