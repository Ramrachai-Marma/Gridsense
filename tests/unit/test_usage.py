"""Free-tier usage assessment (Step 8.4)."""

from __future__ import annotations

from gridsense.monitoring.usage import assess

REPORT = {"db_mb": 562.0, "tables": [{"table": "weather_forecast", "rows": 2374452, "mb": 357.0}]}


def test_below_the_warning_share() -> None:
    out = assess(REPORT, limit_mb=1024, warn_share=0.7)
    assert out["used_share"] == 0.549 and out["warning"] is False and out["limit_mb"] == 1024
    assert out["tables"] == REPORT["tables"]


def test_warning_at_70_percent() -> None:
    assert assess({**REPORT, "db_mb": 716.8}, limit_mb=1024, warn_share=0.7)["warning"] is True
    assert assess({**REPORT, "db_mb": 716.0}, limit_mb=1024, warn_share=0.7)["warning"] is False


def test_defaults_come_from_the_config() -> None:
    out = assess(REPORT)
    assert out["limit_mb"] == 1024 and out["warn_share"] == 0.7
