"""Daily local job: make sure PostgreSQL/MLflow run, then snapshot today's forecasts.

Used by the Windows scheduled task ``GridSense\\ingest_forecasts`` (see
``scripts/schedule_daily_ingest.ps1``) until the flows run in the cloud (Step 7.3).
The task starts it without a console window, so all output goes to a log file in
GRIDSENSE_LOCAL_HOME (default %LOCALAPPDATA%\\gridsense\\daily_ingest.log).

    uv run python scripts/daily_ingest.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from local_services import NO_WINDOW, home  # noqa: E402


def main() -> int:
    """Start local services (no-op if running) and run the ingest_forecasts flow."""
    home().mkdir(parents=True, exist_ok=True)
    log = open(home() / "daily_ingest.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    # Redirect before Prefect is imported so its log handler writes to the file.
    sys.stdout = sys.stderr = log
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} daily_ingest start =====")
    up = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "local_services.py"), "up"],
        stdout=log,
        stderr=log,
        stdin=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
        cwd=ROOT,
    )
    if up.returncode != 0:
        print("local services failed to start")
        return up.returncode
    os.chdir(ROOT)  # .env and configs are resolved from the repo root
    sys.path.insert(0, str(ROOT))
    from flows.ingest import ingest_forecasts

    try:
        ingest_forecasts()
    except Exception as exc:  # noqa: BLE001 - log and signal failure to Task Scheduler
        print(f"daily_ingest failed: {type(exc).__name__}: {exc}")
        return 1
    print(f"===== {datetime.now():%Y-%m-%d %H:%M:%S} daily_ingest done =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
