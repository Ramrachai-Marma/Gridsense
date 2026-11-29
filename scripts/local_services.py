"""Start/stop GridSense local services without Docker: PostgreSQL 16 and the MLflow server.

Usage:  uv run python scripts/local_services.py up | down | status

- PostgreSQL runs from portable binaries in GRIDSENSE_LOCAL_HOME (default
  %LOCALAPPDATA%/gridsense, or ~/.local/share/gridsense). On Windows the official EDB zip is
  downloaded automatically if missing. The data folder is kept outside OneDrive on purpose.
- MLflow runs as a background process with its backend store in the `mlflow` database and
  artifacts in GRIDSENSE_LOCAL_HOME/mlartifacts.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import IO, Any

PG_VERSION = "16.16-1"
PG_ZIP_URL = (
    f"https://get.enterprisedb.com/postgresql/postgresql-{PG_VERSION}-windows-x64-binaries.zip"
)
PG_PORT = int(os.environ.get("POSTGRES_PORT", "5432"))
PG_USER = os.environ.get("POSTGRES_USER", "gridsense")
PG_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "gridsense")
MLFLOW_PORT = int(os.environ.get("MLFLOW_PORT", "5000"))
IS_WINDOWS = os.name == "nt"
# Never open console windows (the daily job runs without a console).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BREAKAWAY_FROM_JOB = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB


def home() -> Path:
    """Folder that holds binaries, data, logs and artifacts."""
    if env := os.environ.get("GRIDSENSE_LOCAL_HOME"):
        return Path(env)
    if IS_WINDOWS:
        return Path(os.environ["LOCALAPPDATA"]) / "gridsense"
    return Path.home() / ".local" / "share" / "gridsense"


def pg_bin(name: str) -> str:
    """Path of a PostgreSQL executable (portable install first, then PATH)."""
    exe = name + (".exe" if IS_WINDOWS else "")
    local = home() / "pgsql" / "bin" / exe
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"{name} not found. On Linux/macOS install PostgreSQL 16 first.")


def ensure_postgres_binaries() -> None:
    """Download the portable PostgreSQL zip on Windows if it is not there yet."""
    if (home() / "pgsql" / "bin").exists() or not IS_WINDOWS:
        return
    home().mkdir(parents=True, exist_ok=True)
    zip_path = home() / "pg16.zip"
    print(f"Downloading PostgreSQL {PG_VERSION} (~380 MB) ...")
    urllib.request.urlretrieve(PG_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(home())
    zip_path.unlink()


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    """Run a command and return its result (text mode)."""
    return subprocess.run(cmd, text=True, capture_output=True, creationflags=NO_WINDOW, **kwargs)  # type: ignore[call-overload,no-any-return]


def pg_env() -> dict[str, str]:
    """Environment with the password for psql."""
    return {**os.environ, "PGPASSWORD": PG_PASSWORD}


def postgres_up() -> None:
    """Initialise (first time), start PostgreSQL and create the two databases."""
    ensure_postgres_binaries()
    data = home() / "pgdata"
    if not data.exists():
        pwfile = home() / "pw.tmp"
        pwfile.write_text(PG_PASSWORD)
        try:
            res = run(
                [
                    pg_bin("initdb"),
                    "-D",
                    str(data),
                    "-U",
                    PG_USER,
                    "-E",
                    "UTF8",
                    "--auth=scram-sha-256",
                    f"--pwfile={pwfile}",
                    "--locale=C",
                ]
            )
        finally:
            pwfile.unlink()
        if res.returncode != 0:
            raise SystemExit(res.stderr)
        print("Initialised PostgreSQL data folder", data)
    status = run([pg_bin("pg_ctl"), "-D", str(data), "status"])
    if status.returncode != 0:
        log = home() / "postgres.log"
        # No output capture here: the server inherits the handles, and on Windows a captured
        # pipe would never close, so the call would hang.
        code = subprocess.call(
            [
                pg_bin("pg_ctl"),
                "-D",
                str(data),
                "-l",
                str(log),
                "-o",
                f"-p {PG_PORT}",
                "-w",
                "start",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        if code != 0:
            raise SystemExit(f"PostgreSQL failed to start, see {log}")
    print(f"PostgreSQL 16 running on localhost:{PG_PORT}")
    for db in ("gridsense", "mlflow"):
        q = run(
            [
                pg_bin("psql"),
                "-h",
                "localhost",
                "-p",
                str(PG_PORT),
                "-U",
                PG_USER,
                "-d",
                "postgres",
                "-tAc",
                f"SELECT 1 FROM pg_database WHERE datname='{db}'",
            ],
            env=pg_env(),
        )
        if q.stdout.strip() != "1":
            run(
                [
                    pg_bin("psql"),
                    "-h",
                    "localhost",
                    "-p",
                    str(PG_PORT),
                    "-U",
                    PG_USER,
                    "-d",
                    "postgres",
                    "-c",
                    f"CREATE DATABASE {db}",
                ],
                env=pg_env(),
            )
            print("Created database", db)


def mlflow_healthy() -> bool:
    """True if the MLflow server answers on its health endpoint."""
    try:
        with urllib.request.urlopen(f"http://localhost:{MLFLOW_PORT}/health", timeout=2) as r:
            return bool(r.status == 200)
    except OSError:
        return False


def mlflow_up() -> None:
    """Start the MLflow tracking server in the background and wait until it is healthy."""
    if mlflow_healthy():
        print(f"MLflow already running on http://localhost:{MLFLOW_PORT}")
        return
    artifacts = home() / "mlartifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    backend = f"postgresql+psycopg://{PG_USER}:{PG_PASSWORD}@localhost:{PG_PORT}/mlflow"
    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(MLFLOW_PORT),
        "--backend-store-uri",
        backend,
        "--artifacts-destination",
        str(artifacts),
        "--serve-artifacts",
        "--workers",
        "1",
    ]
    log = open(home() / "mlflow.log", "a")  # noqa: SIM115 - handle owned by the child
    proc = _spawn_background(cmd, log)
    (home() / "mlflow.pid").write_text(str(proc.pid))
    for _ in range(180):
        if mlflow_healthy():
            print(f"MLflow running on http://localhost:{MLFLOW_PORT}")
            return
        if proc.poll() is not None:
            break
        time.sleep(1)
    raise SystemExit(f"MLflow did not start, see {home() / 'mlflow.log'}")


def _spawn_background(cmd: list[str], log: IO[str]) -> subprocess.Popen[str]:
    """Start a long-lived server that survives the terminal (and tool session) it came from.

    Windows: a hidden console of its own (CREATE_NO_WINDOW) rather than DETACHED_PROCESS. A
    detached MLflow made its uvicorn worker open a fresh console, and closing that console
    killed the worker with STATUS_CONTROL_C_EXIT. CREATE_BREAKAWAY_FROM_JOB keeps it alive
    when the launching shell's job object is closed. Without breakaway rights it is retried
    without that flag.
    """
    kwargs: dict[str, Any] = {"stdout": log, "stderr": log, "stdin": subprocess.DEVNULL,
                              "text": True}  # fmt: skip
    if not IS_WINDOWS:
        return subprocess.Popen(cmd, start_new_session=True, **kwargs)
    base = subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW
    try:
        return subprocess.Popen(cmd, creationflags=base | BREAKAWAY_FROM_JOB, **kwargs)
    except PermissionError:
        return subprocess.Popen(cmd, creationflags=base, **kwargs)


def mlflow_down() -> None:
    """Stop the MLflow server started by `up`."""
    pidfile = home() / "mlflow.pid"
    if not pidfile.exists():
        return
    pid = pidfile.read_text().strip()
    if IS_WINDOWS:
        run(["taskkill", "/PID", pid, "/T", "/F"])
    else:
        run(["kill", pid])
    pidfile.unlink()
    print("MLflow stopped")


def postgres_down() -> None:
    """Stop PostgreSQL."""
    data = home() / "pgdata"
    if data.exists():
        run([pg_bin("pg_ctl"), "-D", str(data), "-m", "fast", "stop"])
        print("PostgreSQL stopped")


def main() -> None:
    """Command-line entry point."""
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    if action == "up":
        postgres_up()
        mlflow_up()
    elif action == "down":
        mlflow_down()
        postgres_down()
    elif action == "status":
        pg = run([pg_bin("pg_ctl"), "-D", str(home() / "pgdata"), "status"]).returncode == 0
        print(f"postgres: {'running' if pg else 'stopped'}")
        print(f"mlflow:   {'running' if mlflow_healthy() else 'stopped'}")
    else:
        raise SystemExit("usage: local_services.py up|down|status")


if __name__ == "__main__":
    main()
