# GridSense build progress

## Step 1.1 — Repository skeleton
- Built: Section 7 tree (docstring-only modules, placeholder files), pinned pyproject.toml + uv.lock, Makefile (10 targets), .gitignore, .env.example, pre-commit (ruff), import smoke test.
- Problems: `make` was not installed (installed GNU make 4.4.1 via winget); shap 0.54.1 needs Python >=3.12 so `>=3.11` could not resolve; Docker not installed yet (needed in Step 1.4).
- Decided: Python floor 3.12 with uv-managed 3.12 venv; `.gitkeep` for empty folders; later-phase make targets are placeholders; `migrations/` created by Alembic in Step 1.5 (decision log #4–#7).

## Step 1.2 — Configuration
- Built: `config.py` (pydantic-settings; base.yaml -> {GRIDSENSE_ENV}.yaml -> .env -> env vars, nested override via `__`), `configs/base.yaml` exactly as Section 19, dev/prod override files, 5 unit tests. Check prints `DE-LU`.
- Problems: Git warned about CRLF line endings on Windows; added `.gitattributes` (LF everywhere) so CI on Linux sees identical files.
- Decided: nested env overrides use `SECTION__KEY` (e.g. `MARKET__BZN`); `GRIDSENSE_CONFIG_DIR` can point to another configs folder (needed in Docker/tests) (decision log #8).

## Step 1.3 — Time utilities
- Built: `timeutils.py` (to_utc, to_local, slots_for_local_day, forecast_cutoff, local_day_of) + 18 tests: 96/92/100-slot days (2026-12-01, 2026-03-29, 2026-10-25), DST boundaries, cutoff in winter/summer/DST.
- Problems: Docker `python:slim` images have no system time zone database; `tzdata` was only a transitive Windows dependency.
- Decided: `tzdata` pinned as a direct dependency; naive datetimes raise `ValueError` instead of being guessed as local or UTC (decision log #9).

## Step 1.4 — Local services
- Built: `db.py` (engine from DATABASE_URL, `session_scope`) + 3 tests; `docker-compose.yml` (PostgreSQL 16 + MLflow, Postgres backend, artifact volume); `scripts/local_services.py` running the same services natively; `make up/down/status` (local) and `make up-docker/down-docker`. Check: MLflow UI HTTP 200 at http://localhost:5000, DB `gridsense` reachable (PostgreSQL 16.16).
- Problems: Docker Desktop cannot run yet (not installed, WSL2 needs a reboot); `pg_ctl start` hung when its output was captured on Windows; MLflow with 4 workers exited when detached on Windows.
- Decided: local mode without Docker is the default for now (portable PostgreSQL in %LOCALAPPDATA%\gridsense, outside OneDrive); MLflow uses 1 worker locally; separate `mlflow` database so MLflow's Alembic table does not clash with ours (decision log #10–#11).

## Step 1.5 — Database tables
- Built: Alembic (`alembic.ini`, `migrations/env.py` reading DATABASE_URL), migration `0001` creating all 9 Section 8 tables with `created_at`, `make migrate`, 17 integration tests on a throw-away database (tables, PKs, columns, TIMESTAMPTZ, defaults, downgrade/upgrade). Check: `\dt` lists all 9 tables.
- Problems: Section 8 puts nullable `renewable_share.issue_time_utc` in the PRIMARY KEY, which PostgreSQL forbids (PK columns are NOT NULL).
- Decided: `renewable_share` gets a surrogate `id` PK + `UNIQUE NULLS NOT DISTINCT (ts_utc, kind, issue_time_utc)`; migrations are hand-written DDL copied from Section 8; DB tests skip only when no PostgreSQL is reachable (decision log #12).

## Step 1.6 — Continuous integration
- Built: `.github/workflows/ci.yml` (uv + cache, ruff check, ruff format --check, mypy src/, pytest with coverage >= 80 %, PostgreSQL 16 service for DB tests); valid manual-only `deploy.yml` placeholder; one-page `docs/design.md`. All CI commands pass locally: 64 tests, coverage 98.65 %.
- Problems: remote repo already had an `Initial commit` (MIT LICENSE); local commits were rebased on top of it to keep the license.
- Decided: CI uses a Postgres service so migration tests run instead of being skipped. Verified: pushed to github.com/Ramrachai-Marma/Gridsense, run 46085586149 = success (all steps green). Phase 1 DoD met (Docker variant of `make up` still untested).
