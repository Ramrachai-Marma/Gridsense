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
