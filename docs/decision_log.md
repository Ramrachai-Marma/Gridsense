# Decision log

Every deviation from, or clarification of, the Build Specification is recorded here (spec Section 24).

| # | Date | Decision | Alternatives considered | Reason |
|---|------|----------|-------------------------|--------|
| 1 | 2026-11-28 | Forecast cutoff 10:00 Europe/Berlin | 08:00, 11:00 | Before auction gate closure; enough weather updates available |
| 2 | 2026-11-28 | Up-sample hourly history to 15-min with flag | Train only on 15-min data | More history; flag lets the model learn the difference |
| 3 | 2026-11-28 | MAE + pinball as main metrics | MAPE | Negative prices |
| 4 | 2026-11-28 | `requires-python = ">=3.12"` (spec says 3.11+); project venv uses Python 3.12 via uv | Keep >=3.11 with older pins | Latest stable shap (0.54.1) requires Python >=3.12, and spec asks for latest stable versions. System Python 3.14 not used because not all ML wheels support it yet |
| 5 | 2026-11-28 | Repo root is `gridsense/` inside the workspace; add `.gitkeep` to empty folders (`notebooks/`, `tests/data`, `tests/integration`, `tests/fixtures`) | No placeholder files | Git does not track empty folders; tree must match Section 7 |
| 6 | 2026-11-28 | Makefile targets for later phases print "Not implemented yet - see Step X" | Omit targets | Phase 1 requires all targets to exist; they are filled in their steps |
| 7 | 2026-11-28 | `docs/architecture.png` added later (Step 9.1) | Placeholder image | Figure 1 cannot be extracted from the PDF on this machine (no poppler) |
| 8 | 2026-11-28 | Nested config keys overridden by env vars as `SECTION__KEY` (no prefix, so Section 19 names like `DATABASE_URL` work unchanged); optional `GRIDSENSE_CONFIG_DIR` | Prefix all vars with `GRIDSENSE_` | Keeps the spec's env var names exactly; config dir must be relocatable for Docker and tests |
| 9 | 2026-11-28 | `timeutils.to_utc/to_local` reject naive datetimes; `tzdata` is a direct dependency | Treat naive as UTC or as local | Silent guessing is the classic source of DST/leakage bugs; slim containers lack an OS tz database |
| 10 | 2026-11-28 | `make up` starts PostgreSQL 16 (portable EDB binaries) + MLflow natively via `scripts/local_services.py`; Docker version kept as `make up-docker` | Docker only | Docker Desktop/WSL2 not available on the dev machine yet; owner wants the full project running locally first. Data folder lives in %LOCALAPPDATA%\gridsense because OneDrive sync corrupts live database files |
| 11 | 2026-11-28 | MLflow uses its own database `mlflow` (same server); 1 worker in local mode | Share the `gridsense` database | MLflow and GridSense both use Alembic with an `alembic_version` table; separate databases avoid the clash. Multi-worker uvicorn is unreliable as a detached process on Windows |
| 12 | 2026-11-28 | `renewable_share`: surrogate `id BIGSERIAL` PK + `UNIQUE NULLS NOT DISTINCT (ts_utc, kind, issue_time_utc)` | Sentinel issue time for actuals; split into two tables | Spec PK includes a column that is NULL for actuals; PostgreSQL makes PK columns NOT NULL. PG15+ unique constraint keeps the same uniqueness and upsert target |
| 13 | 2026-11-28 | Raw cache file name `{fetch_ts}_{params_hash}.json` inside the Section 8 layout `data/raw/{source}/{endpoint}/{YYYY}/{MM}/`; YYYY/MM = fetch time; endpoint `/v2/price` stored as folder `v2_price` | Separate index table | Section 6.1 requires lookup by endpoint + parameters; the hash in the name makes the lookup a glob. Non-200 calls are logged to `raw_api_responses` with empty `storage_path` (column is NOT NULL, no body saved) |
| 14 | 2026-11-28 | Retry policy: 6 attempts, backoff 1, 2, 4, ... s capped at 120 s; Retry-After (seconds or HTTP date) wins; retries also pass through the rate limiter | Fixed waits | Spec 6.1: honour Retry-After, exponential backoff, never exceed 2 calls/min |
| 15 | 2026-11-28 | Price review range and the 15-min switch date live in config (`validation.price_review_min/max`, `validation.resolution_change_date`) | Constants in code | Rule: no thresholds in code. Out-of-range prices raise a pandera warning and are kept |
| 16 | 2026-11-28 | Up-sampled rows keep `resolution_min = 60` (original product) and set `is_upsampled = true`; every 60-min row is split into 4 equal slots | Set resolution 15 after up-sampling | Section 8 comment says resolution_min is the original resolution; flag lets models tell the two apart |
| 17 | 2026-11-28 | Timestamps in DataFrames are `datetime64[us, UTC]` | ns precision | pandas 3 default; schema enforces one unit so joins never mismatch |
