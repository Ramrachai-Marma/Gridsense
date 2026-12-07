# GridSense — Production log (Step 7.7)

First week live on the free stack: **Mon 7 Dec – Sun 13 Dec 2026** (delivery days).
Phase 7 is done when all 7 days have a forecast produced automatically **and** evaluated.
This file is merged into the README in Step 9.1.

Daily check (read-only, ~5 s): `DATABASE_URL=<neon url> uv run python scripts/daily_check.py`
prints each delivery day's verdict (OK / PENDING / MISSING FORECAST / INCOMPLETE /
NOT EVALUATED / WORSE THAN BASELINE) and every job of the last 24 h that did not succeed.

## Live week

| Date | Workflow | Status | Problem | Fix |
|---|---|---|---|---|
| 2026-12-07 | ingest_forecasts / monitor (drift) | diagnosed | Drift share 0.71 explained: 5 provider columns are empty in training too (never used), and `load_fc_mw` was 0 % live vs 100 % in training, because the 07:15 snapshot runs before tomorrow's load forecast is published and the later runs skipped | Snapshot re-fetches until tomorrow has load + weather and records its coverage; drift leaves never-used columns out (#65); cron-job.org trigger added at 09:45 |
| 2026-12-08 | | | | |
| 2026-12-09 | | | | |
| 2026-12-10 | | | | |
| 2026-12-11 | | | | |
| 2026-12-12 | | | | |
| 2026-12-13 | | | | |

## Before go-live (29 Nov – 6 Dec 2026)

| Date | Workflow | Status | Problem | Fix |
|---|---|---|---|---|
| 2026-12-02/03 | forecast_daily | missing | No forecast stored for delivery days 2 and 3 Dec (before the late-cron fixes; cause not investigated further) | Counted as pre-go-live; the live week starts 7 Dec |
| 2026-11-30 to 12-02 | API (Render) | failed deploy | Health-check timeout: `Could not parse SQLAlchemy URL`, a malformed `DATABASE_URL` pasted into Render | Value re-entered, manual deploy |
| 2026-12-02 to 12-06 | API (Render) | degraded | Champions `null`, `/model` 404: DagsHub answered 401, because the pasted token had an invisible trailing newline | Champion lookup errors logged (#57); MLflow credentials cleaned of whitespace, quotes, `KEY=` (#58) |
| 2026-12-04/05/06 | all scheduled | skipped | GitHub cron started 5–8 h late, so jobs fell outside their Berlin windows; `ingest_prices` and `retrain` skipped | Windows stay open until 23:59 for catch-up (#59); cron-job.org triggers `ingest_forecasts` and `forecast_daily` on time (#61) |
| 2026-12-04, 06 | forecast_daily | wrong output | Forecasts built on empty price lags (prices not ingested): price p50 ≈ 48–53 €/MWh vs actual 491 and 259 | Prices back-filled 30 Nov–6 Dec, 7 Dec forecast re-issued at the same cutoff; the job now refreshes its price inputs and refuses to store a forecast if they are incomplete (#60) |
| 2026-12-06 | forecast_daily | wrong output | Renewable share forecast could exceed 100 % | Share P10/P50/P90 clipped to 0–100 % (#59) |
| 2026-12-06 | retrain | skipped | Weekly retrain for W49 skipped (late cron) | Runs next Sunday, or by hand: Actions → retrain → Run workflow |
| 2026-12-06 | monitor (drift, 8.2) | found | First drift check: live features of the last 7 forecast days have the grid-operator forecasts (wind, solar, residual load, provider renewable share) **100 % empty** and weather ~85 % missing; drift share 0.71. Very likely the main reason the live MAE (7 Dec: 92) is far above the backtest MAE (28) | Open: diagnose the provider/weather snapshot ingestion (separate fix) |
| 2026-12-06 | deploy | new | Manual deploys only | CD: green CI on `main` → migrate → Render deploy hook → smoke test waits for the new commit (#62) |

## Week summary (written after 13 Dec)

_5 bullet points for the README, filled in after the week._
