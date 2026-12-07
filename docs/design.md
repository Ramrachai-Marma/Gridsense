# GridSense — Design notes

One-page design summary. The Build Specification is the full contract; deviations are in
[decision_log.md](decision_log.md).

## Problem
German day-ahead prices vary strongly within a day and are often negative when wind and solar
are high. GridSense forecasts the price (P10/P50/P90) and renewable share for every 15-minute
slot of tomorrow (D+1, bidding zone DE-LU) and recommends when to run a flexible load.

## Architecture
Five layers: data sources (Energy-Charts, SMARD, Open-Meteo) -> data platform (Prefect
ingestion, pandera validation, PostgreSQL + Parquet raw cache) -> ML (one `build_features`
function for training and serving, baselines, LightGBM quantile models, walk-forward backtest,
MLflow registry with champion/challenger) -> serving (daily forecast job, FastAPI, Streamlit
dashboard that only calls the API) -> operations (monitoring, drift, retraining, CI/CD).

## Time and leakage
- Everything is stored in UTC; Europe/Berlin is only used to define the delivery day.
- A local day has 92, 96 or 100 slots; slots are always derived from the day, never assumed.
- Forecast cutoff = D-1 10:00 Europe/Berlin. Features may only use data with timestamps (and
  forecast issue times) <= cutoff; a mandatory leakage test enforces this.

## Data
- Prices before 2025-10-01 are hourly and are up-sampled to 4 slots with `is_upsampled=true`.
- Every external forecast is stored with its `issue_time_utc`, so training can use exactly
  what was known at the cutoff.
- Raw responses are cached on disk and every HTTP call is logged with its license.

## EDA findings (Phase 3, max 5 bullets)
Source: `notebooks/01_eda.ipynb`, DE-LU 2022-01-01 to 2026-11-28 (172,041 slots).

1. **Strong daily and weekly shape.** Over the last year prices form a "duck curve": a morning
   peak around 07:00-08:00, the cheapest slots at 13:00-14:00 (solar) and the dearest at
   19:00-20:00. Weekends are about 40 EUR/MWh cheaper than mid-week (Sun 94 vs. Tue 137), so
   slot, weekday and holiday features matter, and a 7-day seasonal baseline is a fair benchmark.
2. **Negative prices are now normal.** They grew from 276 slots in 2022 to 2,299 in 2025; about
   80 % fall between 10:00 and 17:00 in April-August. The model must predict below zero without
   clipping, and MAPE cannot be used.
3. **Residual load explains the price best.** Price correlates with residual load at 0.61-0.87
   per year (merit order): near zero below about 5 GW, then rising steadily. The P10-P90 spread
   widens at high residual load, so intervals must be conditional, not constant.
4. **Solar has replaced wind as the main price driver.** The correlation of price with solar went
   from -0.07 (2022) to about -0.5 (2025-2026) while wind weakened from -0.57 to -0.22. Above
   about 45 GW of wind or solar the median price is near zero. Provider forecasts of wind, solar
   and load (or weather proxies) are therefore the key exogenous features.
5. **The 15-minute switch on 2025-10-01 changed the series.** Before it, the price is constant
   within each hour (up-sampled); since then it varies inside the hour (std about 10 EUR/MWh) and
   the mean slot-to-slot change grew from 3.5 to 8.6 EUR/MWh. Hourly-history lags carry no
   intra-hour signal, so `is_upsampled_history` is a feature and the post-switch period should be
   evaluated separately. Prices are also regime-dependent (mean 235 EUR/MWh in 2022 vs. 79-124
   since), which favours lag-based features and a rolling training window.

## Models
Baselines first (naive-1d, seasonal-naive-7d). Main model: one global LightGBM per quantile
with `slot_of_day` as a feature; quantiles sorted per slot to avoid crossing.

## Decision engine
Contiguous load window search over forecast prices; score mixes normalised cost and
greenness; P50 or P90 risk mode.

## Operations
Local: `make up` (PostgreSQL 16 + MLflow, no Docker needed) -> `make migrate` -> `make test`.
Cloud: free tiers instead of Azure (decision #51; Azure Container Apps stays the documented
production option).

### Cloud setup (Step 7.1)
| Piece | Where | Configured by |
|---|---|---|
| Database | Neon Postgres 16, AWS Frankfurt, direct (non-pooled) endpoint | `DATABASE_URL` (GitHub secret / Render env); locally `NEON_DATABASE_URL` in `.env` |
| MLflow tracking + registry | DagsHub `https://dagshub.com/Ramrachai-Marma/Gridsense.mlflow` | `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (token) |
| DVC remote | DagsHub `…/Gridsense.dvc` (`dvc push`) | URL in `.dvc/config`; user/token in the untracked `.dvc/config.local` |

No code path depends on where things run: the same settings names point the code at the local
services or at the cloud. One-off migration: `scripts/copy_to_neon.py` (alembic upgrade +
binary COPY + row-count check). Neon keeps only what the code reads from the two big tables
(4 weather feature variables, wind actuals) to stay well inside the 1 GB free tier; the full
history stays local and in the DVC snapshots. Both champions were re-trained with MLflow on
DagsHub (training data read from the local copy to save Neon compute hours).

### Scheduled jobs (Step 7.2)
GitHub Actions runs the flows; no Prefect server (the `@flow` decorators run in Prefect's
ephemeral mode). Cron is UTC, so each workflow fires at every UTC time that can fall into the
job's Europe/Berlin window in winter or summer; `flows/schedule.py` runs a job only inside its
window (`schedules` in the config) and skips work already done. Every run, skipped ones too,
writes a `pipeline_runs` row (`success` / `skipped` / `waiting` / `failed`).

| Workflow | Berlin window | Does | Done when |
|---|---|---|---|
| ingest_forecasts | 07:00-10:00 | weather + provider forecast snapshot | today's snapshot succeeded |
| forecast_daily | from 10:00 | D+1 forecast of both champions, as_of = cutoff | D+1 forecast at the cutoff stored |
| ingest_prices | 13:00-17:30, every 30 min | D+1 auction prices + recent actuals; `waiting` until published, fails after 16:00 | D+1 prices complete |
| evaluate_daily | after ingest_prices succeeds | score stored forecasts vs. actuals -> `evaluation_daily` | day already evaluated |
| monitor | from 17:00 | rolling 7-day MAE vs. champion backtest MAE | ran today |
| retrain | Sunday 02:30-06:00 | challengers for both targets + `dvc push` | ran this ISO week |

By hand: GitHub -> Actions -> workflow -> Run workflow (ignores the window; "force" redoes
work), or locally `make flow FLOW=forecast`.

### Promotion gate and rollback (Step 7.3)
The weekly `retrain` workflow first runs the data and model tests, then trains a challenger per
target and runs the gate (`models/promotion.py`): both models are compared on the most recent
28 delivery days covered by both walk-forward backtests (out-of-sample for each). Promote only
if MAE_challenger <= MAE_champion x 0.98, |coverage - 0.80| <= 0.05 and the tests passed. The
decision and reason are logged as a `promotion` run in `gridsense-backtests` and as tags on the
challenger version; a promoted challenger becomes `champion`, the old one `previous_champion`.
Rollback: `make rollback VERSION=n TARGET=price` or GitHub Actions -> rollback -> Run workflow.

### API on Render (Step 7.4)
`render.yaml` (Blueprint) defines one free Docker web service `gridsense-api` (Frankfurt) built
from `docker/api.Dockerfile`, which listens on `$PORT`. Health check `/api/v1/health`;
auto-deploy off (CI deploys through the deploy hook, Step 7.6). Secrets (`DATABASE_URL`,
`MLFLOW_TRACKING_URI/USERNAME/PASSWORD`, `GRIDSENSE_API_KEY`) are entered in the Render
dashboard only. At start-up a background thread loads the champions' version, info and
backtest data from DagsHub, so the port opens immediately after a cold start (free instances
sleep after 15 min idle; the first request can take up to a minute).

### Dashboard on Streamlit Community Cloud (Step 7.5)
Main file `dashboard/app.py`; Streamlit Cloud installs `dashboard/requirements.txt` (Streamlit,
Plotly, httpx, pandas pinned to uv.lock, checked by a test), Python 3.12 is chosen in the deploy
settings. `GRIDSENSE_API_URL` (and `GRIDSENSE_API_KEY`) come from the app's Streamlit secrets,
falling back to environment variables locally. While the free Render API wakes up (connection
errors, timeouts, or a non-JSON 502/503/504 from the platform) the page shows "Waking up the API,
this can take up to a minute…" and retries every 5 s for up to 90 s; the API's own JSON errors are
shown as before. The footer carries the data attribution and a free-hosting note.

### Live performance monitoring (Step 8.1)
`gridsense.monitoring.performance` (spec Section 18): for each evaluated delivery day the rolling
7-day MAE (mean daily MAE of the evaluated days in the 7 calendar days up to it) is divided by
the champion's walk-forward backtest MAE. Above `monitoring.mae_alert_ratio` (1.3) the day is
`degraded`; `monitoring.consecutive_days` (3) degraded calendar days in a row are an `alert` (a
day without evaluation breaks the streak); without a backtest MAE or evaluations: `no data`.
The `monitor` job (17:00) stores the latest state per target in `pipeline_runs` and upserts
one row per day and target of the last 30 days into `site/daily_summary.csv` (date, target,
model, MAE, baseline MAE, coverage, 7-day MAE, backtest MAE, ratio, status), published on
GitHub Pages with the drift reports
(https://ramrachai-marma.github.io/Gridsense/daily_summary.csv); no commit (#67). `GET
/api/v1/metrics/daily` returns the same per-day status plus the rule (`monitoring`), and the
dashboard Performance page shows the 7-day line, the alert limit and a status badge.
Notifications and the retrain trigger follow in Step 8.3.

### Data drift on GitHub Pages (Step 8.2)
`gridsense.monitoring.drift` (spec Section 18) compares the live features with the training
data using Evidently's `DataDriftPreset`. Reference: the feature table of the price champion's
training window (MLflow params `final_train_first_day/last_day`, 2022-01-08 to 2026-11-29 =
171,552 rows, built in ~3.5 min from Neon). Current: the last 7 delivery days with a stored
forecast, rebuilt as of each day's cutoff (what the model saw). Columns: every numeric feature
(31). A column that is empty in the reference too never reached the model (provider wind/solar
forecasts appear after the cutoff) and is listed as `unused_columns`, not counted. A column the
model was trained with but has no live values cannot be tested; it counts as drifted and is
listed as `empty_columns` (#65). `drift_share` = drifted / used columns; `retrain_suggested` at
`monitoring.drift_share_threshold` (0.5). The monitor job writes `site/drift/<day>.html|json`,
`latest.html|json` and `index.html` (last 30 days kept) and deploys `site/` with GitHub's
Pages deployment (`upload-pages-artifact` + `deploy-pages`, Pages source "GitHub Actions"),
so no branch and no commit hold the reports (#67); the previous reports are downloaded from
the live site at the start of each run: https://ramrachai-marma.github.io/Gridsense/ . The summary
goes to `pipeline_runs` (`drift`, `report_url`); `GET /api/v1/model` returns it as `drift`, and
the dashboard "Model & data" page shows the share, empty inputs and the report link.

### Alerts and triggered retraining (Step 8.3, #66)
- **Failure alerts:** workflow `alerts` runs on `workflow_run` of every GridSense workflow; if
  one ends with `failure` it posts the workflow, the failed job / step, trigger, commit and run
  link to `ALERT_WEBHOOK_URL` (Discord or Slack incoming webhook, optional secret). Without
  that secret every alert (failures, rule alerts, promotion decisions) becomes a comment on the
  open GitHub issue "GridSense alerts" (or opens it), and GitHub e-mails it to the owner.
- **Rule alerts:** the monitor job checks the error rule (7-day MAE > 1.3 x backtest MAE for 3
  days in a row) and the drift rule (drift share >= 0.5). If one fires it posts the values
  and what it did about it.
- **Retrain trigger:** if a rule fires and no retrain succeeded or was started in the last
  `monitoring.retrain_cooldown_days` (7), the monitor starts `retrain.yml` through the GitHub
  API with its own `GITHUB_TOKEN` (`actions: write`, `force` + `reason`). The decision
  (`none` / `cooldown` / `trigger`) is stored in the monitor's `pipeline_runs.details.retrain`.
- **Promotion:** the retrain workflow runs the data/model tests and the promotion gate (7.3)
  as for the weekly retrain; the decision is logged in MLflow, in `pipeline_runs` and in a
  final alert ("PROMOTED / REJECTED - reason").
- **Demonstration:** the monitor's manual inputs `alert_ratio` and `drift_threshold` override
  the thresholds for that one run only; the config is never changed.

### Morning snapshot completeness (#65)
`ingest_forecasts` is triggered at 07:15, 08:15, 09:15 and 09:45 Berlin (cron-job.org). A run
skips only if today's snapshot succeeded and tomorrow is complete: every slot of tomorrow has a
load forecast and a weather forecast fetched today. Otherwise it fetches again, so tomorrow's
load forecast, published some time after 07:15, still arrives before the 10:00 cutoff. Each run
records `tomorrow_load_slots`, `tomorrow_weather_slots`, `expected_slots` and `complete` in
`pipeline_runs`.

### Release flow (Step 7.6)
1. Push to `main` -> workflow `ci` (ruff, mypy, tests, Docker stack) must be green.
2. Workflow `deploy` starts on the green `ci` run (`workflow_run`) and checks out exactly that commit.
3. `alembic upgrade head` against Neon (secret `DATABASE_URL`); migrations are additive, so the
   old API version keeps working until the new one is live.
4. POST to the Render deploy hook (secret `RENDER_DEPLOY_HOOK_URL`) with `ref=<commit>`.
5. Smoke test `scripts/smoke_test.py`: polls `/api/v1/health` every 20 s for up to 20 min until
   it answers 200 *and* `version` (Render's `RENDER_GIT_COMMIT`) is the new commit. Cold starts,
   502/503 during the switch and the old version are retried; a timeout turns the run red.
6. Streamlit Community Cloud redeploys the dashboard from `main` by itself.
A failed `ci` never deploys. To redeploy by hand (e.g. after changing a Render secret):
GitHub -> Actions -> deploy -> Run workflow.

