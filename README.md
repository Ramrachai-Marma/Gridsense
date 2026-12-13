# GridSense

[![ci](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/ci.yml/badge.svg)](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/ci.yml)
[![deploy](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/deploy.yml/badge.svg)](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/deploy.yml)
[![monitor](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/monitor.yml/badge.svg)](https://github.com/Ramrachai-Marma/Gridsense/actions/workflows/monitor.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Probabilistic day-ahead forecasts of the German electricity price and renewable share, with a
recommendation for the cheapest and greenest time to run a flexible load. An end-to-end MLOps
system that runs live every day on free hosting.**

Every morning GridSense forecasts the DE-LU day-ahead price (EUR/MWh) and the renewable share
(%) for each 15-minute slot of tomorrow as P10 / P50 / P90, before the 12:00 auction. Every
evening it scores yesterday's forecast against the published auction result, checks for
performance degradation and data drift, and retrains the model when a rule fires. A trained
model is promoted only if it beats the current champion.

## Highlights

- **Leakage-safe by construction:** every feature row records when its inputs were published,
  and a mandatory test fails if anything was published after the forecast cutoff.
- **Calibrated uncertainty:** quantile LightGBM with conformal calibration keeps the P10–P90
  interval near its 80 % target in the backtest.
- **Closed MLOps loop:** daily evaluation, performance and drift monitoring, automatic
  retraining, and a promotion gate where a new model must beat the champion.
- **Safe delivery:** CI with strict typing and a Docker stack test; deployment only after green
  CI, with a smoke test that waits for the new commit to be live; one-click model rollback.
- **Zero running cost:** GitHub Actions, Neon, DagsHub, Render, Streamlit Cloud and GitHub Pages.

## Live demo

| | |
|---|---|
| Dashboard | https://gridsense-forecast.streamlit.app |
| API (OpenAPI docs) | https://gridsense-api-du5t.onrender.com/docs |
| Drift reports, daily summary, usage | https://ramrachai-marma.github.io/Gridsense/ |

> **Free hosting:** both services would sleep when nobody uses them. A scheduled headless
> browser visit keeps the dashboard awake and a ping keeps the API awake (decision #71). If the
> API is ever starting up, the dashboard shows "Waking up the API…" and retries on its own.

## Contents

[Highlights](#highlights) · [Results](#results) · [Architecture](#architecture) · [How it works](#how-it-works) ·
[MLOps lifecycle](#mlops-lifecycle) · [Operations guide](#operations-guide) ·
[Run it locally](#run-it-locally) · [Repository layout](#repository-layout) ·
[Production log](#production-log) · [Decision log](#decision-log) ·
[Data and attribution](#data-and-attribution)

## Results

Walk-forward backtest over 180 delivery days (2026-06-02 to 2026-11-28). The model is refit
every 28 days and only sees data published before each day's cutoff. The table shows the first
champions (v1). The weekly retrain replaces a champion only when a challenger passes the
promotion gate: price **v3** has been the champion since 7 Dec 2026. The live versions are
always at [`/api/v1/model`](https://gridsense-api-du5t.onrender.com/docs).

| Target | Model | MAE | P10–P90 coverage (goal 0.80) | Skill vs. seasonal-naive |
|---|---|---|---|---|
| Price (EUR/MWh) | **LightGBM quantile (champion)** | **27.86** | 0.785 | **0.48** |
| | naive-1d (yesterday's same slot) | 38.05 | – | – |
| | seasonal-naive-7d (last week's same slot) | 53.59 | – | – |
| Renewable share (pp) | **LightGBM quantile (champion)** | **8.86** | 0.800 | **0.63** |
| | seasonal-naive-7d | 23.92 | – | – |
| | TSO day-ahead forecast (benchmark) | 4.09 | – | – |

- **Business value:** following the recommendation to charge an 11 kW / 44 kWh electric car
  overnight (18:00–07:00) costs 6.31 EUR on average instead of 9.14 EUR when charging at once.
  That is **2.83 EUR (31 %) saved per day, or 96 % of the saving a perfect forecast would
  reach** (all costs at actual prices).
- **Honest benchmark:** the renewable-share model does not beat the grid operators' own
  forecast. That forecast is published at 18:00, hours after the GridSense cutoff, so it
  knows more. It is kept as the reference.
- **In production:** the first live weeks and every incident are tracked in the
  [production log](#production-log). The daily scores are at
  [daily_summary.csv](https://ramrachai-marma.github.io/Gridsense/daily_summary.csv).

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    EC[Energy-Charts<br/>prices, generation,<br/>TSO forecasts]
    OM[Open-Meteo<br/>weather forecasts]
  end
  subgraph Jobs["GitHub Actions + cron-job.org"]
    ING[ingest_forecasts<br/>07:15-10:15]
    FC[forecast_daily<br/>10:40]
    PR[ingest_prices<br/>13:15+]
    EV[evaluate_daily]
    MON[monitor<br/>17:10]
    RT[retrain<br/>Sunday / triggered]
    US[usage<br/>monthly]
  end
  DB[(Neon Postgres)]
  REG[(DagsHub<br/>MLflow registry<br/>+ DVC)]
  API[FastAPI<br/>Render]
  UI[Streamlit<br/>dashboard]
  PAGES[GitHub Pages<br/>drift reports]
  ISSUE[GitHub issue<br/>alerts by e-mail]

  EC --> ING & PR
  OM --> ING
  ING & PR --> DB
  DB --> FC --> DB
  REG --> FC
  DB --> EV --> DB
  DB --> MON --> PAGES
  MON -- rule fired --> RT
  MON & RT --> ISSUE
  DB --> RT --> REG
  DB --> US
  DB & REG --> API --> UI
```

| Layer | Tools |
|---|---|
| Data | Energy-Charts API, Open-Meteo, pandera validation, PostgreSQL 16 (Neon), raw-response cache, DVC snapshots |
| ML | one `build_features` function for training and serving, LightGBM quantile regression, conformal calibration, Optuna, SHAP, walk-forward backtest |
| Registry | MLflow on DagsHub: experiments, model versions, `champion` / `challenger` / `previous_champion` aliases |
| Serving | FastAPI (Docker, Render), Streamlit dashboard that only talks to the API |
| Operations | GitHub Actions (CI, CD, scheduled jobs), cron-job.org triggers, Evidently drift reports on GitHub Pages, alerts as a GitHub issue |
| Quality | ruff, mypy (strict), pytest (unit, data, integration against Postgres), leakage tests, Docker stack test in CI |

Everything runs on free tiers. Azure Container Apps stays the documented production option
(decision #51).

## How it works

### Time and leakage

- All timestamps are stored in UTC. Europe/Berlin only defines the delivery day, which has 92,
  96 or 100 slots (daylight saving). Slots are always derived from the day, never assumed.
- **Forecast cutoff: D-1 10:30 Europe/Berlin** (decision #69). A feature may only use data
  published, or forecasts issued, at or before the cutoff. Every feature row carries the latest publication
  time of its inputs (`input_max_time_utc`), and a mandatory test fails if it lies after the
  cutoff.
- Every external forecast is stored with its `issue_time_utc`, so training uses exactly what was
  known at the cutoff. Prices of day X count as known from X-1 13:00 (after the auction).
- Prices before 2025-10-01 are hourly. They are split into 4 slots and flagged
  `is_upsampled=true`.

### Features

- Calendar: slot of day, hour, weekday, weekend, German public holiday, bridge day.
- Price lags: same slot yesterday and a week ago, the 7-day slot mean, and yesterday's mean,
  spread, minimum and maximum.
- Load forecast of the grid operators, issued before the cutoff.
- Weather forecasts: wind speed at 100 m, radiation, temperature and cloud cover, as a mean over
  six German locations.
- Missing-input flags. LightGBM handles missing values natively.

### Models

- **Baselines first:** naive-1d and seasonal-naive-7d.
- **Main model:** one global LightGBM per quantile (0.1, 0.5, 0.9), with Optuna-tuned
  parameters. Quantiles are sorted per slot so they never cross.
- **Calibration:** P10/P90 are conformally calibrated on held-out days, then re-calibrated daily
  from the model's own recent errors.
- Each training run logs a DVC snapshot of its data, the backtest metrics and the SHAP drivers
  to MLflow.

### Decision engine

`POST /api/v1/recommend` searches every contiguous window for a load (energy, power and a
deadline window) and scores it on cost and renewable share with a user-set weight. It works in
P50 mode, or in P90 mode for risk-averse users. Slots whose auction prices are already published
use the real price.

### Exploratory findings

From `notebooks/01_eda.ipynb` (DE-LU, 2022-01-01 to 2026-11-28, 172,041 slots):

1. **A "duck curve" shapes the day.** There is a morning peak, the cheapest slots fall at
   13:00–14:00 (solar) and the dearest at 19:00–20:00. Weekends are about 40 EUR/MWh cheaper.
2. **Negative prices are now normal.** They rose from 276 slots in 2022 to 2,299 in 2025, about
   80 % of them between 10:00 and 17:00 from April to August. That is why MAE is used and MAPE
   is not.
3. **Residual load drives the price (merit order).** It correlates with the price at 0.61–0.87,
   and the P10–P90 spread widens with it, so the intervals must be conditional.
4. **Solar has replaced wind as the main price driver.** Its correlation with the price went
   from −0.07 in 2022 to about −0.5 in 2025–2026.
5. **The 15-minute switch on 2025-10-01 changed the series.** Price variation inside the hour
   appeared, so `is_upsampled_history` is a feature.

## MLOps lifecycle

| Stage | What happens |
|---|---|
| **CI** (`ci`) | On every push: ruff, mypy, unit, data and integration tests against Postgres, and a full Docker stack test. |
| **CD** (`deploy`) | Starts after a green CI on `main`. It migrates Neon (alembic), triggers the Render deploy hook for that exact commit, and a smoke test waits until `/api/v1/health` reports the new version. The Streamlit dashboard redeploys from `main` on its own. |
| **Ingestion** | Weather and TSO forecast snapshots before the cutoff, auction prices and actuals after 13:00, each validated with pandera and stored idempotently. |
| **Serving** | `forecast_daily` writes tomorrow's P10/P50/P90 for both targets, issued at the cutoff. The API serves stored forecasts and never computes them itself. |
| **Evaluation** | `evaluate_daily` scores each delivered day: MAE, RMSE, pinball loss, coverage, baseline MAE, skill and top-k hit rate. |
| **Monitoring** | Every evening: the rolling 7-day MAE divided by the champion's backtest MAE. A day is degraded above 1.3×, and 3 degraded days in a row raise an alert. |
| **Drift** | Evidently compares the live features of the last 7 forecast days with the training data, and publishes the report on GitHub Pages. |
| **Alerts** | A failed workflow, a fired error or drift rule, or a promotion decision is posted to the GitHub issue "GridSense alerts", which GitHub e-mails to the owner. A Discord/Slack webhook can be set instead. |
| **Retraining** | Weekly on Sunday, and also triggered by the monitor when a rule fires (with a 7-day cooldown). |
| **Promotion gate** | The challenger is promoted only if its MAE ≤ 0.98 × the champion's on the same 28 days, its coverage is within 0.80 ± 0.05, and the data and model tests pass. The decision is logged in MLflow and in the alert. |
| **Rollback** | One workflow run moves the `champion` alias back to any earlier version. |

Every scheduled job is idempotent: it runs only inside its Europe/Berlin window, skips work that
is already done, and records each run (success, skipped, waiting or failed, with details) in
`pipeline_runs`.

## Operations guide

### What runs when

GitHub cron runs in UTC and often starts late, so every job fires at several UTC times and
decides for itself whether it is inside its Berlin window. cron-job.org triggers the
morning jobs, the price ingestion and the monitor on time. Berlin is UTC+1 in winter and UTC+2 in summer.

| Workflow | Trigger (UTC) | Berlin time | Window (Berlin) | Done when |
|---|---|---|---|---|
| `ingest_forecasts` | cron-job.org; backup cron `15 5,6,7,8,9 * * *` | 07:15, 08:15, 09:15, 09:45, 10:15 | 07:00–10:30 | today's snapshot is complete (tomorrow has load + weather for every slot) |
| `forecast_daily` | cron-job.org; backup cron `40 8,9,10,13 * * *` | 10:40 | from 10:30 | tomorrow's forecast issued at the cutoff is stored |
| `ingest_prices` | cron-job.org; backup cron `10,40 11-15 * * *` | every 30 min, 13:15–15:45 | 13:00–23:59, gives up after 16:00 | tomorrow's auction prices are complete |
| `evaluate_daily` | after each `ingest_prices` run | – | – | the day is scored |
| `monitor` | cron-job.org; backup cron `10 15,16,17 * * *` | 16:10–19:10 | from 17:00 | it ran today |
| `retrain` | `0 1,2,3 * * 0`, or dispatched by `monitor` | Sunday 02:00–05:00 | Sunday from 02:30 | this ISO week is retrained |
| `usage` | `0 6 1 * *` | 1st of the month, 07:00 | – | this month is reported |
| `ci` / `deploy` | push to `main` / green `ci` | – | – | – |
| `alerts` | any workflow above fails | – | – | – |
| `rollback` | manual only | – | – | – |
| `keep_awake` | `17 */2 * * *` | every 2 hours | – | the dashboard rendered in a headless browser |
| API ping | cron-job.org, GET `/docs` | every 10 min | – | – |

### Runbook

<details>
<summary>Show manual runs, rollback, restarts, free-tier limits and secrets</summary>

#### Run a job by hand

- **GitHub:** Actions → *workflow* → **Run workflow**. A manual run ignores the time window;
  tick **force** to redo work that is already done. `monitor` also accepts `alert_ratio` and
  `drift_threshold`, which override the thresholds for that one run.
- **Locally**, against any database set in `DATABASE_URL`:
  `make flow FLOW=ingest|forecast|prices|evaluate|monitor|retrain [FORCE=1]`, or
  `uv run python -m flows.usage --manual`.

#### Roll back a model

1. Find the version to restore in the DagsHub model registry (`gridsense-price` or
   `gridsense-renshare`).
2. Run Actions → **rollback** → Run workflow with the target, the version and a reason. Or run
   it locally: `make rollback VERSION=3 TARGET=price` (with `MLFLOW_TRACKING_*` set).
3. The next `forecast_daily` uses the restored champion. `GET /api/v1/model` shows the active
   version.

#### Restart a sleeping or stuck service

| Service | Symptom | Action |
|---|---|---|
| API (Render) | first request is slow, then 502/504 | Normal cold start: wait up to a minute. If it persists: Render dashboard → `gridsense-api` → **Manual Deploy → Deploy latest commit**, or Actions → **deploy** → Run workflow. |
| Dashboard (Streamlit) | "This app has gone to sleep" | Should not happen while `keep_awake` runs. Click **Yes, get this app back up!**, then check Actions → **keep_awake**. |
| Database (Neon) | first query takes a few seconds | Normal: Neon scales to zero after 5 minutes idle and wakes up on the next connection. |
| Scheduled jobs | GitHub disabled the cron after 60 days without activity | Actions → *workflow* → **Enable workflow**. The cron-job.org triggers keep the morning jobs running anyway. |

#### Free-tier limits and how to check them

| Service | Free limit | Current use | How to check |
|---|---|---|---|
| Neon Postgres | 1 GB storage per project, 100 CU-hours a month | 567 MB at launch, then almost flat: unread weather snapshots are pruned daily (#70) | the monthly `usage` job ([usage.csv](https://ramrachai-marma.github.io/Gridsense/usage.csv)) warns at 70 %; Neon console → Project → **Monitoring** shows compute hours |
| DagsHub | MLflow + DVC storage (about 20 GB on the free plan) | MLflow runs and DVC snapshots | DagsHub repository → **Settings → Storage** |
| Render | 750 instance hours a month; sleeps after 15 min idle | one web service kept awake: ~744 hours a month | Render dashboard → **Billing → Usage** |
| GitHub Actions | unlimited minutes for public repositories | all workflows | Actions → **Usage metrics** |
| GitHub Pages | 1 GB site, 100 GB transfer a month | about 30 reports × 4 MB | Settings → **Pages** |
| Streamlit Community Cloud | free public apps; sleep without visitors | one app, visited every 2 hours by `keep_awake` | share.streamlit.io → **My apps** |

**If Neon passes 70 %:**
- Unread weather snapshots are already deleted every day (#70). Deleted rows free space inside
  Postgres for new rows, so the database stops growing, but its size does not shrink by itself.
- Run `VACUUM FULL weather_forecast` once from the Neon SQL editor to give the space back.
- Or shorten what is kept in Neon. The full history stays in the DVC snapshots.

#### Secrets

Values only live in GitHub Actions secrets, Render, Streamlit and cron-job.org, and are never
committed.

| Secret | Where |
|---|---|
| `DATABASE_URL` | GitHub, Render |
| `MLFLOW_TRACKING_URI` / `USERNAME` / `PASSWORD` | GitHub, Render |
| `RENDER_DEPLOY_HOOK_URL` | GitHub |
| `GRIDSENSE_API_KEY` | Render, Streamlit (protects `POST /recommend`) |
| `ALERT_WEBHOOK_URL` (optional) | GitHub |
| fine-grained PAT, Actions write | cron-job.org only (expires 2027-12-05) |

</details>

## Run it locally

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) and `make`. Docker is optional.

```bash
git clone https://github.com/Ramrachai-Marma/Gridsense.git && cd Gridsense
cp .env.example .env          # local defaults work as they are
make setup                    # uv sync + pre-commit hooks
make up                       # PostgreSQL 16 + MLflow, no Docker needed
make migrate                  # create the tables
make backfill                 # history since 2022 from Energy-Charts and Open-Meteo (takes a while)
make train TARGET=price       # backtest, train and register the champion
make forecast                 # store tomorrow's forecast
make serve                    # API on http://localhost:8000/docs
make dashboard                # dashboard on http://localhost:8501
make test                     # the whole test suite
```

`make up-docker` starts the same stack in Docker: database, MLflow, migrations, API, dashboard
and flows.

## Repository layout

```text
src/gridsense/
  ingestion/     Energy-Charts and Open-Meteo clients, rate limit, retries, raw cache
  validation/    pandera schemas
  features/      build_features: the single feature function for training and serving
  models/        baselines, LightGBM quantiles, calibration, training, registry, promotion
  evaluation/    metrics, walk-forward backtest, business backtest
  decision/      load-window optimizer
  monitoring/    performance rule, Evidently drift, alerts and retrain trigger, usage
  api/           FastAPI app, schemas, dependencies
flows/           scheduled jobs (ingest, forecast, prices, evaluate, monitor, retrain, usage)
dashboard/       Streamlit app
migrations/      alembic
configs/         base.yaml: every threshold and schedule
tests/           unit, data and integration tests
docker/          API, dashboard and flows images
.github/         CI, CD and scheduled workflows
notebooks/       exploratory analysis
```

## Production log

First week live on the free stack: **Mon 7 Dec – Sun 13 Dec 2026** (delivery days).
The week succeeds when all 7 days have a forecast produced automatically **and** evaluated.

Daily check (read-only, ~5 s): `DATABASE_URL=<neon url> uv run python scripts/daily_check.py`
prints each delivery day's verdict (OK / PENDING / MISSING FORECAST / INCOMPLETE /
NOT EVALUATED / WORSE THAN BASELINE) and every job of the last 24 h that did not succeed.

### Live week

| Date | Workflow | Status | Problem | Fix |
|---|---|---|---|---|
| 2026-12-08 | ingest_forecasts | found | All four snapshots (07:15–09:45) had weather for every slot of 9 Dec but **0 of 96 load slots**: the grid operators publish the day-ahead load forecast at about 10:00, so it can never be stored before a 10:00 cutoff, while training treats it as known at 10:00 | Cutoff moved to 10:30, with a fifth snapshot at 10:15 and the forecast at 10:40 (#69). The 9 Dec forecast (price champion v3) was still stored on time |
| 2026-12-08 | ingest_prices | missed | GitHub cron started `ingest_prices` only once in two days (01:26 at night, outside its window), so the 9 Dec auction prices were not stored and the evaluations of 6–8 Dec stayed pending | Prices ingested by hand; cron-job.org now also triggers `ingest_prices` every 30 minutes from 13:15 to 15:45 (#69) |
| 2026-12-07 | ingest_forecasts / monitor (drift) | diagnosed | Drift share 0.71 explained: 5 provider columns are empty in training too (never used), and `load_fc_mw` was 0 % live vs 100 % in training, because the 07:15 snapshot runs before tomorrow's load forecast is published and the later runs skipped | Snapshot re-fetches until tomorrow has load + weather and records its coverage; drift leaves never-used columns out (#65); cron-job.org trigger added at 09:45 |

### Incidents fixed before launch (29 Nov – 6 Dec 2026)

<details>
<summary>Show the pre-launch incidents and their fixes</summary>

| Date | Workflow | Status | Problem | Fix |
|---|---|---|---|---|
| 2026-12-02/03 | forecast_daily | missing | No forecast stored for delivery days 2 and 3 Dec (before the late-cron fixes; cause not investigated further) | Counted as pre-launch; the live week starts 7 Dec |
| 2026-11-30 to 12-02 | API (Render) | failed deploy | Health-check timeout: `Could not parse SQLAlchemy URL`, a malformed `DATABASE_URL` pasted into Render | Value re-entered, manual deploy |
| 2026-12-02 to 12-06 | API (Render) | degraded | Champions `null`, `/model` 404: DagsHub answered 401, because the pasted token had an invisible trailing newline | Champion lookup errors logged (#57); MLflow credentials cleaned of whitespace, quotes, `KEY=` (#58) |
| 2026-12-04/05/06 | all scheduled | skipped | GitHub cron started 5–8 h late, so jobs fell outside their Berlin windows; `ingest_prices` and `retrain` skipped | Windows stay open until 23:59 for catch-up (#59); cron-job.org triggers `ingest_forecasts` and `forecast_daily` on time (#61) |
| 2026-12-04, 06 | forecast_daily | wrong output | Forecasts built on empty price lags (prices not ingested): price p50 ≈ 48–53 €/MWh vs actual 491 and 259 | Prices back-filled 30 Nov–6 Dec, 7 Dec forecast re-issued at the same cutoff; the job now refreshes its price inputs and refuses to store a forecast if they are incomplete (#60) |
| 2026-12-06 | forecast_daily | wrong output | Renewable share forecast could exceed 100 % | Share P10/P50/P90 clipped to 0–100 % (#59) |
| 2026-12-06 | retrain | skipped | Weekly retrain for W49 skipped (late cron) | Runs next Sunday, or by hand: Actions → retrain → Run workflow |
| 2026-12-06 | monitor (drift, 8.2) | found | First drift check: live features of the last 7 forecast days have the grid-operator forecasts (wind, solar, residual load, provider renewable share) **100 % empty** and weather ~85 % missing; drift share 0.71. Very likely the main reason the live MAE (7 Dec: 92) is far above the backtest MAE (28) | Diagnosed 7 Dec: the provider wind/solar columns are empty in training too (never used); the real gap was the missing load forecast and late weather snapshots, fixed by #65 |
| 2026-12-06 | deploy | new | Manual deploys only | CD: green CI on `main` → migrate → Render deploy hook → smoke test waits for the new commit (#62) |

</details>

## Decision log

Every deviation from, or clarification of, the original design specification, with the
alternatives considered and the reason. "Spec", "Section n" and "Step n" refer to that
specification and its build plan. Good places to start:

- **Leakage and calibration:** #33, #35, #36, #40, #41
- **Promotion, monitoring and retraining:** #54, #63–#66
- **Free-tier operation:** #51, #59, #61, #62, #69–#71, #78, #80

<details>
<summary>Show all 80 decisions</summary>

| # | Date | Decision | Alternatives considered | Reason |
|---|------|----------|-------------------------|--------|
| 1 | 2026-11-28 | Forecast cutoff 10:00 Europe/Berlin | 08:00, 11:00 | Before auction gate closure; enough weather updates available |
| 2 | 2026-11-28 | Up-sample hourly history to 15-min with flag | Train only on 15-min data | More history; flag lets the model learn the difference |
| 3 | 2026-11-28 | MAE + pinball as main metrics | MAPE | Negative prices |
| 4 | 2026-11-28 | `requires-python = ">=3.12"` (spec says 3.11+); project venv uses Python 3.12 via uv | Keep >=3.11 with older pins | Latest stable shap (0.54.1) requires Python >=3.12, and spec asks for latest stable versions. System Python 3.14 not used because not all ML wheels support it yet |
| 5 | 2026-11-28 | Repo root is `gridsense/` inside the workspace; add `.gitkeep` to empty folders (`notebooks/`, `tests/data`, `tests/integration`, `tests/fixtures`) | No placeholder files | Git does not track empty folders; tree must match Section 7 |
| 6 | 2026-11-28 | Makefile targets for later phases print "Not implemented yet - see Step X" | Omit targets | Phase 1 requires all targets to exist; they are filled in their steps |
| 7 | 2026-11-28 | Architecture figure added later; it is the Mermaid diagram in this README (#68) | Placeholder image | Figure 1 cannot be extracted from the PDF on this machine (no poppler); a Mermaid diagram renders on GitHub and stays editable |
| 8 | 2026-11-28 | Nested config keys overridden by env vars as `SECTION__KEY` (no prefix, so Section 19 names like `DATABASE_URL` work unchanged); optional `GRIDSENSE_CONFIG_DIR` | Prefix all vars with `GRIDSENSE_` | Keeps the spec's env var names exactly; config dir must be relocatable for Docker and tests |
| 9 | 2026-11-28 | `timeutils.to_utc/to_local` reject naive datetimes; `tzdata` is a direct dependency | Treat naive as UTC or as local | Silent guessing is the classic source of DST/leakage bugs; slim containers lack an OS tz database |
| 10 | 2026-11-28 | `make up` starts PostgreSQL 16 (portable EDB binaries) + MLflow natively via `scripts/local_services.py`; Docker version kept as `make up-docker` | Docker only | Docker Desktop/WSL2 not available on the dev machine yet; the full project had to run locally first. Data folder lives in %LOCALAPPDATA%\gridsense because OneDrive sync corrupts live database files |
| 11 | 2026-11-28 | MLflow uses its own database `mlflow` (same server); 1 worker in local mode | Share the `gridsense` database | MLflow and GridSense both use Alembic with an `alembic_version` table; separate databases avoid the clash. Multi-worker uvicorn is unreliable as a detached process on Windows |
| 12 | 2026-11-28 | `renewable_share`: surrogate `id BIGSERIAL` PK + `UNIQUE NULLS NOT DISTINCT (ts_utc, kind, issue_time_utc)` | Sentinel issue time for actuals; split into two tables | Spec PK includes a column that is NULL for actuals; PostgreSQL makes PK columns NOT NULL. PG15+ unique constraint keeps the same uniqueness and upsert target |
| 13 | 2026-11-28 | Raw cache file name `{fetch_ts}_{params_hash}.json` inside the Section 8 layout `data/raw/{source}/{endpoint}/{YYYY}/{MM}/`; YYYY/MM = fetch time; endpoint `/v2/price` stored as folder `v2_price` | Separate index table | Section 6.1 requires lookup by endpoint + parameters; the hash in the name makes the lookup a glob. Non-200 calls are logged to `raw_api_responses` with empty `storage_path` (column is NOT NULL, no body saved) |
| 14 | 2026-11-28 | Retry policy: 6 attempts, backoff 1, 2, 4, ... s capped at 120 s; Retry-After (seconds or HTTP date) wins; retries also pass through the rate limiter | Fixed waits | Spec 6.1: honour Retry-After, exponential backoff, never exceed 2 calls/min |
| 15 | 2026-11-28 | Price review range and the 15-min switch date live in config (`validation.price_review_min/max`, `validation.resolution_change_date`) | Constants in code | Rule: no thresholds in code. Out-of-range prices raise a pandera warning and are kept |
| 16 | 2026-11-28 | Up-sampled rows keep `resolution_min = 60` (original product) and set `is_upsampled = true`; every 60-min row is split into 4 equal slots | Set resolution 15 after up-sampling | Section 8 comment says resolution_min is the original resolution; flag lets models tell the two apart |
| 17 | 2026-11-28 | Timestamps in DataFrames are `datetime64[us, UTC]` | ns precision | pandas 3 default; schema enforces one unit so joins never mismatch |
| 18 | 2026-11-28 | Provider-forecast issue times: live snapshots = real fetch time; back-filled day-ahead history = D-1 at the EU 543/2013 publication deadline (wind/solar 18:00, load 10:00 local; config `backfill_forecast_issue_local`). `forecast_type` is kept in `source` (e.g. `energy_charts:day-ahead`) | Use the target day as issue time; ignore issue time for history | API returns no issue time. Using the latest legal publication time can never leak: historical wind/solar day-ahead forecasts are correctly unavailable at the 10:00 cutoff, so training on history falls back to weather features as Section 10 prescribes |
| 19 | 2026-11-28 | Renewable-share provider forecast read from v1 `/ren_share_forecast` | `/v2/ren_share_forecast` | v2 returned HTTP 500 on 5 tries (2026-11-28 01:15-01:22 CET) while v1 returns the same series. Revisit when v2 is fixed |
| 20 | 2026-11-28 | All `public_power` MW series are stored in `generation_actual` (19 types incl. residual_load); null provider-forecast values are not stored | Only wind/solar/load | Extra types are cheap and useful for EDA; a forecast that does not exist yet must not create a row with an issue time |
| 21 | 2026-11-28 | Database sessions use `timezone=UTC` | Server default (Europe/Berlin locally) | Rule: timestamps in UTC; avoids local-time surprises in queries |
| 22 | 2026-11-28 | Weather: live = Open-Meteo `/v1/forecast` (15-min, issue = fetch time); history = Previous Runs API `*_previous_day2` with issue = valid - 48 h + 6 h, full coverage from 2024-03-01 (`weather.history_start`). Historical Forecast API and archive are not used | Historical Forecast API for back-fill (spec 6.3 suggestion) | The Historical Forecast API stitches the first hours of each run (close to observed weather) and would leak. `previous_day1` leaks for slots after ~04:00 on D; `previous_day2` is always issued before the D-1 10:00 cutoff (tested). Training data before 2024-03-01 has no weather forecasts and uses the `*_missing` fallback |
| 23 | 2026-11-28 | Open-Meteo terms accepted for this non-commercial portfolio project (free tier < 600/min, 5,000/h, 10,000/day; client limited to 60/min); attribution "Weather data by Open-Meteo.com" (CC BY 4.0) stored as the license of every call; wind speeds in m/s | Paid API key | Project has no ads or subscriptions; terms checked 2026-11-28 |
| 24 | 2026-11-28 | Until cloud deployment (Step 7.3) the daily `ingest_forecasts` runs via a Windows scheduled task (`scripts/schedule_daily_ingest.ps1`, 09:30, catch-up after sleep) that starts local services and the Prefect flow with an ephemeral Prefect server; launched with `uvw.exe` (no console window) and logging to `%LOCALAPPDATA%\gridsense\daily_ingest.log` | Long-running `flow.serve()` process; Prefect server + worker | Survives reboots and sleep without a process that must stay open; no admin rights. A console-based task was killed with 0xC000013A when its window closed |
| 25 | 2026-11-28 | `pipeline_runs` rows are written at the end of a run (status success/failed + details JSON incl. row counts and errors); one failing source does not stop the other snapshot | Insert 'running' row at start | Section 8 allows only success/failed; partial data is better than none for forecast history |
| 26 | 2026-11-28 | Backfill: monthly chunks for prices, generation, day-ahead provider forecasts (from 2022-01-01) and weather (from 2024-03-01); per-source checkpoint `data/backfill_checkpoint.json` written after every closed month; the open (current) month is always refreshed and never checkpointed | Daily chunks; one checkpoint for all sources | Energy-Charts allows ~2 calls/min: monthly chunks keep the full run at ~2 h (59 months x 6 calls). Per-source checkpoints make a crash in one source cost at most one month |
| 27 | 2026-11-28 | `renewable_share.share_pct` may exceed 100 % (only negatives are rejected) | Warn above 100 % | Real data has hours with renewable generation above load (exports), e.g. 101.6 % in 2022 |
| 28 | 2026-11-28 | SMARD cross-check on 5 sample days (2022-06-15, 2023-12-24, 2025-03-30 DST, 2025-10-26 DST 15-min, 2026-11-20): Energy-Charts equals SMARD within 0.01 EUR/MWh on every slot | Cross-check only 15-min days | Covers both resolutions and 92/96/100-slot days |
| 29 | 2026-11-28 | Stored forecasts must satisfy `issue_time_utc < ts_utc` (pandera check on weather, generation and renewable-share forecasts); live snapshot rows for slots that had already started at fetch time are dropped before storage. 654 such rows from early snapshots were deleted | Keep them (the cutoff filter would ignore them anyway) | A "forecast" of a past slot is really an observation; the rule makes "no data after the cutoff" checkable on the stored data itself. ApiClient gained an injectable `clock` so tests do not depend on the wall clock |
| 30 | 2026-11-28 | EDA in `notebooks/01_eda.ipynb` with matplotlib (PNG outputs saved in the notebook); notebook tools in an optional `notebook` dependency group (`make eda`); `.env` is also read from the project root so the notebook kernel (cwd `notebooks/`) finds it | plotly in the notebook; notebook deps in `dev` | PNGs render on GitHub without a JS runtime; CI does not need Jupyter. Note: stop `make down` before `uv sync` on Windows - the running MLflow server locks files in `.venv` |
| 31 | 2026-11-28 | Baselines: "same slot" = same local wall-clock time (100-slot day: first 02:xx; reference day without 02:xx: last earlier price, 01:45); P50 = the naive value itself; P10/P90 = P50 + empirical 10/90 % quantiles of the baseline's residuals pooled over all slots of the previous 28 delivery days; quantiles sorted per slot. Only prices of delivery days < D are used (all known at the D-1 10:00 cutoff) | Slot-position matching; residual quantiles per hour; P50 = P50 + median residual | Wall-clock matching is what "same slot" means to a user and keeps DST days usable; pooled residuals are robust with 28 days; keeping P50 = naive value makes "baseline MAE" the textbook benchmark for skill |
| 32 | 2026-11-28 | Metrics reject NaN/empty/mismatched inputs; aggregate MAE/pinball/coverage are slot-weighted over days, RMSE recombined from daily MSE, top-k hit rate averaged per day (k = 16) | Skip NaN silently | A silently dropped slot would flatter the model; top-k is a per-day decision metric |
| 33 | 2026-11-28 | Leakage rule for prices made explicit: a price of delivery day X is "known" from X-1 13:00 local (`market.price_publication_local_time`; SDAC gate closure 12:00 CET, results ~12:45). The backtest gives models only rows with `available_at <= cutoff(D)`, i.e. delivery days up to D-1 | Filter on `ts_utc < cutoff` | `ts_utc < cutoff` would wrongly admit D-1 slots before 10:00 only, and would not express when a value became public; the availability column is what the mandatory leakage test asserts on. The 10:00 cutoff stays 2 h before gate closure (spec 9) |
| 34 | 2026-11-28 | Backtest engine: models implement `fit(history, D)` / `predict(history, D)` and never see rows after the cutoff; refit on the first test day and every `retrain_every_days`; test period = the latest `test_days` complete days; slots without an actual are counted (`n_missing`) and not scored; skill always vs seasonal-naive-7d; one MLflow run per model in `gridsense-backtests` with params, aggregate metrics, daily MAE/coverage as steps, predictions Parquet + daily CSV | Separate scripts per model; evaluation_daily table for backtests | One engine for baselines and LightGBM (Phase 4); `evaluation_daily` is kept for live daily evaluation (Phase 6) |
| 35 | 2026-11-28 | Features: `build_features` = load inputs -> `compute_features` (filter rows with `available_at <= as_of`, compute, then `assert_no_leakage`). Each row carries `input_max_time_utc` (latest publication time of any input it used) plus `as_of_utc`; the leakage test asserts `input_max_time_utc <= as_of` for every row. Price lags match the same local wall-clock slot (as the baselines); missing inputs stay NaN (LightGBM handles NaN). Holidays: nationwide German public holidays from `holidays`; bridge day = Mon before / Fri after a holiday | Compare slot timestamps with as_of; regional holidays | Slot timestamps of D-1 are after the cutoff although the prices are public since D-2 13:00 - the publication time is the correct "input timestamp". Lineage makes the check independent of the filter, so a filter bug is caught (deliberate-leak tests) |
| 36 | 2026-11-28 | Forecast/weather features use the latest issue with `issue_time_utc <= as_of` per slot (and per location/variable for weather); weather = equally weighted mean over the 6 configured locations; `wind_fc_mw` needs both onshore and offshore; `wind_fc_change_1d` = wind forecast minus actual wind at the same slot on D-1, or D-2 where D-1 is not public yet (actuals treated as public 180 min after the slot end, `ingestion.actual_generation_lag_minutes`, observed ~2 h on 2026-11-28); missing provider forecasts stay NaN with `*_missing = 1`, weather is the fallback | Fill gaps with older issues or other days; wind = onshore only | Checked live on 2026-11-28 16:22 CET: Energy-Charts has no day-ahead or week-ahead wind/solar for D before 18:00 on D-1 (HTTP 404), and "current" covers only today, so at the 10:00 cutoff wind/solar/ren-share provider forecasts are structurally missing; load (EU deadline 10:00) is borderline - to monitor: if the 09:30 snapshot never has load for D, training (back-fill issue = 10:00) and serving would differ |
| 37 | 2026-11-28 | LightGBM: one global model per quantile, spec 11.3 start parameters in `model.lgbm_params` (+ `subsample_freq: 1` so `subsample` takes effect, `random_state: 42`); early stopping (100 rounds) on the last 28 days of the expanding training window, then refit on the whole window with the best tree count (`model.refit_full_window`); trained from a cached feature table (`data/features/features_v{version}_{first}_{last}.parquet`) in which each row is built as of its own day's cutoff; `fit` re-checks every training row against the cutoff of D | Keep the early-stopped model (misses the newest 28 days); rebuild features per test day | Refit uses the most recent weeks, which matter most after regime changes; one feature build (~5 min) serves all refits; the extra check makes a stale or wrong cache fail loudly. P50 backtest (180 days): MAE 28.05 vs 38.05 naive-1d and 53.59 seasonal-naive-7d |
| 38 | 2026-11-28 | Quantile model `lgbm_quantiles`: three global LightGBM models (alpha 0.1/0.5/0.9) with the same features and early stopping; outputs sorted per slot (p10 <= p50 <= p90). Point-only models report no interval metrics (metrics skip p10/p90 when absent) | Conformal intervals; monotone constraints | Sorting is what the spec prescribes and is cheap; pinball/coverage come from the same backtest engine as the baselines |
| 39 | 2026-11-28 | Training pipeline in `models/training.py` (`make train`, `--tune`): DVC snapshot of features+target in `data/snapshots/{dataset}/` (DVC cache outside OneDrive via `.dvc/config.local`), Optuna TPE (seed 42, max 50 trials, start values enqueued) on the 56 days before the backtest test period with refits every 28 days and no full-window refit inside trials, every trial a nested MLflow run; then quantile backtest, final fit, SHAP summary of p50 on the last 28 days, pyfunc `QuantileModel` registered as `gridsense-price`; alias `champion` only if none exists, else `challenger` until the gate (Step 7.2). Runs tag `git_sha` (+`-dirty`), `config_hash` (SHA-256 of the effective config without secrets), `feature_version`, `dvc_snapshot_id` | Tune on the test period; tune on the full 180-day backtest; one module per target | Tuning on the test period would overstate results; a full backtest per trial would take ~7 h. Spec lists no file for the pipeline - `models/training.py` sits next to `registry.py` and is reused by the retrain flow later. `.gitignore` `data/` also hid `tests/data/` - anchored to `data/*` and the data tests now run in CI (commit 062c8d5) |
| 40 | 2026-11-28 | Conformal calibration of p10/p90 (`model.conformal_calibration`): the early-stopped quantile model (trained without the last 28 validation days) predicts those days; the empirical q-quantile of `y - pred_q` is added to all later p_q predictions (split-conformal / CQR, per tail, time-ordered so no leakage); p50 is never shifted | Keep raw LightGBM quantiles; widen symmetrically; tune alpha | Uncalibrated backtest (180 days): coverage 0.639 instead of 0.80 - 12.6 % below p10 (ok) but 23.5 % above p90, worst in volatile autumn (Nov 32 %), p90 models early-stop after a median 250 trees. Spec 17 requires coverage within 0.80 +- 0.05 for promotion. The validation days are the most recent regime, so the correction adapts at every refit |
| 41 | 2026-11-28 | Daily rolling conformal calibration on top of the model output (`models/calibration.py`, `model.rolling_calibration`): width-scaled scores of the model's own forecasts for the previous 56 delivery days (all < D, actuals public at the cutoff), p10/p90 shifted by their 10 %/90 % quantiles, at least 14 days of history required; the raw interval is kept as `p10_model`/`p90_model`. The daily forecast flow (Phase 7) applies the same calibrator to stored model outputs | Only validation-window CQR (#40) | With #40 alone coverage was 0.729 (both tails ~13.5 %): 28 validation days are a noisy, sometimes narrowing estimate when volatility rises. Offline replay of the 180-day backtest: 28d unscaled 0.770, 28d scaled 0.777, 56d scaled 0.783 (0.792 after warm-up) with pinball p10/p90 6.49/6.99 (no worse than #40). Errors grow with interval width (|error| 14 -> 43 EUR/MWh across width quintiles), hence scaling |
| 42 | 2026-11-29 | Long local commands (training, backtest, backfill) hold `SetThreadExecutionState(ES_SYSTEM_REQUIRED)` via `gridsense.system.keep_awake`; the Optuna result is written into `model.lgbm_params` (lr 0.0114, 130 leaves, min_child 25, subsample 0.58, colsample 0.70, lambda 0.0047) and training reruns without `--tune` | Rerun tuning; ask the user to change power settings | The first tuned training (2026-11-28 18:38) lost its backtest: Windows entered Modern Standby at 19:43 (idle timeout) until 02:45, the local MLflow server died and the run failed on `log-batch`. The 50 tuning trials were already logged (run 242b6843, now marked FAILED/kind=tuning). No admin rights needed; display may still turn off |
| 43 | 2026-11-29 | Renewable-share model (Step 4.6) reuses the feature table, engine and training pipeline with target = measured share (public slot end + 180 min, so D-1 is only known until ~06:45 at the cutoff) and spec start LightGBM parameters (price tuning does not transfer and is 3x slower). Baseline = provider benchmark rebuilt from stored data: 100 x (TSO day-ahead wind + solar + last week's biomass/hydro/geothermal + 0.5 waste) / TSO day-ahead load, matching Energy-Charts' share within 0.06 points on actual inputs; plus seasonal-naive-7d | Energy-Charts' stored `ren_share_forecast` | That forecast exists only for the current day (no history, nothing at D-1 10:00). The provider benchmark uses wind/solar issued D-1 18:00 - after our cutoff - so it is a demanding benchmark, not a like-for-like one |
| 44 | 2026-11-29 | Results of Phase 4 (180-day walk-forward backtests): price champion `gridsense-price` v1 MAE 27.86 EUR/MWh (seasonal-naive-7d 53.59, naive-1d 38.05), coverage 0.785, skill 0.48; renewable share `gridsense-renshare` v1 MAE 8.86 points (seasonal-naive-7d 23.92), coverage 0.800, skill 0.63, provider benchmark 4.09 | - | The renewable-share model does not beat the provider benchmark: that benchmark is built from TSO wind/solar day-ahead forecasts published D-1 18:00, 8 h after the GridSense cutoff, while GridSense must rely on weather forecasts. Kept as the honest reference; the comparison is logged in `gridsense-backtests` |
| 45 | 2026-11-29 | Optimizer (Step 5.1): `LoadRequest`/`Recommendation` are Pydantic models (reused by the API). The duration is `ceil(round(E/P*4, 9))`, and the rounding stops 44/11*4 from becoming 17 slots through float error. A start that falls between slot boundaries rounds up to the next slot. "Start now" means the first candidate. Ties go to the earliest start. If cost or greenness is equal across all candidates, its normalised value is 0. Savings % = saving / abs(cost now), and is None when cost now is 0. The P10-P90 range is reported only when both quantiles exist. Datetimes must be timezone-aware. `contiguous=false` is rejected (v1). Every slot is billed at full power_kw/4, as Section 13 says. Errors raise `OptimizerError` (status_code 422), which covers: no fitting start, a window that runs past the forecast (the message names the latest available slot), a missing risk quantile, and weight_cost < 1 without a renewable-share forecast | Partial last slot; error result objects | Follows Section 13 literally; one exception type maps cleanly to HTTP 422 in Step 6.1 |
| 46 | 2026-11-29 | Business backtest (Step 5.2) uses the walk-forward backtest predictions logged by the champion's training run, so no new model is fitted. The 18:00 -> 07:00 window for delivery day D runs from D-1 18:00 to D 07:00. At the cutoff (D-1 10:00) the D-1 prices are already public from the D-2 auction, so they enter the optimizer as known values. Only the D slots are forecasts, and D+1 is never used. Settings: cost only (weight_cost 1), risk_mode p50, every cost evaluated with actual prices. Saving % and oracle share are ratios of totals, because a single day's cost can be near zero or negative. Result for `gridsense-price:1`, 180 days 2026-06-02..2026-11-28: immediate cost 9.14 EUR, recommended 6.31, oracle 6.19. Saving 2.83 EUR per day (31.0 %), 96 % of the oracle saving, 5 days worse than immediate. Context (not logged): naive-1d forecasts reach 2.68 EUR (91 %) and seasonal-7d 2.63 EUR (89 %). Nights are almost always cheapest, so most of the value comes from shifting at all. The model adds about 0.15 EUR per charge | Window 18:00 D -> 07:00 D+1 (would need D+1 forecasts not yet made); mean of daily % | Matches what a user actually knows at the cutoff; robust to near-zero days |
| 47 | 2026-11-29 | API and daily forecast (Step 6.1). `models/forecast.forecast_daily(engine, day)` builds the D+1 features as of `min(now, cutoff)` and runs each champion pyfunc. It re-calibrates P10/P90 with the rolling conformal step: the champion's raw forecasts of the last 56 days are rebuilt from the feature table (~6 s) and paired with the actuals known at the cutoff. Rows are upserted into `predictions`, with the issue time set to that as-of time. The API reads only through a `Store` and a champion lookup injected with `Depends`, so tests swap them. `/forecast` serves the latest issue for the local day, with missing slots as null. `date` defaults to tomorrow. A missing forecast returns 404 with a message, and bad query values return 422 with Pydantic details. `/health` returns 503 with status "degraded" when the database is unreachable (so the Docker healthcheck fails). It reads the champion versions from MLflow with no retries, a 5 s timeout (20 s since #57) and a 5-minute cache, and reports null if MLflow is down. `X-API-Key` is checked only when `GRIDSENSE_API_KEY` is set. Local fixes: MLflow is now started with its own hidden console and breakaway from the caller's job (a detached MLflow's worker died with STATUS_CONTROL_C_EXIT when the shell exited), and uv `link-mode = "copy"` (hard links fail in OneDrive). Empty tables yield tz-aware columns in `load_prices`, `with_availability` and `price_inputs` | Forecast flow in Prefect now; health always 200 | Prefect wrapping is Step 7.1; a failing DB must be visible to the container healthcheck |
| 48 | 2026-11-29 | `/recommend`, `/metrics/daily`, `/model` (Step 6.2). Recommend prices every slot from the published day-ahead result where it is already public (p10 = p50 = p90), else from the latest stored forecast. Renewable share: GridSense forecast, gaps filled with Energy-Charts' provider forecast. `model_version` lists the models whose forecasts priced the chosen window ("published day-ahead prices" if none), and `known_price_slots` counts the window slots priced from published results. The 422 for a window past the forecast names the latest stored slot overall. `X-API-Key` is required on `/recommend` only when a key is configured. `/metrics/daily` has `source=live` (the `evaluation_daily` table, filled by the evaluation flow in Step 7.1) and `source=backtest` (the champion's walk-forward daily metrics, joined with its business-backtest saving), so the dashboard has honest out-of-sample history before live evaluations accumulate. `/model` reads the champion run (training/backtest windows, `backtest_*` metrics, features.json, SHAP top 10, git SHA, config hash, DVC id). MLflow reads are cached for 5 minutes, artifacts per version | Forecast-only pricing; a separate /backtest endpoint | Known prices are facts; the spec lists exactly five endpoints |
| 49 | 2026-11-29 | Dashboard (Step 6.3): one Streamlit file with `st.navigation` and four pages. It talks only to the API through a small httpx client (`GRIDSENSE_API_URL`, optional `GRIDSENSE_API_KEY`) and imports nothing from the database layer. Tomorrow: the cheapest 4-hour window comes from `/recommend` (a 1 kW, 4 kWh load inside the delivery day), so the dashboard holds no optimizer logic. Plan a load: defaults to the reference charge, tonight 18:00 (or the next slot) to 07:00. Performance: falls back to `source=backtest` and says so while `evaluation_daily` is empty. The cumulative saving is the business backtest of the reference load. Model & data needs the pipeline status and drift-report link, and the dashboard may not read the DB. `/health` therefore also returns the latest run of every flow and the newest `details.report_url` (None until Step 8.x). Streamlit is bound to localhost. Tests render every page with AppTest against the real FastAPI app (fake store/registry) via TestClient's transport | Separate /pipelines endpoint; DB reads in the dashboard | Section 15 lists five endpoints; Section 16 forbids DB access |
| 50 | 2026-11-29 | Containers (Step 6.4). All three images use `python:3.12-slim`, multi-stage with uv 0.12.21 (`uv sync --locked --no-dev`, dependencies cached as their own layer) and run as non-root user `gridsense` (uid 10001). The API has a HEALTHCHECK on `/api/v1/health`, which turns unhealthy when the DB is down. The dashboard image installs only streamlit/plotly/httpx/pandas, at the versions in uv.lock (constraints via `uv export`), so it cannot reach the DB layer. The flows image adds libgomp1 (LightGBM), migrations and the flows package. In compose, a one-shot `migrate` service (flows image, `alembic upgrade head`) runs before `api` and `flows`. `flows` idles until the Prefect deployment exists (Step 7.1). Config comes from `GRIDSENSE_CONFIG_DIR=/app/configs`, and the package is installed non-editable. `make up` stays the native no-Docker stack on this laptop (Docker Desktop does not run here, see the project setup). `make up-docker` starts the whole stack in Docker. CI proves it on a clean runner: the `docker` job builds the three images (buildx bake, GHA cache), runs `docker compose up --wait`, and smoke-tests `/health` 200, `/forecast` 404 without data, dashboard health, non-root uids and LightGBM import | One fat image for all services; `make up` switching to Docker | Smaller attack surface per service; the laptop cannot run Docker, CI can |
| 51 | 2026-11-29 | Deploy on free tiers (GitHub Actions, Neon, DagsHub, Render, Streamlit Cloud, GitHub Pages) instead of Azure; Phases 7-8 follow "GridSense - Phases 7 & 8 (Free Stack)" v2.0, which replaces the Azure parts of the specification (Sections 4.1, 5, 14, 17, 18, 22). Secret scan before going public (Step 7.0): regex scan of all 62 commits of every branch for tokens, keys, webhooks, deploy hooks and password-bearing URLs. It was clean: no `.env` was ever committed, and the only credentials are the local/CI defaults `gridsense:gridsense` and test dummies. `.gitignore` now also covers `.env.*` (except `.env.example`), `*.db`, `*.sqlite*`, `pgdata/` and `*.dump` | Azure Container Apps + Azure PostgreSQL + Blob (spec) | Zero running cost, no time limit; Azure remains the documented production option |
| 52 | 2026-11-29 | Cloud move (Step 7.1), without changing any code path; only environment values differ. (1) Neon: `scripts/copy_to_neon.py` runs alembic, then binary-COPYs every table. The two big tables keep only the rows the code reads: `weather_forecast` keeps the 4 feature variables (2,356,128 of 3,534,192 rows) and `generation_actual` keeps wind onshore/offshore (344,352 of 3,282,860). All 9 tables match their filtered source counts, and Neon is 558 MB of the 1 GB free tier (local: 1.33 GB). Features for 2026-11-01..30 built from Neon equal those built locally. (2) MLflow: both champions were **re-trained** with MLflow on DagsHub instead of migrating old runs with mlflow-export-import. That proves reproducibility and gives clean lineage (`git_sha` 9bf7379, no `-dirty`), and the export tool is untested with MLflow 3.18/DagsHub. Tuned params come from config (no new Optuna). Training data is read from the local DB, identical to Neon, to save Neon compute hours. Results on the window 2026-06-03..2026-11-29: `gridsense-price` v1 MAE 27.71 (old 27.86), coverage ~0.785; `gridsense-renshare` v1 MAE 9.00, coverage 0.805, skill 0.62. Business backtest: 2.81 EUR saved per charge (30.8 %), 96 % of the oracle. Baselines: naive-1d 38.05, seasonal-7d 53.50. (3) DVC remote = DagsHub (auth in the untracked `.dvc/config.local`), and both snapshots were pushed. `.gitignore` lists the data folders explicitly and snapshot folders live in `data/snapshots/.gitignore`, because DVC's gitignore matcher treated `data/` as ignored and found no `.dvc` files | Copy every row (paid Neon plan); migrate runs with mlflow-export-import | Stay at €0; the skipped rows are never read and stay local + in DVC; re-training is the stronger reproducibility proof |
| 53 | 2026-11-29 | `DATABASE_URL` given as plain `postgresql://` (as Neon/Render hand it out) is rewritten to the installed psycopg 3 driver; failed scheduled jobs post their last log lines as a GitHub annotation (readable without login). Scheduled jobs on GitHub Actions (Step 7.2) instead of a Prefect server: six workflows (ingest_forecasts, forecast_daily, ingest_prices, evaluate_daily via `workflow_run` after ingest_prices, monitor, retrain) call the flows through `python -m flows.<job>`. The Prefect decorators stay and run in ephemeral mode. DST: each cron lists every UTC hour that can fall into the Berlin window in summer or winter (a unit test checks ≥2 attempts in the window on winter, summer and both switch days), and `flows/schedule.py` enforces the window (`schedules` in the config) plus a per-day "already done" check from `pipeline_runs`/the data. Manual runs ignore the window, and `force` redoes work. Deviations from Section 14 times: (a) ingest_forecasts runs 07:15-09:15 instead of 09:30, because GitHub cron often starts 10-30 min late and a snapshot taken after the 10:00 cutoff is useless for that day's forecast; (b) forecast_daily runs 10:20 + retries, always with as_of = cutoff (it does nothing before the cutoff); (c) ingest_prices tries every 30 min from ~13:10, records `waiting` (exit 0) until the D+1 auction is complete, and fails only after 16:00, which makes the workflow red and is the alert; (d) retrain only trains challengers until the promotion gate (Step 7.3). evaluate_daily scores price D+1 (auction public the same afternoon) and renewable share D-1, catching up the last 7 days. The live job keeps only wind actuals (`ingestion.live_actual_production_types`, Neon size). `pipeline_runs.status` gains `skipped`/`waiting` | Prefect Cloud/server; one cron per job in fixed UTC | Free (public repo), no server to host; correct in both DST periods and robust to late starts |
| 54 | 2026-11-29 | Promotion gate (Step 7.3, spec 17). "Same evaluation window" = the most recent `promotion.eval_window_days` (28) delivery days scored in **both** walk-forward backtests: the predictions logged by each training run, so both sides are out-of-sample and nothing is re-trained. Rules: MAE_ch <= MAE_champ x (1 - 0.02); |coverage_ch - 0.80| <= 0.05 (a point forecast fails); tests passed. Rule 3 is the outcome of `pytest tests/unit tests/data` in the retrain workflow, run without a database and passed on as `GRIDSENSE_TESTS_PASSED`; missing counts as failed. The decision is logged as an MLflow run (`kind=promotion`, tags decision/reason, metrics) and as version tags. Promotion sets `champion` (and `previous_champion` on the old one) and removes `challenger`. Rollback (`make rollback VERSION=n`, or the manual `rollback` workflow) sets `champion` to n, tags who/when/why and logs a `kind=rollback` run | Re-run the champion on new days; compare on live evaluation_daily | Equal footing without retraining or in-sample bias; live history is too short for 28 days yet |
| 55 | 2026-11-29 | API on Render (Step 7.4). The step asks the API to "load the champion model at start-up and cache it". The API serves the forecasts that `forecast_daily` stores in Neon and never computes a forecast itself, so at start-up it loads and caches the champions' **metadata**: version, run info, feature list, SHAP drivers and backtest/business daily data from DagsHub. It does not load the LightGBM pyfunc, which would need libgomp in the API image and much of the 512 MB free-tier memory for nothing. The warm-up runs in a background thread (`GRIDSENSE_WARMUP=0` disables it), so the port opens immediately on a cold start; failures are logged, never fatal, and retried on demand. The image listens on `$PORT` (`sh -c exec uvicorn …`, `--proxy-headers`), which CI checks with PORT=9000. `render.yaml`: free plan, Frankfurt, health check `/api/v1/health`, `autoDeployTrigger: off`, secrets declared with `sync: false` | Load the pyfunc in the API; Render auto-deploy on push | No inference in the API; deploys only after green CI (7.6) |
| 56 | 2026-11-30 | Dashboard on Streamlit Community Cloud (Step 7.5): its own `dashboard/requirements.txt`, which Streamlit Cloud reads from the app's folder before the repo root's uv.lock/pyproject. It holds only the 4 packages the dashboard imports, pinned to uv.lock (a test fails if they drift). Python 3.12 is set in the deploy dialog (Advanced settings). Settings come from `st.secrets` with an environment fallback. Cold-start handling lives in the API client: connection errors, timeouts and non-JSON 502/503/504 answers count as "the platform is starting the service" and are retried every 5 s for up to 90 s, while a placeholder shows the wake-up notice. The API's own JSON 503 (`/health` with the DB down) is not retried. Footer: attribution plus a free-hosting note | Install the whole project on Streamlit Cloud; show the raw connection error | Small, fast installs; a sleeping free API is normal, not an error |
| 57 | 2026-12-02 | MLflow (DagsHub) lookups in the API: request timeout 20 s instead of 5 s (Registry default and the API image), a failed champion lookup is logged as a WARNING with the exception type and message (never the token) and cached for only 30 s instead of 5 min. First Render deploy: the API was Live and served stored forecasts, but `champion` stayed null and `/model` 404 while the same lookup from the laptop found both v1 champions in ~9 s; the error was swallowed, so the logs showed nothing. Also seen on the first deploy: a malformed `DATABASE_URL` in the Render dashboard made `/health` answer 500 and the deploy time out after 15 min | Keep 5 s and silence; retries | DagsHub is slower than a local MLflow; a free API that just woke up must not cache "no champion" for 5 minutes, and the platform log must show why |
| 58 | 2026-12-06 | `setup_mlflow` (API, flows, promotion) cleans `MLFLOW_TRACKING_URI/USERNAME/PASSWORD` before use: surrounding whitespace and newlines, quotes and a pasted `KEY=` prefix are removed (`clean_secret`), and a WARNING names the variables that were cleaned (never the values). After #57 the Render log showed `401` from DagsHub on every champion lookup, while the same token from `.env` worked from the laptop. Render's value fields are multi-line, so a paste can carry an invisible trailing newline that MLflow sends verbatim | Ask for the value again until it is right | Same class of problem as `DATABASE_URL` (#53); fixing it once in code is cheaper than debugging invisible characters in a dashboard |
| 59 | 2026-12-06 | Late GitHub cron: windows of `ingest_prices`, `monitor`, `forecast_daily` and `retrain` (Sunday from 02:30) stay open until 23:59:59 local, so a late start catches up instead of skipping; the jobs were already idempotent. `ingest_forecasts` keeps 07:00-10:00 (a snapshot after the cutoff cannot feed that day's forecast). Renewable-share forecasts are clipped to 0-100 % after calibration (`clip_to_range`); prices stay unbounded. Observed 2026-12-04..06: GitHub started scheduled runs 5-8 h late (forecast_daily 18:14 instead of 10:20, ingest_prices 20:12-20:41, retrain Sun 09:42), so ingest_prices and retrain skipped as "outside window" and no prices/evaluations were stored for 5-6 Dec; one ren_share slot was forecast at 100.04 % | Keep the spec's narrow windows; move scheduling off GitHub | Missing a whole day is worse than running late; a reliable external trigger for the pre-cutoff snapshot is added separately |
| 60 | 2026-12-06 | `forecast_daily` secures its own price inputs: before forecasting it re-fetches the day-ahead prices of the 7 lag days (D-6..D for delivery D+1, all published before the cutoff, so no leakage), and it fails without storing anything if D or D-1 is incomplete or an older lag day has < 90 % of its slots. A failed refresh is logged and tolerated when the stored prices are complete. The lower-level `gridsense.models.forecast.forecast_daily` (`make forecast`) stays unguarded. Observed: with `ingest_prices` skipped by late cron, the forecasts for 4 and 6 Dec were built on empty price lags and averaged 48 and 53 EUR/MWh against actual 491 and 259; after back-filling the prices (30 Nov-6 Dec) the 7 Dec forecast was re-issued at the same cutoff (price mean 101.6 -> 275.3, share 90 -> 40 %) | Trust `ingest_prices`; silently forecast with NaN lags | A forecast on missing inputs looks valid in the API and dashboard; a red job is the honest signal |
| 61 | 2026-12-06 | On-time trigger outside GitHub: cron-job.org (free, time zone Europe/Berlin) calls the GitHub REST API `POST /repos/Ramrachai-Marma/Gridsense/actions/workflows/<file>/dispatches` with `{"ref":"main","inputs":{"scheduled":"true"}}` for `ingest_forecasts.yml` (07:15, 08:15, 09:15) and `forecast_daily.yml` (10:20). The workflows got a `scheduled` input that passes `--scheduled`, so such a dispatch keeps the run window and the done-check (a normal "Run workflow" is still manual). Auth: a fine-grained token limited to this repository with only Actions read/write, stored only in cron-job.org. GitHub's own cron stays as a backup; idempotency makes double runs harmless | GitHub cron only; a paid scheduler; a self-hosted runner | In Dec 2026 GitHub cron started 5-8 h late, so the weather snapshot (window 07:00-10:00, before the cutoff) was never taken; an external free trigger is on time and needs no paid service |
| 62 | 2026-12-06 | Continuous deployment as a separate `deploy` workflow triggered by `workflow_run` of `ci` (push to `main`, conclusion success), not as a job inside `ci`. It migrates Neon, calls the Render deploy hook with `ref=<commit>`, and the smoke test waits until `/api/v1/health` reports that commit in a new `version` field (from `RENDER_GIT_COMMIT`, `dev` locally) with HTTP 200, polling every 20 s for up to 20 min | Deploy job inside `ci.yml` with `needs`; a fixed wait after the hook; Render auto-deploy | `ci` also runs on pull requests and every branch, a separate workflow keeps deploy rights and secrets out of it; checking the commit proves the *new* build is live, a fixed wait or a bare 200 would pass on the old version still running during the slow free-tier build |
| 63 | 2026-12-06 | Live performance monitoring: the rolling 7-day MAE is the mean of the evaluated days in the 7 *calendar* days up to a day; "consecutive days" are calendar days, so a day without evaluation breaks the streak; the latest evaluation per day counts. The monitor job re-assesses the last 30 days each run and upserts `reports/daily_summary.csv` (one row per day and target, more columns than the spec's date/MAE/baseline/coverage/status: model, 7-day MAE, backtest MAE, ratio). The workflow commits the file as `github-actions[bot]` with `[skip ci]` and the built-in `GITHUB_TOKEN` (needs `contents: write`), which starts no CI and no deploy; the user's own commits keep only the user's name. Alert notifications and the retrain trigger are left to Step 8.3. Seeded on 6 Dec: price already in `alert` (7-day MAE 160.7 vs backtest 27.7), driven by the pre-go-live forecasts on empty price lags (4 and 6 Dec) | Count evaluated rows as consecutive; append-only CSV; a personal access token or deploy key for the bot commit | A gap in evaluation is itself a problem and must not extend an alert silently; upserts keep re-runs and re-evaluations idempotent; `GITHUB_TOKEN` is scoped to this run and cannot trigger the deploy chain, so a daily data commit never redeploys the live API |
| 64 | 2026-12-06 | Drift reports: (1) published on GitHub Pages from a `gh-pages` branch instead of Blob storage (free stack); the branch is force-pushed as one commit each time, so ~4.8 MB reports x 30 days never accumulate in git history; (2) Evidently 0.7.23 (latest) imports `pandas.core.dtypes.common.infer_dtype_from_object`, removed in pandas 3.1; a shim restores the name before import. It is only used by Evidently's legacy data-integrity tests, which GridSense does not run; (3) the reference is the full training window (171,552 rows, no sampling: 218 s end-to-end measured against Neon); (4) a feature with no live values is counted as drifted and listed as `empty_columns` instead of being dropped or crashing Evidently; (5) one report for both targets, using the price champion's window (the renewable-share window differs by one day). First real run (6 Dec): drift share 0.71 (22/31), retraining suggested; five provider-forecast features empty in the live window | Downgrade pandas for the whole project; write own KS/Wasserstein tests; sample the reference; drop empty columns | Pinning pandas back would touch every module mid-live-week; Evidently is the spec's tool and works with the shim; the full window costs ~4 min on a free runner; an empty live input is the most important drift to report |
| 65 | 2026-12-07 | Diagnosis of the first drift report (0.71): (1) `wind_fc_mw`, `solar_fc_mw`, `residual_load_fc`, `ren_share_fc_provider` and `wind_fc_change_1d` are empty in the training features too (provider wind/solar forecasts appear around 18:00 on D-1, after the 10:00 cutoff, as foreseen in #36), so the model never used them. The drift check now lists columns that are empty in the reference as `unused_columns` and leaves them out of the share; only columns the model was trained with but that are empty live count as drifted (`empty_columns`). (2) The real train/serve gap: `load_fc_mw` is 100 % filled in training (back-fill issue time D-1 10:00) but 0 % live, because the 07:15 snapshot runs before tomorrow's load forecast is published and the 08:15/09:15 runs skipped as "already stored". `ingest_forecasts` now skips only if today's snapshot succeeded **and** tomorrow is complete (every slot of tomorrow has a load and a weather forecast fetched today); otherwise it fetches again, and every run records `tomorrow_load_slots` / `tomorrow_weather_slots` / `complete`. A fourth on-time trigger at 09:45 (cron-job.org) is added. (3) Weather was missing on 7 Dec only because its snapshot ran at 11:02 (manual catch-up before go-live); since cron-job.org it is complete | Move the cutoff to 10:45 with snapshots until 10:35 (more slack for load); drop `load_fc_mw` and retrain | The recorded coverage per run shows when load is really published; the cutoff (spec 10:00, used by every backtest) changes only if load does not arrive by 09:45. Dropping a strong feature would cost accuracy for a scheduling problem |
| 66 | 2026-12-07 | Step 8.3: failure alerts come from one `alerts` workflow (`workflow_run` on all workflows, conclusion failure), not a step in every workflow; rule alerts and the retrain trigger live in the monitor job. The retrain is started with `workflow_dispatch` through the GitHub API with the job's `GITHUB_TOKEN` (`actions: write`), not with a flag file. A 7-day cooldown (`monitoring.retrain_cooldown_days`) counts the last successful retrain or the last successful dispatch. The demo lowers the thresholds with manual workflow inputs that apply to one run only. One webhook payload carries `content` (Discord) and `text` (Slack). No Discord/Slack is used: without `ALERT_WEBHOOK_URL` alerts go to one GitHub issue "GridSense alerts" (comment on the open one, or a new issue; `issues: write`), which GitHub e-mails to the owner, plus GitHub's own e-mail for failed workflows; a broken alert channel never fails a job | Alert step in each workflow; flag file read by the scheduled retrain; changing the thresholds on a branch | One place for failure alerts that also covers workflows added later. The dispatch starts the retrain at once, while a flag file would wait for Sunday. Without a cooldown, a lasting alert would start a multi-hour retrain every evening. Run inputs need no restore step, so a threshold cannot be left lowered by mistake |
| 67 | 2026-12-07 | No automated commits: the daily summary (#63) and the drift reports (#64) are deployed together as a GitHub Pages artifact (`actions/upload-pages-artifact` + `actions/deploy-pages`, Pages source "GitHub Actions"); the monitor job downloads the previous site (summary + dated reports) from the live URL at the start. `reports/daily_summary.csv` and the `gh-pages` branch are removed; the monitor needs `contents: read` only | Keep the bot commit to `main` and the `gh-pages` branch (#63, #64); commit under a personal name | The repository history and contributor list should show only human-authored commits; a bot commit every evening would add `github-actions[bot]`, and committing under a personal name would misattribute automated commits. If the live site is unreachable at the start of a run, older dated reports are not carried over (the last 30 days of the summary are recomputed from Neon anyway) |
| 68 | 2026-12-07 | Step 8.4: (1) one `README.md` is the only document; design notes, operations guide (the step's `docs/operations.md`), production log and decision log are sections of it, and `docs/` is removed. (2) The monthly `usage` workflow stores the Neon report (database size, exact rows and size per table) in `pipeline_runs`; the monitor publishes all reports as `usage.csv` on GitHub Pages next to `daily_summary.csv` instead of adding rows to the daily summary, whose columns are per day and target. (3) The storage limit is 1 GB (`monitoring.neon_storage_limit_mb`; Neon raised the free plan from 0.5 GB) with a warning at 70 % (`storage_warn_share`): a GitHub warning annotation plus an alert | Separate files under `docs/`; usage rows inside `daily_summary.csv` | One document is easier to read and keep current; a table of a different shape in one CSV would break its readers. Limits live in the config so a plan change is a one-line edit |
| 69 | 2026-12-08 | Forecast cutoff moved from 10:00 to **10:30** Europe/Berlin (`forecast.cutoff_local_time`): the snapshot window is 07:00-10:30 with a fifth run at 10:15, and `forecast_daily` starts at 10:40. cron-job.org also triggers `ingest_prices` (13:15, 13:45, 14:30, 15:30, with `scheduled=true`), since GitHub cron started it only once in two days. The back-filled load issue time stays D-1 10:00, so training data and the current champions are unchanged; the backtest results above were computed with the 10:00 cutoff | Keep 10:00 and drop `load_fc_mw`, then retrain; keep 10:00 and accept the train/serve gap | Measured on 8 Dec: snapshots at 07:15, 08:15, 09:15 and 09:45 had 0 of 96 load slots for the next day, which matches the EU rule (day-ahead load published by 10:00, 2 h before gate closure). The model was trained with that load forecast, so live it lacked one of its strongest inputs. 10:30 still leaves 1.5 h before the 12:00 auction, and a feature row built at 10:30 contains everything a 10:00 row did |
| 70 | 2026-12-08 | `forecast_daily` prunes `weather_forecast` after each successful forecast (`gridsense.ingestion.prune`): for every delivery day of the last 30 days whose cutoff has passed it keeps, per slot, location and variable, only the latest issue at or before the cutoff, and deletes earlier snapshots, snapshots issued after the cutoff and variables that are not features. The query bounds the issue time (the primary key starts with it), so all 30 days take ~4 s on Neon instead of a full scan of 2.4 M rows. A failed prune is logged and never fails the forecast. `generation_forecast` is not pruned | Add a `(ts_utc, location, variable)` index; monthly manual clean-up; a paid Neon plan; store fewer snapshots | Since #65 up to five snapshots a day stored ~37k weather rows (~6-7 MB) per day while the features read ~2.3k, which would have filled the free 1 GB around February 2027. Features read only that latest issue, so pruning a day after its cutoff never changes training, backtests or drift (an integration test compares the features before and after). An extra index would itself cost ~100 MB. `generation_forecast` grows by ~500 rows a day and feeds the renewable-share benchmark, so it is kept whole. First run: 72k rows |
| 71 | 2026-12-08 | Keep the demo awake. Dashboard: a `keep_awake` workflow (every 2 h) opens it in headless Chromium (Playwright, `scripts/keep_awake.py`), clicks "Yes, get this app back up!" if needed and waits for the start page heading; the visit also wakes the API through the dashboard. API: cron-job.org requests `/openapi.json` every 10 min, which keeps Render awake without touching the database | Accept the sleep page; ping the dashboard with plain HTTP; ping `/api/v1/health`; a paid plan | A recruiter who meets a sleep page may not wait. Streamlit counts only real browser sessions, so an HTTP ping would not help. `/health` queries Neon, and a ping every 10 min would keep Neon's compute running all month, more than the free 100 CU-hours; `/openapi.json` is served from memory. One always-on Render service uses ~744 of the 750 free hours. A failed visit is not sent to the alerts issue, so a short Streamlit outage cannot flood the inbox |
| 72 | 2026-12-08 | Dashboard start page renamed from "Tomorrow" to "Day-ahead forecast" with a context line (bidding zone, delivery day, issue time before the 12:00 auction, model versions) and a short explanation of P50 and the P10-P90 band. KPI cards have neutral notes without up/down arrows ("at 18:00", "avg ... · 21 % below the day"); charts have plain-language legends and no scroll or drag zoom; "Performance" is now "Model performance". `scripts/keep_awake.py` waits for the new heading | Keep the short labels | A visitor without energy-market background could not tell what "Tomorrow" referred to; a green arrow next to a price read as "price went up"; a page scroll zoomed the chart by accident |
| 73 | 2026-12-08 | The other dashboard pages get the same treatment: a one-line purpose under each title, bordered KPI cards with units in the label, model versions shown as "v3", readable names for the model inputs in the SHAP chart (a test fails if a feature has no label), and clearer pipeline table headings. Model performance gets a Live / Backtest (180 days) selector (default Live), a note on when live evaluation started, and a link to the production log under a degraded or alert status | Hide the pre-go-live days; show only the backtest | The live window is still short and includes the incidents of 4-6 Dec (MAE up to 440), so it reads far worse than the backtest. Hiding them would be dishonest; putting both side by side, with the reason, is not |
| 74 | 2026-12-08 | Monitoring page: a one-line overall status banner (worst of the drift check and each target's performance, with what happens next), a "last updated" time in Berlin time, numbers rounded to one decimal ("4.7× the backtest MAE (30.8)" instead of "ratio 4.661"), and the names of inputs without live values as a tooltip. `monitor` is also triggered by cron-job.org at 17:10 (`scheduled=true`), because GitHub cron skipped it on 8 Dec | Leave the cards as they were; rely on GitHub cron | A reader should see the state of the system in one line before reading any number; a missed evening means no drift check and an outdated page |
| 75 | 2026-12-08 | Dashboard branding: a GridSense logo (`dashboard/logo.svg`, `icon.svg`) above the navigation, a one-line tagline and "Developed by Ramrachai Marma" in the sidebar and footer, and a theme in `.streamlit/config.toml` (one brand blue for every control instead of Streamlit's default red, neutral surfaces, `toolbarMode = "viewer"` so visitors see no developer menu). The dashboard image copies the logo and theme. Streamlit Community Cloud's own Fork/GitHub buttons stay: they are drawn by the platform around every app from a public repository, outside the app's iframe | Make the repository private to hide them | A private repository would lose free GitHub Pages (monitoring site) and unlimited Actions minutes, and reviewers could no longer read the code |
| 76 | 2026-12-12 | Start page for first-time visitors: the title says what is forecast ("Day-ahead electricity forecast"), one plain sentence says what it is for, and a closed "How it works" box explains the daily cycle and how to read P50 and P10–P90. `keep_awake` looks for the new title | Keep the short title and the technical paragraph | A visitor who knows nothing about the project should understand it within seconds; the technical detail stays one click away |
| 77 | 2026-12-12 | Dashboard redesign: a dark navy sidebar (logo, navigation, About, developer credit), each page's title over a drawn wind-turbine and pylon picture (`dashboard/hero.svg`) that spans the top of the page and fades into it instead of sitting in a box, KPI cards with coloured icons and the day's forecast curve as a sparkline, charts in white cards with the title as a heading, and the cheapest window labelled in yellow. Styling lives in `dashboard/style.css` and `.streamlit/config.toml` (`[theme.sidebar]`); the cards stay real `st.metric` widgets. A search box, notifications, user menu, intraday page and week/month views from the design mock-up were left out | Copy the mock-up completely | The app has no search, users, notifications, intraday forecasts or week/month views, so those controls would do nothing |
| 78 | 2026-12-13 | cron-job.org fixes: the `monitor` trigger had no request headers (401) and the `ingest_prices` trigger had a wrong URL and no headers (404, never ran since #69, so prices came only from the late GitHub cron); both now send the same `Authorization`, `Accept` and `Content-Type` headers as the working triggers. The API ping moved from `/openapi.json` to `/docs`, because cron-job.org aborts responses above its size limit and counted every `/openapi.json` ping as failed, so the API slept | Keep `/openapi.json`; ping `/api/v1/health` | `/docs` is ~1 KB, served from memory and needs no database, so Neon can still suspend (#71) |
| 79 | 2026-12-13 | Phone layout (screens up to 640 px): the header picture becomes a short strip above the title instead of sitting behind it, with a smaller title (1.8rem) and text; one `@media` block in `dashboard/style.css`, desktop unchanged | Keep the full picture behind the text; hide the picture on phones | On a narrow screen the picture is cropped and enlarged, so the pylon sat behind the title and intro and made them hard to read; a strip keeps the look and leaves the text on the plain background |
| 80 | 2026-12-13 | Neon network transfer: the drift reference is the last 56 days of the champion's training window (`monitoring.drift_reference_days`) instead of the whole window, and `retrain` reads one feature table for both targets instead of one per target. Measured: one full read of the history is ~250 MB; on 13 Dec the project had used 4.2 of the free 5 GB a month, mostly from the daily drift check (~0.3 GB a run) and the weekly retrain (~0.6 GB). `monitor` and `retrain` were disabled until the fix; `retrain` stays off until the allowance resets | Upgrade to Neon Launch (paid); delete old history; keep the full-window reference | Keeps the project inside the free tier (drift ~20 MB a run). A recent reference also stops seasons from showing up as drift. Next step: keep old history in a DagsHub archive so Neon serves only recent days |

</details>

## Data and attribution

- Day-ahead prices and generation: **Bundesnetzagentur | SMARD.de** (CC BY 4.0) and
  **energy-charts.info** (Fraunhofer ISE).
- Weather forecasts: **Weather data by Open-Meteo.com** (CC BY 4.0).

Forecasts are estimates, not trading advice.

## License

[MIT](LICENSE) © 2026 Ramrachai Marma
