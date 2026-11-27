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
_To be written in Step 3.1._

## Models
Baselines first (naive-1d, seasonal-naive-7d). Main model: one global LightGBM per quantile
with `slot_of_day` as a feature; quantiles sorted per slot to avoid crossing.

## Decision engine
Contiguous load window search over forecast prices; score mixes normalised cost and
greenness; P50 or P90 risk mode.

## Operations
Local: `make up` (PostgreSQL 16 + MLflow, no Docker needed) -> `make migrate` -> `make test`.
Cloud: Azure Container Apps + Azure PostgreSQL + Blob Storage (Phase 7).
