# GridSense developer commands. Recipes are kept shell-neutral (work in sh and cmd).
PYTHON_VERSION ?= 3.12

MODELS ?= naive_1d seasonal_naive_7d lgbm_quantiles
TARGET ?= price
TUNE ?=

.PHONY: setup lint test migrate up down status up-docker down-docker backfill eda backtest train forecast serve dashboard business flow rollback

setup:
	uv sync --python $(PYTHON_VERSION)
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src/

test:
	uv run pytest --cov=src/gridsense --cov-report=term-missing

migrate:
	uv run alembic upgrade head

# Local services without Docker (PostgreSQL 16 + MLflow). See scripts/local_services.py.
up:
	uv run python scripts/local_services.py up

down:
	uv run python scripts/local_services.py down

status:
	uv run python scripts/local_services.py status

# Same services in Docker (needs Docker Desktop).
up-docker:  ## whole stack in Docker: db, MLflow, migrations, API :8000, dashboard :8501, flows
	docker compose up -d --build --wait

down-docker:
	docker compose down

backfill:
	uv run python -u -m flows.backfill

eda:  ## re-run the exploratory notebook against the local database (needs `make up`)
	uv run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

backtest:  ## walk-forward backtest of the baselines, logged to MLflow (needs `make up`)
	uv run python -m gridsense.evaluation.backtest --target $(TARGET) --models $(MODELS)

train:  ## train + register a model (TARGET=price|ren_share; add TUNE=--tune for Optuna)
	uv run python -m gridsense.models.training --target $(TARGET) $(TUNE)

flow:  ## run one scheduled job by hand: make flow FLOW=ingest|forecast|prices|evaluate|monitor|retrain [FORCE=1]
	uv run python -m flows.$(FLOW) --manual $(if $(FORCE),--force)

rollback:  ## move the champion alias back: make rollback VERSION=n [TARGET=price|ren_share] (MLFLOW_* must point at the registry)
	uv run python -m gridsense.models.promotion rollback --target $(TARGET) --version $(VERSION)

business:  ## cost saving of the champion's recommendations for the reference load (spec 12.3)
	uv run python -m gridsense.evaluation.business

forecast:  ## store tomorrow's forecast of the champions (DATE=YYYY-MM-DD for another day)
	uv run python -m gridsense.models.forecast $(if $(DATE),--date $(DATE))

serve:  ## API on http://localhost:8000 (docs at /docs)
	uv run uvicorn gridsense.api.main:app --host 127.0.0.1 --port 8000

dashboard:  ## Streamlit dashboard on http://localhost:8501 (needs `make serve`)
	uv run streamlit run dashboard/app.py --server.headless true --server.address localhost
