# GridSense developer commands. Recipes are kept shell-neutral (work in sh and cmd).
PYTHON_VERSION ?= 3.12

.PHONY: setup lint test up down backfill train forecast serve dashboard

setup:
	uv sync --python $(PYTHON_VERSION)
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src/

test:
	uv run pytest --cov=src/gridsense --cov-report=term-missing

up:
	@echo Not implemented yet - see Step 1.4

down:
	@echo Not implemented yet - see Step 1.4

backfill:
	@echo Not implemented yet - see Step 2.7

train:
	@echo Not implemented yet - see Step 4.3

forecast:
	@echo Not implemented yet - see Step 6.1

serve:
	@echo Not implemented yet - see Step 6.1

dashboard:
	@echo Not implemented yet - see Step 6.3
