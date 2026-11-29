# syntax=docker/dockerfile:1
# GridSense flows: database migrations, ingestion, daily forecast (Prefect flows from Step 7.1).
#   docker build -f docker/flows.Dockerfile -t gridsense-flows .

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin gridsense
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY flows ./flows
COPY migrations ./migrations
COPY alembic.ini ./
ENV PATH=/app/.venv/bin:$PATH \
    GRIDSENSE_CONFIG_DIR=/app/configs \
    GRIDSENSE_DATA_DIR=/app/data \
    PYTHONUNBUFFERED=1
RUN mkdir -p /app/data && chown gridsense /app/data
USER gridsense
CMD ["python", "-m", "gridsense.models.forecast"]
