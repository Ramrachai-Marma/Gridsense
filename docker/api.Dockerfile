# syntax=docker/dockerfile:1
# GridSense API (FastAPI + uvicorn). Build from the repo root:
#   docker build -f docker/api.Dockerfile -t gridsense-api .

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
# dependencies first (cached until uv.lock changes), then the package itself
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin gridsense
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
ENV PATH=/app/.venv/bin:$PATH \
    GRIDSENSE_CONFIG_DIR=/app/configs \
    PYTHONUNBUFFERED=1 \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=0 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=5
USER gridsense
EXPOSE 8000
# /health answers 503 when the database is unreachable -> container turns unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=4)"]
CMD ["uvicorn", "gridsense.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
