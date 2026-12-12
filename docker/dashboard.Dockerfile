# syntax=docker/dockerfile:1
# GridSense dashboard (Streamlit). It calls the API only, so the image holds just Streamlit,
# Plotly, httpx and pandas - at exactly the versions pinned in uv.lock.
#   docker build -f docker/dashboard.Dockerfile -t gridsense-dashboard .

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --locked --no-dev --no-emit-project --no-hashes -o /tmp/constraints.txt && \
    uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python -c /tmp/constraints.txt \
        streamlit plotly httpx pandas

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin gridsense
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY dashboard/app.py dashboard/logo.svg dashboard/icon.svg dashboard/style.css dashboard/hero.svg ./
COPY .streamlit ./.streamlit
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    GRIDSENSE_API_URL=http://api:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
USER gridsense
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
