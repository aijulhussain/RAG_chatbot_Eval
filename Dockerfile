# syntax=docker/dockerfile:1
FROM python:3.11-slim

# uv, for fast installs straight from the committed lockfile
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first (cached layer, unaffected by code changes)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# App code + the source corpus (needed to build the Chroma store on first run
# if chroma_store/ isn't already populated by a mounted volume)
COPY src ./src
COPY api ./api
COPY data ./data

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
