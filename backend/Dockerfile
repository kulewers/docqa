# One image for the API, the worker and the migrations; compose.yaml picks the command.
FROM ghcr.io/astral-sh/uv:0.11 AS uv

FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: this slow layer is reused until the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# The model is part of the image, so a server never depends on a download at startup.
FROM python:3.12-slim-bookworm AS model
COPY src/docqa/embeddings/download.py /download.py
RUN python /download.py /models/bge-small-en-v1.5

FROM python:3.12-slim-bookworm
RUN useradd --uid 1000 --no-create-home app && install -d -o app -g app /data
WORKDIR /app
COPY --from=model /models /models
COPY --from=build /app/.venv ./.venv
COPY alembic.ini ./
COPY migrations ./migrations
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
CMD ["uvicorn", "docqa.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
