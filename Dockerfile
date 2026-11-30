FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY src ./src
# Bake the weights into the image: no download at cold start.
RUN .venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('mistralai/Timestral-28M', local_dir='/app/model', allow_patterns=['config.json', 'model.safetensors'])"

FROM python:3.12-slim
WORKDIR /app
COPY --from=build /app /app
ENV PATH="/app/.venv/bin:$PATH" MODEL_PATH=/app/model HF_HUB_OFFLINE=1 PORT=8080
CMD ["sh", "-c", "exec uvicorn --app-dir src api:app --host 0.0.0.0 --port $PORT"]
