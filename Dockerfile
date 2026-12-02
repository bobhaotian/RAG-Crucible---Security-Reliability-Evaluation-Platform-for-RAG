# rag-crucible service image: runs the API (`rag-crucible serve`) or the worker
# (`rag-crucible worker`) — docker-compose picks the command per service.
#
# Default build ships the base deps plus the serve and plots extras (the API
# needs the first, the worker's reports the second); the fake provider works
# out of the box and the image stays small. Build with the local models baked in:
#   docker build --build-arg WITH_LOCAL=1 -t rag-crucible:local .

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv

# HF_HOME puts the Hugging Face model cache on the artifact volume, so a rebuilt
# container keeps the local models it downloaded instead of fetching ~1.2 GB again.
ENV UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=only-system \
    RAG_CRUCIBLE_ARTIFACTS_DIR=/data/artifacts \
    RAG_CRUCIBLE_DB=/data/artifacts/crucible.db \
    RAG_CRUCIBLE_RESULTS_DIR=/data/artifacts/results \
    HF_HOME=/data/artifacts/hf

WORKDIR /app
ARG WITH_LOCAL=0

# dependency layer (cached until the lockfile changes)
COPY pyproject.toml uv.lock ./
RUN if [ "$WITH_LOCAL" = "1" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra serve --extra plots --extra local; \
    else \
        uv sync --frozen --no-dev --no-install-project --extra serve --extra plots; \
    fi

# project layer
COPY rag_crucible/ rag_crucible/
COPY specs/ specs/
COPY datasets/ datasets/
COPY examples/targets/ examples/targets/
COPY README.md ./
RUN if [ "$WITH_LOCAL" = "1" ]; then \
        uv sync --frozen --no-dev --extra serve --extra plots --extra local; \
    else \
        uv sync --frozen --no-dev --extra serve --extra plots; \
    fi

RUN mkdir -p /data/artifacts
VOLUME /data/artifacts

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "rag-crucible", "serve", "--host", "0.0.0.0", "--port", "8000"]
