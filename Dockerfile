FROM ghcr.io/astral-sh/uv:0.13.8@sha256:5cc1805e2426484abca4ad46ea783bab281fdb225fd82d8ce6d66a81254bac85 AS uv
FROM scratch AS wheelhouse

FROM scratch AS sources
COPY secure_rag/ /secure_rag/
COPY data/ /data/
COPY tests/ /tests/

FROM python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535 AS base
COPY --from=uv /uv /usr/local/bin/uv
COPY docker/install-dependencies.sh /usr/local/bin/install-dependencies
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 PYTHONPATH=/app PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/model-cache HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv --mount=type=bind,from=wheelhouse,target=/wheels \
    sh /usr/local/bin/install-dependencies && install -d -m 1777 /work /model-cache
ENTRYPOINT ["python", "-m", "secure_rag"]
CMD ["evaluate", "--backend", "offline"]

FROM base AS models
RUN --mount=type=cache,target=/root/.cache/uv --mount=type=bind,from=wheelhouse,target=/wheels \
    sh /usr/local/bin/install-dependencies --extra models
COPY --from=sources / /app/
WORKDIR /work
USER 65532:65532

FROM base AS offline
COPY --from=sources / /app/
WORKDIR /work
USER 65532:65532
