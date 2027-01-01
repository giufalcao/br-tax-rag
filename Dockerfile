# Stages: `test` runs the tests and the demo, `runtime` runs the real system.
# Both images are pinned by digest, so a rebuild starts from the same bytes.
FROM ghcr.io/astral-sh/uv:0.9.9@sha256:f6e3549ed287fee0ddde2460a2a74a2d74366f84b04aaa34c1f19fec40da8652 AS uv

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH
WORKDIR /app
RUN useradd --create-home app

FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy
# Dependencies first, so that a change in the code does not install them again.
COPY pyproject.toml uv.lock ./

# ---- tests and demo: development tools, no model libraries
FROM builder AS test
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project
COPY LICENSE ./
COPY src src
COPY tests tests
COPY demo demo
COPY configs configs
COPY scripts scripts
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked
USER app
CMD ["python", "demo/run.py"]

# ---- the libraries and the package of the real system, without development tools
FROM builder AS package
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra embed --extra api --no-install-project
COPY LICENSE ./
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra embed --extra api --no-editable

# ---- only the environment, the configs and the scripts: no uv, no tests, no data, no keys
FROM base AS runtime
COPY --from=package /opt/venv /opt/venv
COPY LICENSE ./
COPY configs configs
COPY scripts scripts
RUN mkdir -p /models /app/data && chown app /models /app/data
ARG GIT_COMMIT=""
ENV BR_TAX_RAG_COMMIT=$GIT_COMMIT \
    BR_TAX_RAG=br-tax-rag \
    HF_HOME=/models
USER app
ENTRYPOINT ["br-tax-rag"]
