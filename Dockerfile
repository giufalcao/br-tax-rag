FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
RUN pip install --no-cache-dir uv==0.9.9

WORKDIR /app
# Empty for the offline demo and tests. The app service adds the model and API libraries.
ARG EXTRAS=""
# Dependencies first, so that a change in the code does not install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache $EXTRAS

# Only code, tests, the demo, configs and scripts are copied: no dataset, no keys, no run files.
COPY LICENSE ./
COPY src src
COPY tests tests
COPY demo demo
COPY configs configs
COPY scripts scripts
RUN uv sync --locked --no-cache $EXTRAS

ARG GIT_COMMIT=""
ENV PATH=/opt/venv/bin:$PATH \
    BR_TAX_RAG_COMMIT=$GIT_COMMIT \
    HF_HOME=/models
RUN useradd --create-home app && mkdir -p /models /app/data && chown app /models /app/data
USER app

CMD ["python", "demo/run.py"]
