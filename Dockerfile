FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
RUN pip install --no-cache-dir uv==0.9.9

WORKDIR /app
# Dependencies first, so that a change in the code does not install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache

# Only code, tests, the demo, configs and scripts are copied: no dataset, no keys, no run files.
COPY LICENSE ./
COPY src src
COPY tests tests
COPY demo demo
COPY configs configs
COPY scripts scripts
RUN uv sync --locked --no-cache

ENV PATH=/opt/venv/bin:$PATH
RUN useradd --create-home app
USER app

CMD ["python", "demo/run.py"]
