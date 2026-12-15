FROM python:3.12-slim

# XGBoost needs OpenMP at runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Dependencies first so code changes don't invalidate this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# Trained model, if present (python -m finguard.fraud.train). Without it the
# tax endpoints still work and /fraud/score returns 503.
COPY artifacts ./artifacts

ENV PATH="/app/.venv/bin:$PATH" \
    FINGUARD_MODEL_PATH=/app/artifacts/fraud_model.joblib \
    MPLCONFIGDIR=/tmp/matplotlib

RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "finguard.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
