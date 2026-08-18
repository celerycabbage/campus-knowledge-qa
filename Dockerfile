# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.hf_cache

ARG PYTORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

COPY pyproject.toml ./

# Install the CPU wheel before resolving sentence-transformers. This prevents
# pip from pulling CUDA/NVIDIA runtime packages into the application image.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip && \
    python -m pip install --index-url "${PYTORCH_CPU_INDEX_URL}" torch

# Keep third-party dependencies in a source-independent layer so ordinary
# application changes can reuse the expensive ML dependency installation.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import subprocess, sys, tomllib; dependencies = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *dependencies])"

COPY src ./src
COPY config ./config
COPY data ./data
COPY web ./web

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-deps .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["python", "-m", "uvicorn", "campus_knowledge_qa.api:app", "--host", "0.0.0.0", "--port", "8000"]
