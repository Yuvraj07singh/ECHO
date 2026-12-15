# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System libs required for OpenCV & MediaPipe; espeak-ng for offline TTS.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        espeak-ng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY echo ./echo
COPY web ./web
COPY scripts ./scripts
COPY config.yaml ./
# MediaPipe task models and any exported model (echo_model.onnx + label_map.json)
COPY models ./models
RUN pip install --no-deps . \
    && useradd --create-home --uid 10001 echo \
    && mkdir -p /app/data/custom /app/data/community/pending /app/data/checkpoints /app/logs \
    && chown -R echo:echo /app/data /app/logs

USER echo

# Public-server defaults: contributions need consent + review.
# Set ECHO_ADMIN_TOKEN at runtime to unlock /review.
ENV ECHO_CONFIG=/app/config.yaml \
    ECHO_ENABLE_SIMULATION=false \
    ECHO_REVIEW_REQUIRED=true \
    ECHO_DATA_DIR=/app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["python", "scripts/run_server.py", "--host", "0.0.0.0", "--port", "8000", "--no-reload"]
