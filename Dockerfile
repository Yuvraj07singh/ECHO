# Echo on Render (free web service, Docker)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY --chown=user . .
# Compile Echo's code once here, so each cold start doesn't recompile it (PYTHONDONTWRITEBYTECODE stops caching).
RUN python -m compileall -q -j 0 echo scripts \
    && mkdir -p /app/data /app/logs && chown -R user:user /app/data /app/logs
USER user

# Public-server settings: contributions, server-side camera tracking, recording and AI rewriting off.
ENV ECHO_PUBLIC=1 \
    ECHO_CONFIG=/app/config.yaml \
    ECHO_DATA_DIR=/app/data \
    ECHO_ENABLE_COLLECTOR=false \
    ECHO_REVIEW_REQUIRED=true \
    ECHO_ENABLE_SIMULATION=false \
    ECHO_MAX_SERVER_TRACKING=0 \
    ECHO_RECORD_SESSIONS=0 \
    ECHO_AI_SENTENCES=0 \
    ECHO_LOG_LEVEL=warning \
    ECHO_SOURCE_URL=https://github.com/Yuvraj07singh/ECHO \
    FORWARDED_ALLOW_IPS=* \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ECHO_HOSTING=Render \
    ECHO_MAX_SESSIONS=4 \
    ECHO_CLIENT_IP_HEADER=cf-connecting-ip

EXPOSE 10000
CMD ["sh", "-c", "exec python scripts/run_server.py --host 0.0.0.0 --port ${PORT:-10000} --no-reload"]
