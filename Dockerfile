# Stage 1: Builder - cai dat dependencies vao virtualenv tach biet
FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime - image toi gian, chay voi non-root user va HEALTHCHECK
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup dispatch_env ./dispatch_env
COPY --chown=appuser:appgroup map_env ./map_env
COPY --chown=appuser:appgroup web ./web
COPY --chown=appuser:appgroup *.py requirements.txt ./
COPY --chown=appuser:appgroup q_table.json mc_model.pkl ./

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/state', timeout=3)" || exit 1

CMD ["python", "-c", "from web_gui import run_web_server; run_web_server(port=8000, open_browser=False)"]
