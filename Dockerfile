FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STEGALIGHT_REGISTRY_PATH=/app/data/desktop_registry.sqlite3

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin stegalight

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core_crypto_ecc ./core_crypto_ecc
COPY steganet_ml ./steganet_ml
COPY decoder_api ./decoder_api
COPY cinema_engine ./cinema_engine
COPY web_sdk ./web_sdk
COPY run_server.py .
COPY artifacts/steganet_phase3.pt ./artifacts/steganet_phase3.pt
COPY artifacts/phase3_metrics.json ./artifacts/phase3_metrics.json

RUN mkdir -p /app/data && chown -R stegalight:stegalight /app

USER stegalight
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uvicorn", "decoder_api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
