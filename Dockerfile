FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GEOAI_LAYER_DIR=/data/workspace

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip setuptools && \
    pip install -r requirements.txt

COPY . .
RUN pip install --no-build-isolation --no-deps . && \
    useradd --create-home --shell /bin/bash humboldt && \
    mkdir -p /data/workspace && \
    chown -R humboldt:humboldt /app /data/workspace

USER humboldt

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)" || exit 1

CMD ["geoai", "serve", "--host", "0.0.0.0", "--port", "8765"]
