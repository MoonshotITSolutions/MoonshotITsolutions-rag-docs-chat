FROM python:3.15-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 RAG_DB_PATH=/data/rag.db
# Install the latest security fixes for the base image's system libraries (glibc, OpenSSL, zstd, ...).
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[pdf,docx]" \
 && useradd --system --uid 10001 app && mkdir /data && chown app /data
USER app
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"
CMD ["rag-docs", "serve", "--host", "0.0.0.0", "--port", "8000"]
