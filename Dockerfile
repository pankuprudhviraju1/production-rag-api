FROM node:22-bookworm-slim AS ui
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 folio \
    && install -d -o folio -g folio /app/.data
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# Cache model downloads separately from API and UI edits. The downloader
# creates private temporary files, so grant the runtime user read access.
COPY rag/__init__.py rag/download.py rag/encoder.py rag/reader.py rag/reranker.py \
    rag/fields.py rag/store.py rag/model.py ./rag/
RUN python -m rag.download && chmod -R a+rX .models

COPY rag/ ./rag/
COPY examples/ ./examples/
COPY evaluation/results.json ./evaluation/results.json
COPY --from=ui /web/dist/ ./web/dist/
USER folio
VOLUME ["/app/.data"]
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
