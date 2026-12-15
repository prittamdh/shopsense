FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV FASTEMBED_CACHE=/app/.cache/fastembed
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.cache/fastembed')"
# Spaces run the container as a non-root user: make the caches writable
RUN mkdir -p /app/.cache/llm && chmod -R 777 /app/.cache
COPY shopsense shopsense
COPY data/catalog.jsonl.gz data/extracted.jsonl.gz data/groups.json data/
COPY data/index data/index
COPY data/price_history data/price_history
COPY data/audit data/audit
# Hugging Face Spaces expects 7860; override PORT elsewhere (Render, Fly, Cloud Run)
ENV PORT=7860
EXPOSE 7860
CMD uvicorn shopsense.api.app:app --host 0.0.0.0 --port ${PORT}
