FROM python:3.12-slim

ARG PRECACHE_EMBEDDING_MODEL=true
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000 \
    UVICORN_WORKERS=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# Optionally pre-cache the pinned Sentence Transformers model into /app/.cache/huggingface
# during Docker build so container startups do not need to re-download weights on cold boot.
RUN mkdir -p /app/.cache/huggingface \
    && if [ "$PRECACHE_EMBEDDING_MODEL" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}', device='cpu')"; \
    fi

COPY pyproject.toml alembic.ini entrypoint.sh ./
COPY alembic ./alembic
COPY app ./app
COPY evaluation_datasets ./evaluation_datasets

RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && mkdir -p /app/storage /app/.cache/huggingface \
    && groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
