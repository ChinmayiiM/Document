# Document Q&A with Citations

A modular Retrieval-Augmented Generation (RAG) web application where every generated answer is grounded in uploaded documents (PDF, DOCX, TXT) and traceable to verified citations with document names, page numbers, and source passages.

> **Data & Privacy Note:** Document storage, text extraction, chunking, and Sentence Transformers embeddings run locally in PostgreSQL and Docker. However, **this application is not entirely offline**: when `POST /api/v1/answers` generates an answer (after retrieving relevant passages), the user's question and the retrieved document passages are sent to the **Google Gemini API** over HTTPS.

## Current Project Status

- **Phase 1 Implemented:** Project foundation, Docker & Docker Compose infrastructure, PostgreSQL 16 + pgvector schema and Alembic migrations, FastAPI skeleton with configuration, structured logging, standardized error handling, and health/readiness probes.
- **Phase 2 Implemented:** Document upload, validation, secure local storage, modular text extraction (PDF via PyMuPDF, DOCX via python-docx, TXT via strict UTF-8/BOM), PostgreSQL persistence with source-location metadata, processing status tracking, and document management APIs.
- **Phase 3 Implemented:** Token-aware, source-preserving document chunking (`800` tokens / `120` overlap), local Sentence Transformers embedding engine (`sentence-transformers/all-MiniLM-L6-v2`, 384-d normalized vectors), atomic idempotent indexing into PostgreSQL (`document_chunks` + `chunk_embeddings` with pgvector), and `POST /api/v1/documents/{id}/reindex`.
- **Phase 4 Implemented:** Semantic search and retrieval engine (`POST /api/v1/search`) reusing the managed 384-d Sentence Transformers provider, PostgreSQL/pgvector cosine similarity search (`<=>`), similarity threshold filtering, optional document scoping (`document_ids`), optional neighboring-chunk context expansion, and verified source-location metadata.
- **Phase 5 & Gemini Migration Finalized:** Grounded answer generation (`POST /api/v1/answers`) powered exclusively by the **Google Gemini API** via the official `google-genai` Python SDK (`GeminiProvider`), bounded untrusted-evidence context assembly, strict grounded prompt construction, structured JSON output, strict application-side citation validation against retrieved PostgreSQL records, and safe insufficient-evidence abstention.

> Subsequent phases (conversation persistence & chat sessions, RAG evaluation) will be implemented incrementally per phase approval.

## Architecture Overview

```text
d:\doc/
├── .env.example                           # Environment configuration template (keep .env out of Git)
├── docker-compose.yml                     # PostgreSQL 16 + pgvector & FastAPI backend services + HF cache volume
├── docker/postgres/init/                  # Postgres pgvector & pgcrypto extension init SQL
├── storage/                               # Local persistent document storage (Docker volume mount)
└── backend/
    ├── Dockerfile                         # Python 3.12-slim + CPU PyTorch + Sentence Transformers + google-genai
    ├── entrypoint.sh                      # Runs Alembic migrations before starting Uvicorn
    ├── pyproject.toml                     # Project dependencies, pytest & ruff config
    ├── requirements.txt                   # Runtime dependencies (includes official google-genai SDK & httpx)
    ├── requirements-dev.txt               # Runtime + test/lint dependencies
    ├── alembic.ini                        # Alembic configuration
    ├── alembic/                           # Migrations: 0001 -> 0002 -> 0003 -> 0004_nullable_chunk_page_range
    ├── app/
    │   ├── main.py                        # FastAPI app factory, lifespan, CORS, exception handlers
    │   ├── api/
    │   │   ├── router.py                  # Versioned /api/v1 router
    │   │   └── routes/
    │   │       ├── health.py              # GET /health/live and GET /health/ready
    │   │       ├── documents.py           # Document upload, status, detail, reindex & delete endpoints
    │   │       ├── search.py              # POST /api/v1/search semantic retrieval endpoint
    │   │       └── answers.py             # POST /api/v1/answers grounded Q&A endpoint
    │   ├── core/                          # Settings (pydantic-settings), logging, exceptions
    │   ├── db/                            # DeclarativeBase, engine/session factory, readiness checks
    │   ├── models/                        # Normalized SQLAlchemy ORM models
    │   ├── schemas/                       # Pydantic request/response & error schemas
    │   └── services/
    │       ├── document_storage_service.py  # Streaming validation, SHA-256, atomic writes, recoverable delete
    │       ├── document_service.py          # Upload orchestration, extraction -> indexing lifecycle, CRUD
    │       ├── indexing_service.py          # Coordinates chunking, embedding, and atomic pgvector persistence
    │       ├── extraction/                  # PDF (PyMuPDF), DOCX (python-docx), TXT extractors + factory
    │       ├── chunking/                    # Managed HuggingFace AutoTokenizer + token-aware chunker
    │       ├── embedding/                   # BaseEmbeddingProvider + local SentenceTransformerEmbeddingProvider
    │       ├── retrieval/                   # Scoring, QueryEmbeddingService, RetrievalService (pgvector)
    │       └── generation/
    │           ├── base.py                  # Abstract BaseLLMProvider + request/response dataclasses
    │           ├── gemini_provider.py       # Google Gemini provider (google-genai models.generate_content)
    │           ├── provider_factory.py      # Managed GeminiProvider registry & lifespan shutdown cleanup
    │           ├── context_assembler.py     # Deduplication, bounded context size, untrusted-evidence delimiters
    │           ├── prompt_builder.py        # Strict document-only system & user prompt construction
    │           ├── citation_validator.py    # Application-side citation verification against DB records
    │           └── answer_service.py        # Retrieval -> context -> Gemini -> validation pipeline
    └── tests/
        ├── unit/                          # Mocked unit tests (Gemini, citation validation, retrieval, docs)
        └── integration/                   # Live PostgreSQL integration tests + optional real-model smoke tests
```

## Supported File Formats

| Format | Extension | Extractor | Source Locators |
| --- | --- | --- | --- |
| PDF | `.pdf` | `PyMuPDF` (`pymupdf`) | 1-based `source_page_number` & `page:<N>` |
| Word | `.docx` | `python-docx` (`python-docx`) | `section:<S>:paragraphs:<A>-<B>` / `table:<T>` (`source_page_number = null`) |
| Plain Text | `.txt` | `plain-text` | `lines:<start>-<end>` (`source_page_number = null`) |

## Local Embeddings & PostgreSQL/pgvector Retrieval

- **Embeddings stay local:** Document chunk embeddings and search query embeddings are generated locally using `sentence-transformers/all-MiniLM-L6-v2` (`384`-dimensional normalized vectors). Embeddings are **not** sent to Gemini.
- **Persistent cache:** Docker Compose mounts the named volume `hf_cache` at `/app/.cache/huggingface` so the local Sentence Transformers model does not re-download on container restarts.
- **Vector storage & search:** Embeddings are stored in PostgreSQL 16 with `pgvector` (`chunk_embeddings.embedding`), queried via cosine distance (`<=>`), and filtered by `min_similarity` and optional `document_ids`.

## Grounded Answer Generation & Google Gemini Integration

### Gemini API Setup
1. **Create a Gemini API key** in Google AI Studio.
2. **Configure your root `.env` file** (copied from `.env.example`, never committed to Git):
   ```dotenv
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_TIMEOUT_SECONDS=60.0
   GEMINI_TEMPERATURE=0.1
   GEMINI_MAX_TOKENS=768
   ```
   - `GEMINI_API_KEY` is stored as a Pydantic `SecretStr` in `Settings`, hashed via SHA-256 for internal provider cache keys, passed to Docker Compose only as a runtime environment variable (never as a build argument), and never logged or returned in API errors.
   - `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` and remains configurable via environment variable.
3. **Python SDK (host virtual environment):** The backend uses the official Google GenAI Python SDK (`google-genai>=1.0.0,<3.0.0`):
   ```powershell
   cd D:\doc\backend
   .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```

### Request Flow (`POST /api/v1/answers`)
1. **Retrieval:** Calls `RetrievalService.search()` against PostgreSQL/pgvector using local Sentence Transformers embeddings.
2. **Zero-Result Short-Circuit:** If no indexed passages match above `min_similarity`, Gemini is **not** called and an `insufficient_evidence` response is returned immediately (`provider.llm_called: false`, `citations: []`).
3. **Bounded Context Assembly:** `ContextAssembler` deduplicates chunks, enforces `ANSWER_MAX_CONTEXT_CHUNKS` and `ANSWER_MAX_CONTEXT_CHARS` without splitting source headers from passage text, and wraps every chunk in explicit `<source ...>...</source>` untrusted-evidence delimiters.
4. **Grounded Generation:** `GeminiProvider` calls `client.models.generate_content()` statelessly with `response_mime_type="application/json"`, a strict Pydantic `response_schema`, millisecond `HttpOptions(timeout=...)`, and configured `GEMINI_TEMPERATURE` / `GEMINI_MAX_TOKENS`.
5. **Strict Citation Validation & Abstention:** `CitationValidator` verifies every model-returned citation against the exact retrieved PostgreSQL chunk records:
   - `chunk_id` and `document_id` must exist in the retrieved context and match each other.
   - `source_page_number` is required for paginated PDF chunks and must match the stored 1-based page number; any non-null page number on a DOCX/TXT chunk is rejected.
   - `source_locator` is required whenever present in stored chunk metadata and must match verbatim.
   - `excerpt` (when supplied) must appear verbatim (whitespace-normalized) inside the cited chunk text.
   - Unverified inline `[S#]` markers not backed by `validated_citations` are stripped from the returned `answer`.
   - When `sufficient_evidence` is `false`—or when zero citations pass validation—`status` is set to `"insufficient_evidence"`, `citations` is cleared to `[]`, and all inline `[S#]` markers are removed.
   - *Note:* Server-side validation guarantees citation identity and metadata integrity against retrieved database chunks; it does not claim formal semantic entailment proof.

### Answer API Examples (`POST /api/v1/answers`)

**Request:**
```json
{
  "question": "What is the refund window for annual subscriptions?",
  "document_ids": [],
  "top_k": 5,
  "min_similarity": 0.2
}
```

**Grounded Response (`200 OK`, `status: "answered"`):**
```json
{
  "question": "What is the refund window for annual subscriptions?",
  "answer": "Customers may request a full refund within 30 calendar days of purchase [S1].",
  "status": "answered",
  "citations": [
    {
      "source_id": "S1",
      "chunk_id": "2c8d1f7a-...",
      "document_id": "9f1e4c2b-...",
      "filename": "billing_policy.pdf",
      "chunk_index": 2,
      "source_page_number": 4,
      "source_locator": "page:4",
      "section_title": null,
      "char_start": 120,
      "char_end": 192,
      "similarity": 0.842195,
      "excerpt": "full refund within 30 calendar days of purchase"
    }
  ],
  "rejected_citations": [],
  "insufficient_evidence_reason": null,
  "retrieval": {
    "top_k": 5,
    "min_similarity": 0.2,
    "retrieved_chunks_count": 1,
    "context_chunks_count": 1,
    "context_chars": 265,
    "truncated_chunks_count": 0,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "provider": {
    "provider": "gemini",
    "model": "gemini-3.5-flash-lite",
    "llm_called": true,
    "prompt_tokens": 310,
    "completion_tokens": 58,
    "latency_ms": 640.2
  }
}
```

**Insufficient Evidence Response (`200 OK`, `status: "insufficient_evidence"`):**
```json
{
  "question": "What is the CEO's home address?",
  "answer": "I could not find any relevant passages in the indexed documents to answer your question.",
  "status": "insufficient_evidence",
  "citations": [],
  "rejected_citations": [],
  "insufficient_evidence_reason": "No indexed document passages matched the query above the minimum similarity threshold.",
  "retrieval": {
    "top_k": 5,
    "min_similarity": 0.2,
    "retrieved_chunks_count": 0,
    "context_chunks_count": 0,
    "context_chars": 0,
    "truncated_chunks_count": 0,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "provider": {
    "provider": "gemini",
    "model": "gemini-3.5-flash-lite",
    "llm_called": false,
    "prompt_tokens": null,
    "completion_tokens": null,
    "latency_ms": null
  }
}
```

### API Error Handling (Gemini & Infrastructure)
- **`429 llm_rate_limited`:** Gemini API rate limit or quota (`429` / `RESOURCE_EXHAUSTED`) exceeded; retry later or review quota in Google AI Studio.
- **`503 llm_authentication_error`:** Gemini API authentication or permission error (`401`/`403`); verify `GEMINI_API_KEY` in `.env` without exposing the key in logs.
- **`503 llm_model_not_found`:** Configured `GEMINI_MODEL` is unavailable (`404` / `NOT_FOUND`); verify the model identifier in `.env`.
- **`503 llm_provider_unavailable`:** Network failure, timeout (`GEMINI_TIMEOUT_SECONDS`), or upstream `503`/`504` from Gemini.
- **`502 llm_generation_error`:** Gemini returned empty output, malformed JSON, or an invalid payload structure.
- **`503 database_unavailable`:** PostgreSQL connectivity or query failure.

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `POSTGRES_PORT` | `5432` (host `.env`: `5434`) | Host port mapped to PostgreSQL 16 (`db:5432`) |
| `BACKEND_PORT` | `8000` (host `.env`: `8003`) | Host port mapped to FastAPI (`backend:8000`) |
| `CHUNK_SIZE_TOKENS` | `800` | Maximum tokens per chunk (`1..8192`) |
| `CHUNK_OVERLAP_TOKENS` | `120` | Overlapping tokens between consecutive chunks (`< CHUNK_SIZE_TOKENS`) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Sentence Transformers model name |
| `EMBEDDING_DIMENSION` | `384` | Expected vector dimension matching `chunk_embeddings.embedding` |
| `RETRIEVAL_TOP_K` | `5` | Default number of ranked chunks returned (`<= RETRIEVAL_MAX_TOP_K`) |
| `RETRIEVAL_MAX_TOP_K` | `20` | Maximum allowed `top_k` per request |
| `RETRIEVAL_MIN_SCORE` | `0.2` | Default minimum cosine similarity threshold (`0.0..1.0`) |
| `RETRIEVAL_MAX_QUERY_LENGTH` | `2000` | Maximum allowed search query length in characters |
| `RETRIEVAL_MAX_DOCUMENT_IDS` | `50` | Maximum number of `document_ids` per scoped request |
| `RETRIEVAL_NEIGHBOR_WINDOW` | `1` | Adjacent chunk window (`±N`) when `include_neighbors=true` |
| `GEMINI_API_KEY` | *(unset)* | Google Gemini API key (keep in root `.env` only; never commit) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Configured Google Gemini model ID |
| `GEMINI_TIMEOUT_SECONDS` | `60.0` | Timeout in seconds for Gemini API requests |
| `GEMINI_TEMPERATURE` | `0.1` | Generation temperature (`0.0..2.0`, low for factual grounding) |
| `GEMINI_MAX_TOKENS` | `768` | Maximum generated output tokens (`max_output_tokens`) |
| `ANSWER_MAX_QUESTION_LENGTH` | `2000` | Maximum question length accepted by `POST /api/v1/answers` |
| `ANSWER_MAX_CONTEXT_CHARS` | `12000` | Maximum total context characters sent to Gemini |
| `ANSWER_MAX_CONTEXT_CHUNKS` | `8` | Maximum deduplicated chunks included in generation context |

## API Endpoints Summary

- `GET /health/live` — Liveness probe.
- `GET /health/ready` — Readiness probe (verifies PostgreSQL + pgvector).
- `POST /api/v1/documents/upload` — Upload, validate, store, extract, chunk, embed, and persist a document.
- `GET /api/v1/documents` — Paginated document listing.
- `GET /api/v1/documents/{id}` — Document metadata and ordered extracted content units.
- `GET /api/v1/documents/{id}/status` — Processing and indexing status.
- `POST /api/v1/documents/{id}/reindex` — Idempotently re-chunk and re-embed an existing document.
- `DELETE /api/v1/documents/{id}` — Recoverable deletion removing stored file and cascading PostgreSQL records.
- `POST /api/v1/search` — Semantic similarity search returning ranked passages with source metadata.
- `POST /api/v1/answers` — Grounded answer generation with Google Gemini and application-side citation validation.

## Current Limitations

- **External API dependency for generation:** Answer generation requires outbound HTTPS access to the Google Gemini API and a valid `GEMINI_API_KEY`.
- **No conversation persistence yet:** `POST /api/v1/answers` is single-turn stateless Q&A (conversation history and chat sessions are deferred to Phase 6).
- **Dense vector retrieval only:** Hybrid lexical/BM25 search and reranking are not yet implemented.
- **No OCR or streaming:** Scanned/image-only PDFs remain unindexed (`chunk_count = 0`), and answers return as a single JSON payload (no SSE/WebSocket streaming).

## Quick Start & Running Tests

```powershell
# Start / rebuild backend without touching existing PostgreSQL volumes or ./storage
cd D:\doc
docker compose up -d --build backend
docker compose ps

# Health & readiness probes (host BACKEND_PORT=8003 in .env)
curl.exe -s localhost:8003/health/live
curl.exe -s localhost:8003/health/ready

# Verify Alembic schema head (expected: 0004_nullable_chunk_page_range)
docker compose exec backend alembic current
docker compose exec backend alembic check

# Run Ruff lint + mocked unit tests and PostgreSQL integration tests (no live Gemini API calls)
cd D:\doc\backend
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -v

# Run live Google Gemini API smoke tests (uses GEMINI_API_KEY from root .env)
$env:RUN_REAL_GEMINI_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest tests/integration/test_real_gemini_smoke.py -v

# Run local Sentence Transformers embedding smoke test
$env:RUN_REAL_EMBEDDING_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest tests/integration/test_real_embedding_smoke.py -v
```
