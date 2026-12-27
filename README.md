# Document Q&A with Citations

A modular, locally runnable Retrieval-Augmented Generation (RAG) web application where every generated answer is grounded in uploaded documents (PDF, DOCX, TXT) and traceable to verified citations with document names, page numbers, and source passages.

## Current Project Status

- **Phase 1 Implemented:** Project foundation, Docker & Docker Compose infrastructure, PostgreSQL 16 + pgvector schema and Alembic migrations, FastAPI skeleton with configuration, structured logging, standardized error handling, and health/readiness probes.
- **Phase 2 Implemented:** Document upload, validation, secure local storage, modular text extraction (PDF via PyMuPDF, DOCX via python-docx, TXT via strict UTF-8/BOM), PostgreSQL persistence with source-location metadata, processing status tracking, and document management APIs.
- **Phase 3 Implemented:** Token-aware, source-preserving document chunking (`800` tokens / `120` overlap), local Sentence Transformers embedding engine (`sentence-transformers/all-MiniLM-L6-v2`, 384-d normalized vectors), atomic idempotent indexing into PostgreSQL (`document_chunks` + `chunk_embeddings` with pgvector), and `POST /api/v1/documents/{id}/reindex`.
- **Phase 4 Implemented:** Semantic search and retrieval engine (`POST /api/v1/search`) reusing the managed 384-d Sentence Transformers provider, PostgreSQL/pgvector cosine similarity search (`<=>`), similarity threshold filtering, optional document scoping (`document_ids`), optional neighboring-chunk context expansion, and verified source-location metadata.
- **Phase 5 Implemented:** Grounded answer generation (`POST /api/v1/answers`), local Ollama provider abstraction (`OllamaProvider`), bounded untrusted-evidence context assembly, strict grounded prompt construction, application-side citation validation against retrieved database records, and safe insufficient-evidence handling.

> Subsequent phases (conversation persistence & chat sessions, React frontend, RAG evaluation) will be implemented incrementally per phase approval.

## Architecture Overview (Phase 5)

```text
d:\doc/
├── .env.example                           # Environment configuration template (keep .env out of Git)
├── docker-compose.yml                     # PostgreSQL 16 + pgvector & FastAPI backend services + HF cache volume
├── docker/postgres/init/                  # Postgres pgvector & pgcrypto extension init SQL
├── storage/                               # Local persistent document storage (Docker volume mount)
└── backend/
    ├── Dockerfile                         # Python 3.12-slim + CPU PyTorch + Sentence Transformers
    ├── entrypoint.sh                      # Runs Alembic migrations before starting Uvicorn
    ├── pyproject.toml                     # Project dependencies, pytest & ruff config
    ├── requirements.txt                   # Runtime dependencies (includes httpx for local Ollama)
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
    │       ├── embedding/                   # BaseEmbeddingProvider + SentenceTransformerEmbeddingProvider
    │       ├── retrieval/                   # Scoring, QueryEmbeddingService, RetrievalService (pgvector)
    │       └── generation/
    │           ├── base.py                  # Abstract BaseLLMProvider + request/response dataclasses
    │           ├── ollama_provider.py       # Local Ollama /api/chat client with pooled httpx.Client
    │           ├── provider_factory.py      # Managed provider registry & lifespan shutdown cleanup
    │           ├── context_assembler.py     # Deduplication, bounded context size, untrusted-evidence delimiters
    │           ├── prompt_builder.py        # Strict document-only system & user prompt construction
    │           ├── citation_validator.py    # Application-side citation verification against DB records
    │           └── answer_service.py        # Retrieval -> context -> Ollama -> validation pipeline
    └── tests/
        ├── unit/                          # Unit tests for Phases 1-5 (including Ollama & citation validation)
        └── integration/                   # Live PostgreSQL integration tests + optional real-model smoke tests
```

## Supported File Formats

| Format | Extension | Extractor | Source Locators |
| --- | --- | --- | --- |
| PDF | `.pdf` | `PyMuPDF` (`pymupdf`) | 1-based `source_page_number` & `page:<N>` |
| Word | `.docx` | `python-docx` (`python-docx`) | `section:<S>:paragraphs:<A>-<B>` / `table:<T>` (`source_page_number = null`) |
| Plain Text | `.txt` | `plain-text` | `lines:<start>-<end>` (`source_page_number = null`) |

## Grounded Answer Generation & Ollama Integration (Phase 5)

### Local Ollama Setup
1. **Install Ollama** from [ollama.com](https://ollama.com) for Windows/macOS/Linux (no API keys or external cloud LLM services required).
2. **Start Ollama** (on Windows, Ollama runs as a local background service on port `11434`; or run `ollama serve` manually).
3. **Download the configured model:**
   ```powershell
   ollama pull llama3.2
   ```
4. **Verify model availability:**
   ```powershell
   ollama list
   curl.exe http://localhost:11434/api/tags
   ```
5. **Docker Networking:** `docker-compose.yml` sets `OLLAMA_BASE_URL=http://host.docker.internal:11434` and `extra_hosts: ["host.docker.internal:host-gateway"]` so the backend container reaches Ollama running on your host machine.

### Request Flow (`POST /api/v1/answers`)
1. **Retrieval:** Calls Phase 4's `RetrievalService.search()` against PostgreSQL/pgvector.
2. **Zero-Result Short-Circuit:** If no indexed passages match above `min_similarity`, Ollama is **not** called and an `insufficient_evidence` response is returned immediately (`provider.llm_called: false`, `citations: []`).
3. **Bounded Context Assembly:** `ContextAssembler` deduplicates chunks, enforces `ANSWER_MAX_CONTEXT_CHUNKS` and `ANSWER_MAX_CONTEXT_CHARS` without splitting source headers from passage text, and wraps every chunk in explicit `<source ...>...</source>` untrusted-evidence delimiters.
4. **Grounded Generation:** `OllamaProvider` calls local `/api/chat` with `stream=false`, `format="json"`, configured `OLLAMA_TEMPERATURE`, `OLLAMA_MAX_TOKENS`, and `OLLAMA_TIMEOUT_SECONDS`.
5. **Strict Citation Validation:** `CitationValidator` verifies every model-returned citation against the exact retrieved PostgreSQL chunk records:
   - `chunk_id` and `document_id` must exist in the retrieved context and match each other.
   - `source_page_number` must match the stored 1-based PDF page number—and any non-null page number on a DOCX/TXT chunk is rejected rather than silently rewritten.
   - `source_locator` must match the stored chunk metadata.
   - `excerpt` (when supplied) must actually appear inside the cited chunk text.
   - Validated citations appear in `citations`; invalid/unsupported references are separated into `rejected_citations`. If zero citations pass validation, the response is downgraded to `status: "insufficient_evidence"`.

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
    "provider": "ollama",
    "model": "llama3.2",
    "llm_called": true,
    "prompt_tokens": 310,
    "completion_tokens": 58,
    "latency_ms": 1420.5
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
    "provider": "ollama",
    "model": "llama3.2",
    "llm_called": false,
    "prompt_tokens": null,
    "completion_tokens": null,
    "latency_ms": null
  }
}
```

### Troubleshooting Ollama Errors
- **`503 llm_provider_unavailable`:** Ensure Ollama is running (`curl.exe http://localhost:11434/api/tags`). Inside Docker, verify `OLLAMA_BASE_URL=http://host.docker.internal:11434` and that Windows Firewall permits connections from Docker Desktop to port `11434`. Increase `OLLAMA_TIMEOUT_SECONDS` (e.g. `120`) on CPU-only hosts during cold model loads.
- **`503 llm_model_not_found`:** Pull the configured model (`ollama pull llama3.2`) or update `OLLAMA_MODEL` to match an installed tag from `ollama list`.
- **`502 llm_generation_error`:** The local model returned empty text or malformed JSON; verify you are using an instruction-following model that supports Ollama JSON mode (`llama3.2`, `qwen2.5`, `mistral`, etc.).

### Environment Variables (Phases 3–5)

| Variable | Default | Description |
| --- | --- | --- |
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
| `OLLAMA_BASE_URL` | `http://localhost:11434` (`http://host.docker.internal:11434` in Docker) | Local Ollama server base URL |
| `OLLAMA_MODEL` | `llama3.2` | Local Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `60.0` | HTTP timeout for local Ollama generation |
| `OLLAMA_TEMPERATURE` | `0.1` | Generation temperature (`0.0..2.0`, low for factual grounding) |
| `OLLAMA_MAX_TOKENS` | `768` | Maximum generated output tokens (`num_predict`) |
| `ANSWER_MAX_QUESTION_LENGTH` | `2000` | Maximum question length accepted by `POST /api/v1/answers` |
| `ANSWER_MAX_CONTEXT_CHARS` | `12000` | Maximum total context characters sent to Ollama |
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
- `POST /api/v1/answers` — Grounded answer generation with local Ollama and application-side citation validation.

## Current Limitations

- **No conversation persistence yet:** `POST /api/v1/answers` is single-turn stateless Q&A (conversation history and chat sessions are deferred to Phase 6).
- **Dense vector retrieval only:** Hybrid lexical/BM25 search and reranking are not yet implemented.
- **No OCR or streaming:** Scanned/image-only PDFs remain unindexed (`chunk_count = 0`), and answers return as a single JSON payload (no SSE/WebSocket streaming).
- **Local model JSON adherence:** Smaller local Ollama models occasionally omit or misformat citations; `CitationValidator` safely catches and rejects invalid citations rather than passing them off as verified.

## Quick Start & Running Tests

```powershell
# Start PostgreSQL + FastAPI backend
docker compose up -d --build
curl.exe http://localhost:8000/health/live
curl.exe http://localhost:8000/health/ready

# Verify Alembic schema sync
docker compose exec backend alembic upgrade head
docker compose exec backend alembic check

# Run Ruff lint + full unit and PostgreSQL integration test suite (no Ollama required)
docker compose exec backend ruff check .
docker compose exec backend pytest -v

# Optional real local Ollama smoke test (requires Ollama running with configured model pulled)
docker compose exec -e RUN_REAL_OLLAMA_TESTS=1 backend pytest tests/integration/test_real_ollama_smoke.py -v
```
