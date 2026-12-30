# Document Q&A with Citations

A Retrieval-Augmented Generation (RAG) web application for uploading PDF, DOCX, and TXT documents, asking questions in single-turn or persistent multi-turn conversations, and verifying every answer against server-validated citations with direct source navigation.

> **Data & Privacy Note:** Document storage, text extraction, chunking, and Sentence Transformers embeddings run locally in Docker and PostgreSQL. **This application is not fully local/offline:** when generating an answer, the user's question and retrieved document passages are sent over HTTPS to the **Google Gemini API**.

---

## Problem Statement

Reading and cross-referencing long technical, legal, or policy documents (50+ pages) is slow, while general-purpose chat tools can hallucinate facts or omit verifiable source locations. This project enforces document-grounded generation by separating local semantic retrieval (`pgvector`) from structured Gemini answer generation and validating every returned citation against stored PostgreSQL chunk records before displaying it to the user.

## Key Features

- **Multi-format document ingestion:** Upload `.pdf` (PyMuPDF), `.docx` (python-docx), and `.txt` (UTF-8) files with SHA-256 deduplication metadata, status tracking, and recoverable deletion.
- **Source-preserving dual chunking:** Supports two configurable strategies—`token` (default: `800` tokens / `120` overlap) and `recursive_character` (`1,000` chars / `150` overlap)—while preserving 1-based PDF page locators (`page:N`) and section/line locators for DOCX/TXT.
- **Local semantic retrieval:** Generates `384`-dimensional normalized embeddings locally via `sentence-transformers/all-MiniLM-L6-v2` and runs cosine similarity search (`<=>`) in PostgreSQL 16 + `pgvector`.
- **Grounded Gemini Q&A & citation validation:** Uses the official `google-genai` SDK (`gemini-3.5-flash-lite` default) with structured JSON output, strict application-side `CitationValidator` checks (chunk ID, document ID, page/locator, and verbatim excerpt match), and automatic `insufficient_evidence` abstention when no verified citations pass.
- **Persistent conversations & source navigation:** Create, rename, and delete conversations, attach specific documents, preserve multi-turn chat history and citations in PostgreSQL, and click any citation to jump to and highlight the exact source unit in the Document Detail viewer.
- **Reproducible offline chunking evaluation:** CLI evaluation framework (`backend/app/evaluation/`) with a 59-page public-domain NIST SP 800-207 corpus (`28` questions, `39` verbatim evidence spans) and two completed real-embedding benchmark experiments.

## Architecture & Technology Stack

| Layer | Technology |
| :--- | :--- |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, React Router, Axios |
| Backend | FastAPI, Python 3.12, SQLAlchemy 2, Alembic, Pydantic Settings |
| Database | PostgreSQL 16 + `pgvector` (`chunk_embeddings` 384-d vectors) |
| Local Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (CPU, cached in `hf_cache` volume) |
| Answer Generation | Google Gemini API via official `google-genai` SDK |
| Deployment | Docker Compose (`db`, `backend`, `frontend`) |

```text
D:\doc\
├── docker-compose.yml              # PostgreSQL 16 + pgvector, FastAPI backend, React frontend
├── .env.example                    # Environment configuration template (keep .env out of Git)
├── scripts/
│   └── demo_preflight.ps1          # Read-only PowerShell preflight verification script
├── docs/
│   ├── CHUNKING_EVALUATION.md      # Framework methodology + Experiment 1 & 2 benchmark evidence
│   ├── EVALUATION_CORPUS.md        # 59-page NIST SP 800-207 corpus provenance & annotations
│   ├── DEMO_SCRIPT.md              # 5-7 minute demo script & recording/screenshot plan
│   └── DEMO_CHECKLIST.md           # Step-by-step preflight checklist
├── frontend/                       # React + TypeScript + Vite UI (Dashboard, Documents, Ask, Conversations)
└── backend/
    ├── app/
    │   ├── api/routes/             # health, documents, search, answers, conversations
    │   ├── models/                 # SQLAlchemy models (documents, pages, chunks, embeddings, conversations, messages, citations)
    │   ├── services/               # extraction, chunking (token + recursive_character), embedding, retrieval, generation, conversations
    │   └── evaluation/             # Offline chunking evaluation runner, metrics, reporting, CLI
    ├── evaluation_datasets/
    │   ├── sample_v1.json          # Synthetic unit/integration test fixture
    │   └── corpus_v1/              # 59-page NIST SP 800-207 PDF, manifest.json (28 Qs, 39 spans), checksums.sha256
    └── tests/                      # Backend unit & integration tests
```

## High-Level Request & Data Flow

1. **Ingestion (`POST /api/v1/documents/upload`):** Validates file type/size -> saves file to `./storage` -> extracts ordered source units -> splits via configured chunking strategy -> embeds chunks locally with `all-MiniLM-L6-v2` -> stores chunks and `384`-d vectors atomically in PostgreSQL/`pgvector`.
2. **Retrieval & Grounded Generation (`POST /api/v1/answers` or `POST /api/v1/conversations/{id}/messages`):** Embeds the user's question locally -> queries `pgvector` cosine similarity filtered by `min_similarity` and document scope -> short-circuits with `insufficient_evidence` (zero Gemini calls) if no passages match -> assembles bounded `<source>` context -> calls Google Gemini structured JSON output -> validates every citation against PostgreSQL chunk records -> strips unverified markers -> persists messages & verified citations (in conversation mode) -> returns grounded answer.

## Setup & Local Docker Startup

### Prerequisites
- Docker Desktop (running)
- A Google Gemini API key from Google AI Studio
- *(Optional for host test runs)* Python 3.12+/3.13 and Node.js 20+

### 1. Environment Configuration
Copy `.env.example` to `.env` in the repository root (never commit `.env`):

```powershell
cd D:\doc
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` and review the default host ports:
- `POSTGRES_PORT=5434` (PostgreSQL 16 + pgvector)
- `BACKEND_PORT=8003` (FastAPI backend)
- `FRONTEND_PORT=5173` (React frontend, configured with `VITE_API_BASE_URL=http://localhost:8003`)

Key chunking and generation settings:
- `CHUNKING_STRATEGY=token` (`token` or `recursive_character`)
- `CHUNK_SIZE_TOKENS=800`, `CHUNK_OVERLAP_TOKENS=120`
- `RECURSIVE_CHUNK_SIZE_CHARS=1000`, `RECURSIVE_CHUNK_OVERLAP_CHARS=150`
- `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` (`EMBEDDING_DIMENSION=384`)
- `GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_TEMPERATURE=0.1`, `GEMINI_MAX_TOKENS=768`

### 2. Start Services with Docker Compose

```powershell
cd D:\doc
docker compose up -d --build
docker compose ps
```

Verify liveness, readiness, and frontend availability (or run `.\scripts\demo_preflight.ps1`):

```powershell
curl.exe -s http://localhost:8003/health/live
curl.exe -s http://localhost:8003/health/ready
```

### 3. Application & API Documentation Locations
- **Frontend UI:** `http://localhost:5173` (`/`, `/documents`, `/documents/:id`, `/ask`, `/conversations`)
- **Swagger / OpenAPI UI:** `http://localhost:8003/docs`
- **OpenAPI JSON:** `http://localhost:8003/openapi.json`

Core API endpoints:
- `GET /health/live`, `GET /health/ready`
- `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/status`, `POST /api/v1/documents/{id}/reindex`, `DELETE /api/v1/documents/{id}`
- `POST /api/v1/search`
- `POST /api/v1/answers`
- `POST /api/v1/conversations`, `GET /api/v1/conversations`, `GET /api/v1/conversations/{id}`, `PATCH /api/v1/conversations/{id}`, `DELETE /api/v1/conversations/{id}`, `POST /api/v1/conversations/{id}/documents`, `DELETE /api/v1/conversations/{id}/documents/{document_id}`, `GET /api/v1/conversations/{id}/messages`, `POST /api/v1/conversations/{id}/messages`

## Chunking Strategies & Empirical Evaluation Findings

The backend implements two selectable chunking strategies:
- **`token`** (production default): Splits extracted units using the `all-MiniLM-L6-v2` HuggingFace tokenizer (`800` tokens, `120` overlap).
- **`recursive_character`**: Recursively splits on structural boundaries (`\n\n`, `\n`, `. `, `! `, `? `, `; `, `, `, ` `) up to `1,000` characters (`150` overlap).

Both strategies were evaluated offline inside the Linux Docker backend container on `NIST SP 800-207: Zero Trust Architecture` (`59` PDF pages, `28` manually verified questions, `39` verbatim evidence spans, `sentence-transformers/all-MiniLM-L6-v2`, `top_k=5`, `min_similarity=0.2`, `warmup=2`, `repetitions=5`):

| Experiment & Strategy | Parameters | Chunks | Avg Tokens | Precision@5 | Recall@5 | MRR | p50 Latency (ms) | Valid Locators |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 — `token` (default) | `800 / 120` tokens | `65` | `551.38` | `0.1429` | `0.6250` | `0.4625` | `5.3307` | `100.00%` |
| Exp 1 — `recursive_character` (default) | `1000 / 150` chars | `205` | `124.09` | `0.2143` | `0.6845` | `0.5310` | `14.1655` | `100.00%` |
| Exp 2 — `token` (controlled) | `160 / 24` tokens | `286` | `135.93` | `0.1786` | `0.5774` | `0.4994` | `20.9953` | `100.00%` |
| Exp 2 — `recursive_character` (controlled) | `1000 / 150` chars | `205` | `124.09` | `0.2143` | `0.6845` | `0.5310` | `9.1004` | `100.00%` |

`recursive_character` scored higher on the measured retrieval metrics in both experiments on this corpus, including after reducing the granularity confound in Experiment 2. These figures reflect **retrieval-only** performance on one 59-page technical PDF with 28 questions and one embedding model (`all-MiniLM-L6-v2`); they do not establish universal superiority or measure Gemini answer quality.

## Testing Instructions

### Backend
```powershell
cd D:\doc\backend
.\.venv\Scripts\ruff.exe check app tests
.\.venv\Scripts\pytest.exe tests/unit tests/integration/test_evaluation_runner.py -q
# Full suite (requires running PostgreSQL test database):
.\.venv\Scripts\pytest.exe -v
```

### Frontend
```powershell
cd D:\doc\frontend
npm run test
npm run typecheck
npm run lint
npm run build
```

## Known Limitations

- **External generation API:** Answer generation requires outbound HTTPS access and a valid `GEMINI_API_KEY`.
- **No authentication or RBAC:** Designed as a single-tenant local/portfolio application without user accounts, authorization, or multi-tenant isolation.
- **Dense vector retrieval only:** Uses `pgvector` cosine similarity without hybrid BM25 lexical search or cross-encoder reranking.
- **No OCR or response streaming:** Scanned image-only PDFs are not OCR-processed, and answers return as standard JSON responses rather than streamed tokens.
- **Citation validation scope:** Server-side validation verifies chunk identity, source locators, and verbatim excerpt presence against PostgreSQL records; it does not perform formal semantic entailment verification.

## Documentation Links

- [Chunking Evaluation Framework & Empirical Results](docs/CHUNKING_EVALUATION.md)
- [NIST SP 800-207 Evaluation Corpus Documentation](docs/EVALUATION_CORPUS.md)
- [Live Demo Script & Recording Plan](docs/DEMO_SCRIPT.md)
- [Demo Preflight Checklist](docs/DEMO_CHECKLIST.md)
