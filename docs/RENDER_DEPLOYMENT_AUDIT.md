# Render Production Deployment Audit — Document Q&A with Citations

**Audit Date:** 2026-12-30
**Repository:** `D:\doc`
**Target Platform:** Render (Public Deployment)
**Audit Scope:** Read-only production compatibility audit (Phase 1). No production code, Dockerfiles, migrations, or environment files were modified during this audit.

---

## 1. Existing Architecture

The application is a local-first Retrieval-Augmented Generation (RAG) Document Q&A system currently orchestrated with Docker Compose (`docker-compose.yml`).

### Backend (`backend/`)
- **Framework & Runtime:** Python 3.12 (`python:3.12-slim`), FastAPI, Uvicorn (`uvicorn[standard]`), Pydantic Settings (`pydantic-settings`).
- **Database & Migrations:** SQLAlchemy 2.0 (`psycopg2-binary`), Alembic (5 linear migrations from `0001_initial_schema` to head `0005_citation_source_locators`), PostgreSQL 16 (`pgvector/pgvector:pg16`), `pgvector` (`vector(384)`), `pgcrypto`.
- **Document Ingestion & Storage:** Local filesystem storage configured via `STORAGE_DIR` (Docker default `/app/storage`), PyMuPDF (`pymupdf`) for PDFs, `python-docx` for DOCX, UTF-8/latin-1 decoding for TXT. Supports streaming uploads (25 MB default cap), magic-byte validation, DOCX zip-bomb protection (100 MB uncompressed cap), and two-phase recoverable deletion (`.trash` staging).
- **Chunking & Embeddings:** Configurable `token` or `recursive_character` chunking (`CHUNKING_STRATEGY`), local CPU Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions) via CPU-only PyTorch wheels, loaded lazily on first embedding call.
- **Retrieval & Generation:** pgvector cosine similarity search, Google Gemini API via the official `google-genai` SDK (`GEMINI_API_KEY` as `SecretStr`, default model `gemini-3.5-flash-lite`), strict server-side citation validation, and persistent multi-turn conversations.
- **Health Endpoints:**
  - `GET /health/live` — lightweight liveness probe (no DB, disk, or ML calls).
  - `GET /health/ready` — readiness probe verifying PostgreSQL connectivity (`SELECT 1`), `vector` extension, all 8 core tables, `chunk_embeddings.embedding` type (`vector(384)`), and write permissions on `STORAGE_DIR`.

### Frontend (`frontend/`)
- **Stack:** React 18, TypeScript, Vite (`vite` 5.x), Tailwind CSS, React Router v6 (`BrowserRouter`), Axios (`65_000` ms timeout).
- **Routes:** `/`, `/documents`, `/documents/:documentId`, `/ask`, `/conversations`, `/conversations/:conversationId`.
- **API Coupling:** Reads `import.meta.env.VITE_API_BASE_URL` at build time (fallback `localhost:8003`).
- **Local Container:** Multi-stage `node:20-alpine` build served by `nginx:1.27-alpine` with `try_files $uri $uri/ /index.html;` SPA fallback.

### Local Infrastructure (`docker-compose.yml`)
- 3 containers: `postgres` (`pgvector/pgvector:pg16`), `backend` (port `8003:8000`), `frontend` (port `5173:80`).
- Persistent Docker named volumes: `postgres_data`, `backend_storage` (`/app/storage`), `hf_cache` (`/app/.cache/huggingface`).

---

## 2. Recommended Render Architecture

Render does not run `docker-compose.yml` directly as a multi-container stack. The clean, idiomatic Render topology maps each component to its native Render resource:

```text
[Public Browser]
      │
      ├── HTTPS ──► Render Static Site (frontend/)
      │               • Build: npm ci && npm run build
      │               • Publish: dist
      │               • Rewrite: /* -> /index.html (SPA fallback)
      │               • Env: VITE_API_BASE_URL=<RENDER_BACKEND_URL>
      │
      └── HTTPS ──► Render Web Service — Docker (backend/)
                      • Runtime: Docker (backend/Dockerfile)
                      • Health Check: /health/live (or /health/ready)
                      • Pre-Deploy Command: alembic upgrade head
                      • Persistent Disk: mounted at /var/data
                          - STORAGE_DIR=/var/data/storage
                          - HF_HOME=/var/data/hf_cache
                      │
                      ├── Private Network ──► Render Managed PostgreSQL (pgvector)
                      │                         • Internal DATABASE_URL
                      │
                      └── Outbound HTTPS ───► Google Gemini API (google-genai)
```

### Deployment Modes: Temporary Demo vs. Reliable Public Deployment

| Aspect | Temporary / Low-Cost Demo | Reliable Public Deployment (Recommended) |
| :--- | :--- | :--- |
| **Frontend** | Render Static Site (Free) | Render Static Site (Free — global CDN, automatic TLS) |
| **Backend Web Service** | Render Starter (512 MB RAM) — **NOT viable** for PyTorch + `all-MiniLM-L6-v2` (high OOM risk) | Render **Standard** (2 GB RAM, 1 CPU) — safely holds Python + CPU PyTorch + `all-MiniLM-L6-v2` + PyMuPDF |
| **Persistent Disk** | Not available on Free tier; requires Starter+ Web Service | Attached Render Persistent Disk (e.g., 2–5 GB at `/var/data`) for `STORAGE_DIR` and `HF_HOME` |
| **PostgreSQL** | Render Free PostgreSQL (expires after 30 days, 256 MB RAM, 1 GB storage) | Render Basic-256MB or Basic-1GB Managed PostgreSQL (persistent, backups, no 30-day expiry) |
| **Cold Starts** | Free Web Services spin down after 15 min idle (50s+ cold start + model reload) | Paid Web Services stay always-on; zero spin-down cold starts |
| **Public Protection** | Acceptable only for short-lived personal testing with non-sensitive sample docs | Requires rate limiting, upload caps, and either auth or explicit public-sandbox guardrails |

> **Critical Platform Finding:** A **Render Free Web Service (512 MB RAM, no Persistent Disk, 15-minute idle spin-down)** cannot reliably run this backend in its current architecture because CPU PyTorch + `sentence-transformers/all-MiniLM-L6-v2` + FastAPI/Uvicorn typically consumes **650–950 MB RSS** on first embedding call, causing out-of-memory (OOM) crashes (`SIGKILL` / Exit 137).

---

## 3. Compatibility Findings Summary

Each component was inspected in the repository and classified using one of four statuses:
- `COMPATIBLE` — Works on Render without code or structural changes.
- `CONFIGURATION REQUIRED` — Works on Render once Render service settings / environment variables are configured.
- `CODE CHANGES REQUIRED` — Works partially or unsafely today; needs targeted code changes in Phase 2 before production launch.
- `DEPLOYMENT BLOCKER` — Will fail to boot, connect, or stay up on Render unless resolved in Phase 2.

| Area | Inspected File(s) | Status | Finding & Impact |
| :--- | :--- | :--- | :--- |
| **1. Dynamic `$PORT` Binding** | `backend/Dockerfile`, `backend/entrypoint.sh` | `DEPLOYMENT BLOCKER` | `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]` hardcodes port `8000` and ignores Render's injected `$PORT` environment variable (typically `10000`). Render's port scanner will fail health checks if the container does not bind to `$PORT` (or if Render's `PORT` is not explicitly aligned). |
| **2. `DATABASE_URL` Scheme Normalization** | `backend/app/core/config.py`, `backend/app/db/session.py`, `backend/alembic/env.py` | `DEPLOYMENT BLOCKER` | `Settings.sqlalchemy_database_url` returns `self.database_url` verbatim. Render PostgreSQL URLs frequently use the `postgres` URI scheme, which SQLAlchemy 2.0 rejects with `NoSuchModuleError: Can't load plugin: sqlalchemy.dialects:postgres`. Must normalize the `postgres` scheme to `postgresql+psycopg2`. |
| **3. RAM Footprint (CPU PyTorch + MiniLM)** | `backend/Dockerfile`, `backend/requirements.txt`, `backend/app/services/embedding/sentence_transformer_provider.py` | `DEPLOYMENT BLOCKER` *(on 512 MB tiers)* | Loading `torch` (CPU) + `sentence-transformers/all-MiniLM-L6-v2` + FastAPI exceeds 512 MB RAM (Free / Starter tiers), risking immediate OOM kills during first upload/query. Requires Render **Standard (2 GB RAM)** tier (or replacing local PyTorch inference with a remote/ONNX embedding runtime, which is out of scope unless requested). |
| **4. Ephemeral Filesystem & Non-Root Disk Permissions** | `backend/Dockerfile`, `backend/app/services/document_storage_service.py`, `backend/app/api/routes/health.py` | `CODE CHANGES REQUIRED` | `Dockerfile` sets `USER appuser` and defaults `STORAGE_DIR` to `/app/storage`. On Render, `/app/storage` is ephemeral and wiped on every deploy/restart. Furthermore, Render Persistent Disks are mounted owned by `root:root` (or specific UIDs), which can cause `PermissionError` under non-root `appuser` and fail `/health/ready` unless ownership/permissions or startup initialization is handled. |
| **5. Cold-Start Model Download & Request Timeouts** | `backend/app/services/embedding/sentence_transformer_provider.py`, `backend/app/services/document_service.py`, `frontend/src/api/client.ts` | `CODE CHANGES REQUIRED` | `all-MiniLM-L6-v2` (~90 MB) is downloaded lazily on the first embedding call inside a synchronous HTTP request (`POST /api/v1/documents/upload` or `/ask`). Combined with extraction + embedding, first-request latency can exceed the frontend's 65-second Axios timeout or Render's 100-second HTTP proxy timeout. Pre-caching the model in the Docker image or persistent disk and/or warming on startup prevents first-user timeouts. |
| **6. Public Security: No Auth & No Rate Limiting** | `backend/app/main.py`, `backend/app/api/router.py`, `backend/app/api/routes/documents.py`, `backend/app/api/routes/conversations.py` | `CODE CHANGES REQUIRED` | All endpoints (`upload`, `delete`, `reindex`, `answers`, `conversations`) are completely unauthenticated and unthrottled. On a public Render URL, any visitor can read/delete all uploaded documents and conversations and trigger unlimited paid Gemini API calls. |
| **7. Database Connection Pool Sizing & SSL** | `backend/app/db/session.py`, `backend/app/core/config.py` | `CONFIGURATION REQUIRED` | `pool_pre_ping=True` is already enabled (good for managed Postgres). Default `db_pool_size=5` + `db_max_overflow=10` (max 15 connections per worker) fits Render Basic-256MB+ plans for 1 worker, but should be tuned conservatively (`DB_POOL_SIZE=3`, `DB_MAX_OVERFLOW=5`) on smaller plans. External DB connections require `?sslmode=require` in `DATABASE_URL`; internal Render URLs run over private TLS/network. |
| **8. Startup Migrations vs. Pre-Deploy Command** | `backend/entrypoint.sh`, `backend/alembic/versions/*` | `CONFIGURATION REQUIRED` | `entrypoint.sh` runs `alembic upgrade head` on container start when `RUN_MIGRATIONS_ON_STARTUP=true`. All 5 migrations are strictly linear, idempotent for extensions (`CREATE EXTENSION IF NOT EXISTS pgcrypto/vector`), and single-head (`0005_citation_source_locators`). For Render, set `RUN_MIGRATIONS_ON_STARTUP=false` and run `alembic upgrade head` in Render's **Pre-Deploy Command** so failed migrations block cutover safely. |
| **9. CORS Origins** | `backend/app/main.py`, `backend/app/core/config.py` | `CONFIGURATION REQUIRED` | Default `CORS_ORIGINS` only permits `localhost:5173` (and IPv4 loopback on port 5173). Production must set `CORS_ORIGINS` to the exact Render Static Site HTTPS origin (no trailing slash). |
| **10. Frontend Static Site Build & SPA Routing** | `frontend/package.json`, `frontend/vite.config.ts`, `frontend/src/api/client.ts`, `frontend/src/routes/AppRoutes.tsx`, `frontend/nginx.conf` | `CONFIGURATION REQUIRED` | Vite production build (`npm ci && npm run build` -> `dist/`) is fully compatible with Render Static Sites. Must configure `VITE_API_BASE_URL` to the Render backend HTTPS URL before building and add Render Static Site Rewrite Rule: Source `/*` -> Destination `/index.html` (Action: `Rewrite`) to match `nginx.conf`. |
| **11. Gemini API Integration** | `backend/app/services/generation/gemini_provider.py`, `backend/app/core/config.py` | `COMPATIBLE` | Uses official `google-genai` SDK, `SecretStr` for `GEMINI_API_KEY`, explicit `httpx.Timeout(60.0)`, and `HttpRetryOptions(attempts=1)`. Only requires setting `GEMINI_API_KEY` as a Render secret env var. |
| **12. Upload Validation & Path Safety** | `backend/app/services/document_storage_service.py` | `COMPATIBLE` | Enforces streaming size cap (`MAX_UPLOAD_SIZE_MB=25`), extension + MIME + magic-byte checks, DOCX uncompressed size cap (100 MB), filename sanitization, relative DB storage paths (`originals/<id>/<id><ext>`), and `Path.relative_to()` traversal protection. |
| **13. Health Probes & Error Handling** | `backend/app/api/routes/health.py`, `backend/app/main.py` | `COMPATIBLE` | `/health/live` and `/health/ready` provide clean liveness/readiness separation. Global exception handlers return sanitized `ErrorResponse` envelopes without leaking stack traces or secrets. |

---

## 4. Required Code Changes (For Phase 2)

No code was modified in Phase 1. The following minimal, targeted changes are required in Phase 2 to make the application production-ready on Render without breaking local Docker Compose:

1. **Dynamic `$PORT` Support (`backend/Dockerfile` and `backend/entrypoint.sh`):**
   - Update the container startup command to bind Uvicorn to `${PORT:-8000}` (e.g., via `exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"` or an equivalent shell entrypoint wrapper) while keeping `--port 8000` as the default for local Docker Compose.
   - Pass `--proxy-headers` and `--forwarded-allow-ips='*'` to Uvicorn so FastAPI logs and client IP extraction work accurately behind Render's reverse proxy.

2. **`DATABASE_URL` Scheme Normalization (`backend/app/core/config.py`):**
   - In `Settings.sqlalchemy_database_url`, normalize a `postgres` URI prefix to `postgresql+psycopg2` (and plain `postgresql` to `postgresql+psycopg2`) so both Render internal/external connection strings and local URLs work seamlessly with SQLAlchemy 2.0 and Alembic.

3. **Persistent Disk Permission & Cache Resilience (`backend/Dockerfile` and/or `backend/entrypoint.sh`):**
   - Ensure `STORAGE_DIR` (e.g., `/var/data/storage`) and `HF_HOME` (e.g., `/var/data/hf_cache`) are created on startup if missing, and handle non-root container UID compatibility with Render Persistent Disk mounts (or pre-bake the `all-MiniLM-L6-v2` Hugging Face model snapshot into `/app/.cache/huggingface` during `docker build` so cold starts do not depend on downloading from Hugging Face at runtime).

4. **Public Abuse & Cost Protection (`backend/app/main.py` and/or middleware/config):**
   - Add configurable per-IP rate limiting (e.g., via `slowapi` or lightweight in-memory sliding-window middleware for single-instance Render deploys) on high-cost endpoints:
     - `POST /api/v1/answers`
     - `POST /api/v1/conversations/{id}/messages`
     - `POST /api/v1/documents/upload`
     - `POST /api/v1/documents/{id}/reindex`
   - Optionally add a lightweight access gate (e.g., optional `PUBLIC_DEMO_READ_ONLY` mode or `API_ACCESS_TOKEN` header) if you want to prevent anonymous visitors from deleting curated demo documents or exhausting your Gemini quota.

5. **Render Blueprint (`render.yaml`, Optional but Recommended):**
   - Add a `render.yaml` Infrastructure-as-Code manifest at the repository root defining the Static Site, Docker Web Service, Persistent Disk, Managed PostgreSQL database, health check path, pre-deploy migration command, and non-secret environment variables.

6. **Embedding Model Startup Preload (Optional, Recommended for UX):**
   - Add an optional `PRELOAD_EMBEDDING_MODEL=true` lifespan hook in `backend/app/main.py` (default `false` in dev/test, `true` in production) so `all-MiniLM-L6-v2` loads before Render routes live user traffic, eliminating first-request 65s timeout risks.

---

## 5. Storage Recommendation

### Current Behavior
- `DocumentStorageService` stores uploaded originals at `<STORAGE_DIR>/originals/<document_id>/<document_id><ext>` and persists only the **relative path** (`originals/<uuid>/<uuid>.<ext>`) in PostgreSQL `documents.storage_path`.
- Staging uploads use `<STORAGE_DIR>/.tmp/` and two-phase deletions use `<STORAGE_DIR>/.trash/`.
- Note: `DocumentIndexingService.reindex_document()` reads extracted text from PostgreSQL (`document_pages`), not from disk, and there is currently no raw-file download endpoint. However, `/health/ready` requires `STORAGE_DIR` to be writable, and `delete_document()` stages files from `STORAGE_DIR`.

### Render Recommendation
- **Do NOT rely on Render's ephemeral container filesystem (`/app/storage`)** for production; every deploy, restart, or instance replacement wipes it.
- **Attach a Render Persistent Disk** to the backend Web Service:
  - **Mount Path:** `/var/data`
  - **Size:** `2 GB` to `5 GB` (sufficient for uploaded PDFs/DOCX/TXT plus optional Hugging Face cache).
  - **Environment Variables:**
    - `STORAGE_DIR=/var/data/storage`
    - `HF_HOME=/var/data/hf_cache` (or bake the model into `/app/.cache/huggingface` during Docker build so the disk stores only user documents).
- **Scaling Caveat:** Render Persistent Disks attach to a single service instance (zero-downtime deploys briefly swap disks with a short pause; horizontal multi-instance scaling is incompatible with local disks). If multi-instance scaling is ever needed in the future, migrate `DocumentStorageService` to S3-compatible object storage (e.g., Cloudflare R2 or AWS S3).

---

## 6. Database Migration Plan

### Verified Alembic State
The repository has a clean, strictly linear 5-migration chain with a single head:

1. `0001_initial_schema` (`down_revision: None`) — Executes `CREATE EXTENSION IF NOT EXISTS pgcrypto` and `CREATE EXTENSION IF NOT EXISTS vector`, creates all 8 core tables (`documents`, `document_pages`, `document_chunks`, `chunk_embeddings` with `vector(384)`, `conversations`, `conversation_documents`, `messages`, `message_citations`), constraints, and indexes.
2. `0002_phase2_source_locators` — Adds `source_page_number`, `source_locator`, `needs_ocr`, `extraction_warnings` to `document_pages`.
3. `0003_chunk_source_locators` — Adds `source_page_number`, `source_locator` to `document_chunks`.
4. `0004_nullable_chunk_page_range` — Makes `document_chunks.page_start` and `page_end` nullable for non-paginated DOCX/TXT chunks.
5. `0005_citation_source_locators` (**HEAD**) — Adds `source_id`, `source_locator`, `section_title` to `message_citations`.

### Render PostgreSQL Compatibility
- **Extensions:** Because `0001_initial_schema.py` runs `CREATE EXTENSION IF NOT EXISTS pgcrypto` and `CREATE EXTENSION IF NOT EXISTS vector` directly, the backend does **not** depend on `docker/postgres/init/01_init_pgvector.sql`. Render Managed PostgreSQL supports both `pgcrypto` and `pgvector`.
- **SSL:** Use Render's **Internal Database URL** for the backend Web Service (private network inside Render). When running Alembic or `psql` from outside Render using the **External Database URL**, append `?sslmode=require`.
- **Execution Strategy:**
  - Set `RUN_MIGRATIONS_ON_STARTUP=false` on the Render Web Service.
  - Configure Render's **Pre-Deploy Command** to:
    ```bash
    alembic upgrade head
    ```
  - This ensures migrations execute once per deploy, are repeatable/idempotent, and abort the deploy before traffic shifts if a migration fails.

---

## 7. Environment Variable Inventory

All environment variables were verified directly from `backend/app/core/config.py`, `backend/Dockerfile`, `backend/entrypoint.sh`, `docker-compose.yml`, and `frontend/src/api/client.ts`. No secret values are included.

### Backend Web Service Variables

| Variable Name | Purpose | Required / Optional | Local Dev Source / Default | Production Requirement (Render) | Secret / Non-Secret |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PORT` | HTTP port injected by Render | Required (auto-injected by Render) | `8000` (Docker) / `8003` (host) | Bind Uvicorn to `${PORT:-8000}` | Non-secret |
| `APP_ENV` | Runtime environment (`development`/`test`/`production`) | Required | `development` | `production` | Non-secret |
| `DEBUG` | Enable debug mode | Optional | `false` | `false` | Non-secret |
| `LOG_LEVEL` | Logging verbosity | Optional | `INFO` | `INFO` | Non-secret |
| `API_V1_PREFIX` | API route prefix | Optional | `/api/v1` | `/api/v1` | Non-secret |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | **Required** | `localhost:5173` (+ loopback) | Exact Render Static Site HTTPS origin | Non-secret |
| `DATABASE_URL` | Full PostgreSQL connection URI | **Required** | Set in `docker-compose.yml` | Render Managed Postgres **Internal Database URL** (requires Phase 2 scheme normalization) | **Secret** |
| `DB_POOL_SIZE` | SQLAlchemy steady connection pool size | Optional | `5` | `3`–`5` (match Postgres plan limit) | Non-secret |
| `DB_MAX_OVERFLOW` | SQLAlchemy burst connections | Optional | `10` | `5`–`10` | Non-secret |
| `DB_ECHO` | SQL query echo logging | Optional | `false` | `false` | Non-secret |
| `RUN_MIGRATIONS_ON_STARTUP` | Run `alembic upgrade head` in `entrypoint.sh` | Optional | `true` | `false` (use Render Pre-Deploy Command) | Non-secret |
| `STORAGE_DIR` | Root directory for uploaded originals/tmp/trash | **Required** | `./storage` (`/app/storage` in Docker) | `/var/data/storage` (on Persistent Disk) | Non-secret |
| `HF_HOME` | Hugging Face model/tokenizer cache path | Optional | `/app/.cache/huggingface` | `/var/data/hf_cache` (or pre-baked `/app/.cache/huggingface`) | Non-secret |
| `MAX_UPLOAD_SIZE_MB` | Max single file upload size (MB) | Optional | `25` | `10`–`25` (recommend `10`–`15` for public demo) | Non-secret |
| `ALLOWED_EXTENSIONS` | Comma-separated upload extensions | Optional | `.pdf,.docx,.txt` | `.pdf,.docx,.txt` | Non-secret |
| `EXTRACTION_TIMEOUT_SECONDS` | Per-document extraction thread timeout | Optional | `60.0` | `45.0`–`60.0` | Non-secret |
| `MAX_EXTRACTION_PAGES` | Max pages per document | Optional | `1000` | `100`–`250` (public DoS safeguard) | Non-secret |
| `MAX_DOCX_UNCOMPRESSED_SIZE_MB` | DOCX zip-bomb protection cap | Optional | `100` | `50`–`100` | Non-secret |
| `CHUNKING_STRATEGY` | Active chunking strategy (`token` / `recursive_character`) | Optional | `token` | `token` (or `recursive_character`) | Non-secret |
| `CHUNK_SIZE_TOKENS` | Token chunk size | Optional | `800` | `800` | Non-secret |
| `CHUNK_OVERLAP_TOKENS` | Token chunk overlap | Optional | `120` | `120` | Non-secret |
| `RECURSIVE_CHUNK_SIZE_CHARS` | Recursive chunk size (chars) | Optional | `1000` | `1000` | Non-secret |
| `RECURSIVE_CHUNK_OVERLAP_CHARS` | Recursive chunk overlap (chars) | Optional | `150` | `150` | Non-secret |
| `EMBEDDING_MODEL` | Sentence Transformers model ID | Optional | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Non-secret |
| `EMBEDDING_DIMENSION` | Vector dimension (must match `vector(384)`) | Optional | `384` | `384` | Non-secret |
| `EMBEDDING_BATCH_SIZE` | Embedding batch size | Optional | `32` | `16`–`32` (lower reduces peak RAM) | Non-secret |
| `EMBEDDING_DEVICE` | Torch inference device | Optional | `cpu` | `cpu` | Non-secret |
| `RETRIEVAL_TOP_K` | Default chunks retrieved per query | Optional | `5` | `5` | Non-secret |
| `RETRIEVAL_MIN_SCORE` | Minimum cosine similarity threshold | Optional | `0.2` | `0.2` | Non-secret |
| `GEMINI_API_KEY` | Google Gemini API key | **Required** | `.env` | Set in Render Secret Environment Variables | **Secret** |
| `GEMINI_MODEL` | Gemini model ID | Optional | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` (or verified active Gemini Flash model) | Non-secret |
| `GEMINI_TIMEOUT_SECONDS` | Gemini HTTP timeout | Optional | `60.0` | `45.0`–`60.0` | Non-secret |
| `GEMINI_TEMPERATURE` | LLM sampling temperature | Optional | `0.1` | `0.1` | Non-secret |
| `GEMINI_MAX_TOKENS` | Max output tokens per answer | Optional | `768` | `768` | Non-secret |
| `CONVERSATION_HISTORY_MAX_MESSAGES` | Prior turns sent to Gemini | Optional | `6` | `6` | Non-secret |
| `CONVERSATION_HISTORY_MAX_CHARS` | Max history characters sent to Gemini | Optional | `4000` | `4000` | Non-secret |

*(Note: Individual `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` variables are only used when `DATABASE_URL` is unset; on Render, `DATABASE_URL` supersedes them.)*

### Frontend Static Site Variables

| Variable Name | Purpose | Required / Optional | Local Dev Source / Default | Production Requirement (Render) | Secret / Non-Secret |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Backend API base URL baked into Vite bundle | **Required** | `localhost:8003` | Exact Render backend HTTPS URL (no trailing slash) | Non-secret (public in client bundle) |

---

## 8. Public Security Risks

Deploying this application publicly on Render introduces several high-severity risks because the existing system was built as a single-tenant, local-first application:

1. **CRITICAL — Zero Authentication & Shared Public Data:**
   - Every visitor to the public URL shares a single global workspace. Anyone can view, search, and delete **all** uploaded documents and **all** conversation histories.
   - **Mitigation:** Never upload private, confidential, or personally identifiable documents to a public unauthenticated deployment. For a public portfolio demo, clearly label the UI as a shared public demo and either add optional read-only/admin protection or schedule periodic cleanup.

2. **CRITICAL — Unthrottled Gemini API Cost & Quota Exhaustion:**
   - `POST /api/v1/answers` and `POST /api/v1/conversations/{id}/messages` have no rate limiting. An automated bot or abusive visitor can exhaust your `GEMINI_API_KEY` quota or incur unexpected API charges within minutes.
   - **Mitigation:** Implement per-IP rate limiting in Phase 2 and configure strict daily/monthly spend caps and quota alerts in Google AI Studio / Google Cloud.

3. **HIGH — CPU / Disk Exhaustion via Public Uploads & Reindexing:**
   - `POST /api/v1/documents/upload` and `POST /api/v1/documents/{id}/reindex` synchronously run PyMuPDF extraction and CPU PyTorch embeddings. Concurrent 25 MB / 1000-page uploads can saturate CPU, fill the Persistent Disk, and block all other users.
   - **Mitigation:** Lower `MAX_UPLOAD_SIZE_MB` (e.g., `10` MB) and `MAX_EXTRACTION_PAGES` (e.g., `150`–`250`), enforce upload rate limits, and consider limiting total stored document count in public demo mode.

4. **MEDIUM — CORS Configuration Discipline:**
   - `CORSMiddleware` currently sets `allow_credentials=True` with `allow_methods=["*"]` and `allow_headers=["*"]`. While `CORS_ORIGINS` is an explicit allowlist, wildcard `*` must **never** be used. Set `CORS_ORIGINS` strictly to the exact Render Static Site origin.

5. **LOW (Well-Hardened Today):**
   - SQL injection is mitigated by SQLAlchemy parameterized queries.
   - Path traversal and DOCX zip bombs are mitigated by `DocumentStorageService`.
   - `GEMINI_API_KEY` is protected via Pydantic `SecretStr` and never exposed to the frontend.
   - Unhandled exceptions return sanitized JSON without stack traces.

---

## 9. ML & Gemini Resource Requirements

| Resource | Requirement / Behavior | Operational Implication on Render |
| :--- | :--- | :--- |
| **Memory (RAM)** | FastAPI + Uvicorn + SQLAlchemy + PyMuPDF (~120 MB) + CPU PyTorch & `sentence-transformers` (~350–500 MB) + `all-MiniLM-L6-v2` weights & inference activations (~150–300 MB) = **~650–950 MB RSS** (spikes higher on large batch embeddings). | **Exceeds 512 MB** (Render Free and Starter plans). Requires **Render Standard (2 GB RAM, 1 CPU)** for reliable operation. |
| **CPU** | Single-worker Uvicorn with CPU-bound PyTorch embedding inference. | Run `--workers 1` only (multiple workers duplicate the ~600+ MB PyTorch model per process and cause OOM). |
| **Disk / Model Cache** | `all-MiniLM-L6-v2` download is ~90 MB; Docker image with CPU PyTorch + dependencies is ~1.5–2.0 GB. | Pre-bake model weights into the Docker image or store `HF_HOME` on the Persistent Disk to avoid repeated Hugging Face downloads. |
| **Timeouts & Cold Starts** | Frontend Axios timeout = `65s`; Render HTTP proxy timeout = `100s`; `EXTRACTION_TIMEOUT_SECONDS = 60s`; `GEMINI_TIMEOUT_SECONDS = 60s`. | Lazy first-request model download + load + large PDF embedding can breach `65s`. Pre-baking + startup preload eliminates this timeout. |
| **Gemini API Latency** | `google-genai` client uses 60s timeout with 1 attempt (no automatic retries). | Transient Gemini 503/429 responses surface directly to the user as clean errors; acceptable for interactive Q&A. |

---

## 10. Cost Considerations (Render Pricing Tiers)

*(Pricing reflects standard Render tier structure; verify current Render billing page before provisioning.)*

| Configuration | Services Included | Approx. Monthly Cost | Suitability |
| :--- | :--- | :--- | :--- |
| **Free / Hobby Attempt** | Static Site (Free) + Free Web Service (512 MB, no disk, spins down) + Free Postgres (30-day expiry) | $0 / mo | **Not viable for this backend.** 512 MB RAM causes PyTorch OOM crashes, ephemeral disk wipes uploads, and Free Postgres expires after 30 days. |
| **Minimal Paid Demo** | Static Site (Free) + Starter Web Service (512 MB, $7) + 1 GB Disk (~$0.25) + Basic-256MB Postgres ($7) | ~$14–$15 / mo | **High OOM Risk.** Starter's 512 MB RAM is still too small for CPU PyTorch + `all-MiniLM-L6-v2` unless embeddings are moved off-box (e.g., Gemini Embeddings API). |
| **Reliable Public Deployment (Recommended for Current Architecture)** | Static Site (Free) + **Standard Web Service** (2 GB RAM, 1 CPU, $25) + 2–5 GB Persistent Disk (~$0.50–$1.25) + **Basic-256MB Postgres** ($7) | **~$33–$34 / mo** (+ Gemini API usage) | **Recommended.** Preserves the exact Phases 1–12 local `all-MiniLM-L6-v2` + pgvector architecture with zero OOM risk, always-on availability, and persistent uploads. |

> **Cost-Saving Architectural Alternative (Optional Discussion Only):** If keeping Render hosting under $15/mo is a strict priority, replacing local PyTorch embeddings with an API embedding provider or lightweight ONNX runtime would allow running on Render Starter (512 MB), but that would alter the verified Phase 1–12 embedding pipeline and `all-MiniLM-L6-v2` evaluation parity. This audit assumes **preserving the existing architecture**.

---

## 11. Deployment Sequence (Target Plan After Phase 2)

1. **Complete Phase 2 Code Changes** (`$PORT` binding, `DATABASE_URL` normalization, disk/cache handling, rate limiting, optional `render.yaml`) and verify locally with `pytest` and Docker Compose.
2. **Provision Render Managed PostgreSQL:** Create a PostgreSQL 16 database in the same region as the backend; copy its **Internal Database URL**.
3. **Provision Render Backend Web Service (Docker):**
   - Root Directory: `backend` (Dockerfile path: `backend/Dockerfile`).
   - Plan: **Standard (2 GB RAM, 1 CPU)**.
   - Attach Persistent Disk at `/var/data` (2–5 GB).
   - Configure all required environment variables (`APP_ENV=production`, `DATABASE_URL`, `GEMINI_API_KEY`, `STORAGE_DIR=/var/data/storage`, `HF_HOME=/var/data/hf_cache`, `RUN_MIGRATIONS_ON_STARTUP=false`, temporary `CORS_ORIGINS`).
   - Set **Pre-Deploy Command:** `alembic upgrade head`.
   - Set **Health Check Path:** `/health/ready` (or `/health/live` if cold-start readiness takes >30s).
4. **Verify Backend Readiness:** Confirm Pre-Deploy migration succeeded (`0005_citation_source_locators`) and `GET <RENDER_BACKEND_URL>/health/ready` returns `200 OK` with `vector(384)` and `storage: ok`.
5. **Provision Render Frontend Static Site:**
   - Root Directory: `frontend`.
   - Build Command: `npm ci && npm run build`.
   - Publish Directory: `dist`.
   - Set `VITE_API_BASE_URL=<RENDER_BACKEND_URL>`.
   - Add Rewrite Rule: `/*` -> `/index.html` (`Rewrite`).
6. **Lock Down Backend CORS:** Update `CORS_ORIGINS` on the backend Web Service to `<RENDER_FRONTEND_ORIGIN>` and redeploy.
7. **Run End-to-End Production Smoke Tests** (Section 12).

---

## 12. Verification Checklist & Commands

After Phase 2 changes and Render deployment, execute the following checks (substituting your actual Render service URLs for `BACKEND_URL` and `FRONTEND_ORIGIN`):

### Backend Health & Schema
```bash
# 1. Liveness probe
curl -i "$BACKEND_URL/health/live"

# 2. Readiness probe (verifies DB, pgvector, 8 tables, vector(384), writable STORAGE_DIR)
curl -i "$BACKEND_URL/health/ready"

# 3. Verify CORS preflight from frontend origin
curl -i -X OPTIONS "$BACKEND_URL/api/v1/documents" \
  -H "Origin: $FRONTEND_ORIGIN" \
  -H "Access-Control-Request-Method: GET"
```

### End-to-End Functional Verification
- [ ] **SPA Deep Links:** Open `$FRONTEND_ORIGIN/documents` and `/conversations` directly in a fresh browser tab and hard-refresh (must return `200 OK`, not `404`).
- [ ] **Upload & Indexing:** Upload a sample PDF (e.g., NIST SP 800-207 or a 2-page PDF) via the UI; confirm status reaches `completed` with non-zero chunks and embeddings.
- [ ] **Persistence Across Restart:** Trigger a manual restart of the Render backend Web Service; verify the uploaded document still lists, remains queryable, and can be deleted cleanly.
- [ ] **Grounded Q&A & Citations:** Ask a question in `/ask` and in a persistent conversation (`/conversations`); confirm Gemini returns a grounded answer with clickable verified `[S1]`/`[S2]` citations that navigate to the exact source page/locator.
- [ ] **Rate Limiting (Post-Phase 2):** Confirm burst requests to `/api/v1/answers` return `429 Too Many Requests` with a clean JSON error response.
- [ ] **No Secret Exposure:** Inspect browser DevTools Network tab and frontend JS bundle to confirm `GEMINI_API_KEY` and `DATABASE_URL` never appear client-side.

---

## 13. Known Limitations

- **Single-Instance Scaling Ceiling:** Because uploaded files live on a Render Persistent Disk and rate limiting (if in-memory) is per-process, the backend is designed for **1 instance with 1 Uvicorn worker** (`--workers 1`). Horizontal scaling would require moving file storage to S3/R2 and rate limiting to Redis.
- **Synchronous Document Ingestion:** `POST /api/v1/documents/upload` extracts, chunks, and embeds synchronously in the request lifecycle. Very large PDFs (hundreds of pages) may still approach the 65s Axios / 100s Render proxy timeout without a background worker queue (e.g., Celery/RQ/ARQ).
- **No OCR for Scanned PDFs:** Image-only PDFs are flagged with `needs_ocr: true` and produce 0 chunks (unchanged from local behavior).
- **No Multi-Tenant User Isolation:** Without adding authentication and user-scoped foreign keys, all public users share the same document library and conversation list.
