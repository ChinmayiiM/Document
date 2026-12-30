# Render Backend & Database Production Configuration

This document describes the Phase 2 production backend and PostgreSQL configuration implemented for deploying **Document Q&A with Citations** on Render while preserving local Docker Compose development.

---

## 1. Backend Build & Start Configuration

- **Runtime:** Docker (`backend/Dockerfile`, root directory `backend`)
- **Recommended Plan:** Render **Standard** (2 GB RAM, 1 CPU) — required to run FastAPI + CPU PyTorch + `sentence-transformers/all-MiniLM-L6-v2` without OOM crashes.
- **Dynamic Port Binding:** `backend/entrypoint.sh` starts Uvicorn via `exec` (preserving `SIGTERM`/`SIGINT` graceful shutdown):
  ```sh
  exec uvicorn app.main:app \
      --host 0.0.0.0 \
      --port "${PORT:-8000}" \
      --workers "${UVICORN_WORKERS:-1}" \
      --proxy-headers \
      --forwarded-allow-ips="${FORWARDED_ALLOW_IPS:-*}"
  ```
- **Single Worker Mandate:** Keep `UVICORN_WORKERS=1`. Multiple Uvicorn workers duplicate the ~600+ MB PyTorch model in each process and also split in-memory rate-limit counters.
- **Local Docker Compose Compatibility:** When `PORT` is unset (as in `docker-compose.yml`), the backend defaults to port `8000`, `UVICORN_WORKERS=1`, `STORAGE_DIR=/app/storage`, `HF_HOME=/app/.cache/huggingface`, `PUBLIC_DEMO_MODE=false`, and `RATE_LIMIT_ENABLED=false`.

---

## 2. Database URL Normalization & PostgreSQL Requirements

`backend/app/core/config.py` implements `normalize_database_url()` and validates `DATABASE_URL` without mutating the environment variable or printing credentials:

- `postgres://...` -> `postgresql+psycopg2://...`
- `postgresql://...` -> `postgresql+psycopg2://...`
- `postgresql+psycopg2://...` -> preserved unchanged
- Credentials, host, port, database name, and query parameters (such as `?sslmode=require`) are preserved verbatim.
- Unsupported schemes or malformed URLs raise a safe `ValueError` without exposing secrets.

### Migration Procedure
- Render Blueprint (`render.yaml`) sets `RUN_MIGRATIONS_ON_STARTUP=false` and configures Render's **Pre-Deploy Command** to:
  ```bash
  alembic upgrade head
  ```
- Revision `0001_initial_schema` executes `CREATE EXTENSION IF NOT EXISTS pgcrypto` and `CREATE EXTENSION IF NOT EXISTS vector` directly.
- Current linear migration head: `0005_citation_source_locators`.
- When running migrations from outside Render via the External Database URL, append `?sslmode=require`.

---

## 3. Persistent Disk & Non-Root Container Ownership

- **Production Mount Path:** `/var/data` (Render Persistent Disk, 2 GB+ recommended)
- **Production Paths:**
  - `STORAGE_DIR=/var/data/storage`
  - `HF_HOME=/var/data/hf_cache`
- **Container User UID/GID:** `backend/Dockerfile` explicitly creates non-root `appuser` with **`UID=1000` and `GID=1000`**.
- **Ownership Requirement on Render:** Render Persistent Disks are mounted writable for the container user on standard Docker deployments; however, if a custom disk mount is owned by `root:root` without write permissions for UID `1000`, `backend/entrypoint.sh` and `DocumentStorageService.ensure_writable()` fail fast with a clear diagnostic error reporting the exact `uid`/`gid` and path.
- **Persistence Verification Caveat:** Do not assume persistence until a file is uploaded on the live Render deployment, the backend service is manually restarted, and the document remains listed and queryable.

---

## 4. Embedding Model & Hugging Face Cache Configuration

- **Pinned Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, CPU inference) — unchanged.
- **Singleton Reuse:** `get_embedding_provider()` and `SentenceTransformerEmbeddingProvider._model_cache` ensure one model instance per `(model_name, device)` per process.
- **Docker Build Pre-Caching:** `backend/Dockerfile` accepts `ARG PRECACHE_EMBEDDING_MODEL=true` (pass `--build-arg PRECACHE_EMBEDDING_MODEL=false` for offline/CI builds) to pre-cache the model into `/app/.cache/huggingface` during image build.
- **Runtime Cache & Preload:**
  - Setting `HF_HOME=/var/data/hf_cache` stores Hugging Face artifacts on the Persistent Disk across restarts (first boot downloads once if `/var/data/hf_cache` is empty). Leaving `HF_HOME=/app/.cache/huggingface` loads directly from the pre-baked Docker layer with zero runtime download.
  - Setting `PRELOAD_EMBEDDING_MODEL=true` loads and validates the 384-dimensional model during FastAPI startup lifespan before serving requests, preventing first-user 65-second frontend timeouts.

---

## 5. Configurable Per-IP API Rate Limiting

Implemented in `backend/app/core/rate_limit.py` using a thread-safe `InMemorySlidingWindowRateLimiter`.

### Protected Endpoints
- `POST /api/v1/answers`
- `POST /api/v1/conversations/{conversation_id}/messages`
- `POST /api/v1/documents/upload`
- `POST /api/v1/documents/{document_id}/reindex`

### Configuration Variables
| Variable | Default (Local) | Production (`render.yaml`) | Purpose |
| :--- | :--- | :--- | :--- |
| `RATE_LIMIT_ENABLED` | `false` | `true` | Enable per-IP rate limiting (also auto-enabled when `PUBLIC_DEMO_MODE=true`) |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | `60` | Sliding window duration in seconds |
| `RATE_LIMIT_ANSWERS_PER_MINUTE` | `20` | `20` (demo cap `10`) | Max `POST /api/v1/answers` per IP per window |
| `RATE_LIMIT_MESSAGES_PER_MINUTE` | `20` | `20` (demo cap `10`) | Max `POST /api/v1/conversations/{id}/messages` per IP per window |
| `RATE_LIMIT_UPLOADS_PER_MINUTE` | `5` | `5` (demo cap `3`) | Max `POST /api/v1/documents/upload` per IP per window |
| `RATE_LIMIT_REINDEX_PER_MINUTE` | `5` | `5` (demo cap `2`) | Max `POST /api/v1/documents/{id}/reindex` per IP per window |
| `TRUST_PROXY_HEADERS` | `false` | `true` | Trust `X-Forwarded-For` behind Render's reverse proxy |
| `TRUSTED_PROXY_HOPS` | `1` | `1` | Number of trusted reverse proxies appending to `X-Forwarded-For` |

### Anti-Spoofing, Proxy Trust & Error Format
- **Uvicorn Proxy Trust (`FORWARDED_ALLOW_IPS`):** Uvicorn's `ProxyHeadersMiddleware` treats `*` as `always_trust=True`, which selects the *leftmost* (attacker-spoofable) `X-Forwarded-For` entry. Therefore, `backend/entrypoint.sh` defaults `FORWARDED_ALLOW_IPS` to loopback (`127.0.0.1`) locally, and `render.yaml` explicitly restricts it to loopback + RFC-1918 private proxy CIDRs (`127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16`) so Uvicorn walks `X-Forwarded-For` right-to-left and stops at the first non-private client IP.
- **Application Rate-Limiter IP Extraction (`extract_client_ip`):**
  - When `TRUST_PROXY_HEADERS=false`, `X-Forwarded-For` is completely ignored (`request.client.host` is always used).
  - When `TRUST_PROXY_HEADERS=true`, each entry in `X-Forwarded-For` is validated via `ipaddress.ip_address()` (malformed entries are discarded with safe fallback to `request.client.host`) and the client IP is taken `TRUSTED_PROXY_HOPS` positions from the **right**, preventing left-side header spoofing.
- Exceeded requests return HTTP `429 Too Many Requests` with `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and the standard `ErrorResponse` JSON envelope (`error_code: "rate_limit_exceeded"`).
- **Single-Instance Limitation:** Counters live in process memory for 1 Uvicorn worker and reset on container restart; they are not shared across instances.

---

## 6. Public Demo Mode Safeguards

Because the application does not have user authentication, all public visitors share a single workspace. Setting `PUBLIC_DEMO_MODE=true` enables the following protections (`backend/app/core/demo_guard.py`):

- **Blocked with HTTP `403 Forbidden` (`error_code: "demo_mode_restricted"`):**
  - `DELETE /api/v1/documents/{document_id}`
  - `POST /api/v1/documents/{document_id}/reindex`
  - `DELETE /api/v1/conversations/{conversation_id}`
  - `DELETE /api/v1/conversations/{conversation_id}/documents/{document_id}`
  - `POST /api/v1/documents/upload` (only if `DEMO_ALLOW_UPLOADS=false`)
- **Allowed (Rate-Limited):** `GET` read/health endpoints, `POST /api/v1/search`, `POST /api/v1/answers`, `POST /api/v1/conversations`, `POST /api/v1/conversations/{id}/messages`, and `POST /api/v1/documents/upload` (when `DEMO_ALLOW_UPLOADS=true`).
- **Stricter Effective Caps (Enforced at Upload & Extraction Boundaries):**
  - Early `UploadContentLengthLimitMiddleware` rejects oversized `POST /api/v1/documents/upload` requests with HTTP `413` before multipart buffering, and `DocumentStorageService.save_uploaded_stream()` enforces exact streamed byte caps (`min(MAX_UPLOAD_SIZE_MB, DEMO_MAX_UPLOAD_SIZE_MB)`, default `10` MB) while cleaning up `.part` temp files on rejection.
  - PDF extraction capped at `min(MAX_EXTRACTION_PAGES, DEMO_MAX_EXTRACTION_PAGES)` (default `150` pages in demo mode).
  - Rate limiting is automatically enforced using `min(standard_limit, demo_limit)`.
- **Confidentiality Limitation:** Public demo mode protects shared data from accidental deletion and abuse, **not** from being read by other visitors. All visitors see the same document library and conversation history. Never upload confidential or private documents to a public unauthenticated deployment.

---

## 7. Health Checks

- `GET /health/live` — Lightweight liveness check (no DB, disk, or ML checks).
- `GET /health/ready` — Full readiness check verifying PostgreSQL connectivity, `vector` extension, all 8 core tables, `chunk_embeddings.embedding` type `vector(384)`, and writeability of `STORAGE_DIR`. Configured as `healthCheckPath` in `render.yaml`.

---

## 8. Confirmed Render Blueprint & Plan Identifiers (`render.yaml`)

Validated against Render's official Blueprint YAML reference:
- **Backend Web Service (`docqa-backend`):** `type: web`, `runtime: docker`, `region: oregon`, `plan: standard` (2 GB RAM, 1 CPU), `numInstances: 1`, `preDeployCommand: alembic upgrade head` (supported on paid compute plans), `healthCheckPath: /health/ready`, `disk: { name: docqa-data, mountPath: /var/data, sizeGB: 2 }`.
- **Managed PostgreSQL (`docqa-postgres`):** `region: oregon` (matches backend for private-network internal connectivity), `plan: basic-256mb`, `postgresMajorVersion: "16"`, connected via `fromDatabase: { name: docqa-postgres, property: connectionString }` (internal URL).
- **Secrets:** No plaintext secrets in `render.yaml` (`GEMINI_API_KEY` and `CORS_ORIGINS` use `sync: false`).

---

## 9. Phase 2.1 Verification Summary

- **Backend Lint & Unit Tests:** `ruff check .` passed (`0` errors); full backend unit suite passed (`158 passed, 0 failed`), including upload boundary (`413` + temp cleanup), proxy/spoofing/malformed-header, rate-limiting, demo-mode, and Blueprint checks.
- **Alembic Head:** `0005_citation_source_locators (head)`.
- **Frontend Regression Checks:** `npm run typecheck`, `npm run lint`, `npm test` (6 files, 18 tests), and `npm run build` all passed with zero frontend source changes.
- **Docker & Live PostgreSQL Limitation (Sandbox Environment):** On this Windows execution environment, Docker CLI v29.10.1 does not expose the `docker compose` subcommand and access to the Docker Engine named pipe is denied (`permission denied while trying to connect to the docker API at npipe:////./pipe/docker_engine`), and no host PostgreSQL instance is running. As a result, `tests/integration` passed 4 offline evaluation runner tests and skipped 36 PostgreSQL/live-service tests, and live `docker compose build` / `up` / container-restart persistence checks remain to be executed from a local Docker-enabled terminal before production deployment.

---

## 10. Manual Render Dashboard Configuration Still Required

Before deploying `render.yaml` (in a later phase):
1. Enter `GEMINI_API_KEY` manually in Render Dashboard (`sync: false`).
2. Enter `CORS_ORIGINS` manually as the exact Render Static Site HTTPS origin once the frontend Static Site is provisioned (`sync: false`).
3. Verify Google AI Studio / Cloud billing spend limits and quota alerts on `GEMINI_API_KEY`.
4. Provision the frontend Render Static Site (`frontend/`, build `npm ci && npm run build`, publish `dist`, SPA rewrite `/* -> /index.html`, `VITE_API_BASE_URL=<backend-url>`).
