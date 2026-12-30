# Demo Preflight Checklist

Use this checklist before a live demonstration or screen recording of **Document Q&A with Citations** on Windows (`D:\doc`).

> **Security rule:** Never print, display, screenshot, or commit `.env` contents or `GEMINI_API_KEY`.

---

## 1. Automated Preflight (Recommended First Step)

Run the read-only PowerShell preflight script from `D:\doc`:

```powershell
cd D:\doc
.\scripts\demo_preflight.ps1
```

Confirm it prints `OVERALL: PASS` and exits with code `0`.

---

## 2. Docker Desktop & Required Containers

Configured host ports in this project:
- **PostgreSQL 16 + pgvector (`docqa-postgres`):** `localhost:5434` (container `5432`)
- **FastAPI Backend (`docqa-backend`):** `localhost:8003` (container `8000`)
- **React Frontend (`docqa-frontend`):** `localhost:5173` (container `80`)

Verify Docker Desktop is running and all three services are `Up` / `healthy`:

```powershell
cd D:\doc
docker compose ps
```

If services are stopped, start them **without** deleting volumes:

```powershell
docker compose up -d
```

---

## 3. Backend Health & Database Readiness

Verify liveness (`status: "ok"`) and readiness (`status: "ready"`, confirming PostgreSQL, `pgvector`, schema tables, `384`-dim vectors, and writable `./storage`):

```powershell
curl.exe -s http://localhost:8003/health/live
curl.exe -s http://localhost:8003/health/ready
```

Verify Alembic migrations are at head:

```powershell
docker compose exec backend alembic current
```

---

## 4. Frontend Availability

Verify the React app responds with HTTP `200`:

```powershell
curl.exe -s -o NUL -w "HTTP %{http_code}`n" http://localhost:5173/
```

Open `http://localhost:5173/` in Chrome or Edge and verify the sidebar bottom-left indicator shows **Backend ready** (green dot).

---

## 5. Corpus PDF, Manifest & Evaluation Reports

Confirm the NIST SP 800-207 corpus, manifest, and both completed experiment report directories exist:

```powershell
Test-Path "D:\doc\backend\evaluation_datasets\corpus_v1\documents\NIST.SP.800-207.pdf"
Test-Path "D:\doc\backend\evaluation_datasets\corpus_v1\manifest.json"
Test-Path "D:\doc\backend\evaluation_results\corpus_v1\summary.json"
Test-Path "D:\doc\backend\evaluation_results\corpus_v1_controlled\summary.json"
```

All four commands should return `True`.

---

## 6. Gemini API Key Check (Without Exposing the Secret)

Check that `.env` contains a non-empty `GEMINI_API_KEY` without printing its value:

```powershell
$keyLine = Select-String -Path "D:\doc\.env" -Pattern '^\s*GEMINI_API_KEY\s*=\s*(.+)$'
if ($keyLine -and $keyLine.Matches[0].Groups[1].Value.Trim() -ne "") {
  Write-Host "GEMINI_API_KEY is configured (value hidden)."
} else {
  Write-Host "GEMINI_API_KEY is MISSING or empty!" -ForegroundColor Red
}
```

---

## 7. Disk Space & Model Cache

Verify sufficient free space on `D:` (at least 2 GB recommended for PDF storage, Postgres data, and HuggingFace model cache):

```powershell
Get-PSDrive D | Select-Object Name, @{n='FreeGB';e={[math]::Round($_.Free / 1GB, 2)}}
```

Confirm the `hf_cache` volume is mounted so `all-MiniLM-L6-v2` does not re-download during the demo:

```powershell
docker volume ls --filter name=hf_cache
```

---

## 8. Browser & Live Workflow Dry Run

Before recording or presenting:
- [ ] Close unrelated browser tabs, disable desktop notifications, and set zoom to `100%`.
- [ ] Confirm `/documents` loads cleanly and can upload/index `NIST.SP.800-207.pdf` (`status: completed`).
- [ ] Confirm `/conversations` creates a conversation, attaches `NIST.SP.800-207.pdf`, and returns a grounded answer with clickable `[S#]` citations.
- [ ] Click a citation card and confirm `/documents/:id?page=N&locator=page:N` scrolls to and highlights the cited page.
- [ ] Reload the conversation page (`F5`) and confirm message history and citations persist from PostgreSQL.
- [ ] Have `docs/CHUNKING_EVALUATION.md` open in a second tab/window for the evaluation walkthrough.
