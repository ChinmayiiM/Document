# Live Demo Script & Recording Plan (5–7 Minutes)

This script guides a realistic, repeatable 5–7 minute demonstration of **Document Q&A with Citations** using the real running application, the 59-page public-domain NIST SP 800-207 corpus, and verified offline chunking benchmarks.

> **Before starting:** Run `.\scripts\demo_preflight.ps1` from `D:\doc` and confirm all checks pass (see `docs/DEMO_CHECKLIST.md`).

---

## 1. Introduction (0:00 – 0:45)

**Talking points:**
- **The problem:** Reviewing long technical, legal, or policy documents (50+ pages) by hand is slow, and standard LLM chat interfaces often hallucinate or omit exact source references.
- **Why grounded citations matter:** Users need answers strictly constrained to their uploaded files, with verifiable citations (document name, page/locator, and passage excerpt) that jump directly to the underlying source text.
- **Application purpose:** **Document Q&A with Citations** ingests PDF, DOCX, and TXT files, indexes them into PostgreSQL + `pgvector`, retrieves relevant passages semantically, generates grounded answers via Google Gemini, validates every citation server-side against stored database chunks, and persists multi-turn conversations.

---

## 2. Architecture Overview (0:45 – 1:30)

Show the running app on the **Dashboard** (`http://localhost:5173/`) and note the green **Backend ready** indicator in the sidebar (backed by `GET /health/ready`).

**Explain the stack and data boundary clearly:**
- **Frontend:** React, TypeScript, Vite, Tailwind CSS (`http://localhost:5173`).
- **Backend:** FastAPI, SQLAlchemy, Alembic (`http://localhost:8003`, OpenAPI docs at `http://localhost:8003/docs`).
- **Database:** PostgreSQL 16 + `pgvector` (`localhost:5434`).
- **Local embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-d) runs locally inside the backend container to embed document chunks and search queries.
- **External LLM generation:** Answer generation uses the **Google Gemini API** (`google-genai` SDK). Be transparent: *embeddings stay local, while the user's question and retrieved document passages are sent to Gemini over HTTPS to generate the grounded answer.*

---

## 3. Document Upload & Indexing (1:30 – 2:30)

**UI route:** Navigate to **Documents** (`/documents`).

1. Upload the real public-domain corpus file:
   `backend/evaluation_datasets/corpus_v1/documents/NIST.SP.800-207.pdf`
   (*NIST Special Publication 800-207: Zero Trust Architecture*, 59 PDF pages, 50 numbered substantive pages).
2. Observe the live upload and indexing lifecycle (`processing` → `completed`) via `POST /api/v1/documents/upload` and status polling (`GET /api/v1/documents/{id}/status`).
3. Click the document to open **Document Detail** (`/documents/:documentId`) and point out:
   - File metadata, `completed` status badge, and real extracted page count (`59` pages) and chunk count.
   - Ordered extracted source units labeled with 1-based PDF page locators (`page:1` … `page:59`).
   - Reindex action (`POST /api/v1/documents/{id}/reindex`) available if chunking configuration changes.

---

## 4. Grounded Question Answering & Citation Navigation (2:30 – 4:15)

**UI route:** Navigate to **Conversations** (`/conversations`), click **New Conversation**, attach `NIST.SP.800-207.pdf`, and submit real questions taken verbatim from `backend/evaluation_datasets/corpus_v1/manifest.json`:

### Question 1 (`q02` — single-span factual question)
- **Submit:**
  > `Why are Trusted Internet Connections (TIC) and perimeter firewalls insufficient on their own?`
- **Expected ground-truth source (`manifest.json`):** `page:13` (printed page 4, *Section 2 Zero Trust Basics*) — TICs and perimeter firewalls help block internet attackers, but are less useful for detecting/blocking internal attacks and cannot protect subjects outside the perimeter (remote workers, cloud services, edge devices).
- **Demonstrate:**
  1. Read the grounded answer and its inline `[S#]` citation markers.
  2. Click the verified citation card to navigate to `/documents/:documentId?page=13&locator=page:13`.
  3. Show the highlighted, auto-scrolled source unit on `page:13` and confirm the passage directly supports the answer.

### Question 2 (`q10` — architectural trade-off question)
- **Submit (in the same conversation):**
  > `What is a downside of using the enhanced identity governance approach with an open network model?`
- **Expected ground-truth source (`manifest.json`):** `page:21` (printed page 12, *Section 3.1.1*) — granting basic network connectivity still lets malicious actors attempt network reconnaissance or launch denial-of-service attacks internally or against a third party.
- **Demonstrate:** Inspect the answer, verify the citation card points to `page:21`, click through to confirm the source passage, and note that any unverified or malformed citations are stripped server-side by `CitationValidator`.

### Optional Question 3 (`q04` — cross-page multi-span question)
- **Submit (if time permits):**
  > `What role does a continuous diagnostics and mitigation (CDM) system play in monitoring enterprise assets?`
- **Expected ground-truth sources (`manifest.json`):** `page:16` (Tenet 5) and `page:19` (Section 3 CDM description).

---

## 5. Persistent Conversations (4:15 – 5:00)

1. Point out that both questions (`q02` and `q10`) and their verified citations are displayed in the same conversation thread.
2. **Reload the browser page (`F5` / `Ctrl+R`).**
3. Return to the conversation from the left conversation list (or notice `/conversations/:conversationId` reloads directly from PostgreSQL via `GET /api/v1/conversations/{id}/messages`).
4. Confirm that:
   - Attached document scope (`NIST.SP.800-207.pdf`) is preserved.
   - All prior user questions, Gemini answers, and clickable verified citations remain intact after refresh.

---

## 6. Offline Chunking Evaluation Evidence (5:00 – 6:15)

Open `docs/CHUNKING_EVALUATION.md` in an editor or browser tab and walk through the two completed real-embedding experiments (`sentence-transformers/all-MiniLM-L6-v2`, `NIST SP 800-207`, 28 questions, 39 spans, `top_k=5`, `min_similarity=0.2`, no Gemini calls):

| Experiment & Strategy | Config | Chunks | Avg Tokens | P@5 | R@5 | MRR | p50 Latency (ms) | Valid Locators |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 — `token` (default) | `800 / 120` tokens | `65` | `551.38` | `0.1429` | `0.6250` | `0.4625` | `5.3307` | `100.00%` |
| Exp 1 — `recursive_character` (default) | `1000 / 150` chars | `205` | `124.09` | `0.2143` | `0.6845` | `0.5310` | `14.1655` | `100.00%` |
| Exp 2 — `token` (controlled) | `160 / 24` tokens | `286` | `135.93` | `0.1786` | `0.5774` | `0.4994` | `20.9953` | `100.00%` |
| Exp 2 — `recursive_character` (controlled) | `1000 / 150` chars | `205` | `124.09` | `0.2143` | `0.6845` | `0.5310` | `9.1004` | `100.00%` |

**Key talking points:**
- Experiment 1 compared default configs (`800/120` tokens vs. `1000/150` chars), which differed sharply in chunk granularity (`65` vs. `205` chunks).
- Experiment 2 approximately matched token granularity (`160/24` tokens vs. `1000/150` chars) without changing production defaults.
- In both experiments, `recursive_character` scored higher on Precision@5, Recall@5, and MRR, and all runs maintained `100.00%` valid `page:N` source locators.
- **Honest scope caveat:** Explicitly note these are **retrieval-only** results on a single 59-page PDF with 28 questions and one embedding model (`all-MiniLM-L6-v2`); they do not prove universal superiority or measure downstream Gemini answer quality.

---

## 7. Conclusion (6:15 – 7:00)

Summarize the end-to-end engineering deliverables and key trade-offs:
- **Implemented capabilities:** Multi-format ingestion (PDF/DOCX/TXT), source-preserving dual-strategy chunking, local `pgvector` semantic retrieval, Gemini structured-output generation with server-side citation validation, persistent multi-turn conversations, React frontend, and a reproducible offline evaluation harness.
- **Key trade-offs:** Local embeddings avoid external embedding costs and keep indexing local, while Gemini handles answer synthesis over HTTPS; dense-only vector retrieval keeps the stack simple (no BM25/reranker yet); no OCR for scanned PDFs and no multi-user auth/RBAC in this single-tenant portfolio scope.

---

## Recording & Screenshot Plan

Capture real application screenshots (no mockups or fabricated charts) and save them under `docs/assets/demo/`:

| # | Suggested Filename | Screen / State to Capture |
| :-: | :--- | :--- |
| 1 | `01-dashboard.png` | Dashboard (`/`) showing green **Backend ready** badge and document/conversation summary |
| 2 | `02-document-upload.png` | Documents (`/documents`) upload area with `NIST.SP.800-207.pdf` selected or uploading |
| 3 | `03-document-indexed.png` | Document Detail (`/documents/:id`) showing `completed` status, 59 pages, and extracted units |
| 4 | `04-grounded-answer.png` | Conversations (`/conversations/:id`) showing `q02` answer with inline `[S#]` markers and citation card |
| 5 | `05-citation-navigation.png` | Document Detail (`/documents/:id?page=13&locator=page:13`) scrolled to highlighted `page:13` passage |
| 6 | `06-persistent-conversation.png` | Conversations view after browser refresh showing multi-turn history (`q02` + `q10`) and citations intact |
| 7 | `07-chunking-evaluation.png` | `docs/CHUNKING_EVALUATION.md` side-by-side Experiment 1 & Experiment 2 benchmark tables |

### Manual Video Recording Sequence (OBS Studio / Windows Game Bar / Loom)
1. Set display to `1920x1080` at `100%` or `125%` scaling, close unrelated tabs/notifications, and hide `.env` files.
2. Run `.\scripts\demo_preflight.ps1` off-camera to confirm `PASS` on all prerequisites.
3. Open `http://localhost:5173/` and `docs/CHUNKING_EVALUATION.md` in two browser/editor windows.
4. Record Sections 1–7 continuously in one 5–7 minute take (pause briefly after clicking citations and reloading so reviewers can read the highlighted source passage).
5. Review playback to verify no API keys, personal bookmarks, or terminal secrets appear on screen.
