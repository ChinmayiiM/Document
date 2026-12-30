# Chunking Strategy Evaluation Framework & Empirical Evidence

This document describes the offline, reproducible chunking-strategy evaluation framework (`backend/app/evaluation/`) and records the verified empirical results from two real-world experiments comparing the two chunking strategies implemented in Document Q&A with Citations:

1. **`token`** — token-aware chunking (`CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`).
2. **`recursive_character`** — recursive character-boundary chunking (`RECURSIVE_CHUNK_SIZE_CHARS`, `RECURSIVE_CHUNK_OVERLAP_CHARS`).

> **Scope note:** This framework measures **retrieval quality, chunk distributions, source-locator preservation, and retrieval-only latency**. It does **not** invoke Gemini or evaluate downstream LLM answer quality or citation accuracy.

## 1. Dataset Description & Provenance

Both completed experiments use the Phase 11 representative corpus stored in `backend/evaluation_datasets/corpus_v1/` (see `docs/EVALUATION_CORPUS.md` for full provenance and checksum details):

| Attribute | Value |
| :--- | :--- |
| Dataset name / version | `nist_sp_800_207_corpus_v1` (`1.0.0`, `is_sample_dataset: false`) |
| Source document | *Zero Trust Architecture* (NIST Special Publication 800-207, August 2020) |
| Authors / Publisher | Scott Rose, Oliver Borchert (NIST), Stu Mitchell (Stu2Labs), Sean Connelly (CISA, DHS) — NIST, U.S. Department of Commerce |
| Official DOI / PDF URL | `https://doi.org/10.6028/NIST.SP.800-207` / `https://nvlpubs.nist.gov/nistpubs/specialpublications/NIST.SP.800-207.pdf` |
| License | Public domain in the United States (17 U.S.C. § 105; NIST attribution appreciated) |
| File & SHA-256 | `documents/NIST.SP.800-207.pdf` (`966,908` bytes), `0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d` |
| Page count & text volume | `59` PDF pages (`50` numbered substantive pages `1`–`50` on PDF pages `10`–`59`), `154,234` extracted source characters (`pymupdf`) |
| Ground-truth annotations | `28` manually verified questions (`10` multi-span, including cross-page evidence), `39` exact verbatim evidence spans across `22` distinct PDF pages |

*(A tiny synthetic fixture `backend/evaluation_datasets/sample_v1.json` with `is_sample_dataset: true` is retained strictly for fast unit/integration testing.)*

## 2. Embedding Model, Environment & Evaluation Configuration

Both experiments were executed inside the Linux Docker backend container (`docqa-backend`) using real local embeddings (no `--offline-smoke`, no hash embeddings, no Gemini API calls):

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (`384` dimensions, cosine similarity)
- **Tokenizer (`token` strategy):** `sentence-transformers/all-MiniLM-L6-v2`
- **Retrieval settings:** `top_k = 5`, `min_similarity = 0.2`, `overlap_threshold = 0.5`
- **Timing protocol:** `warmup_runs = 2` (unmeasured), `repetitions = 5` (measured per question)
- **Runtime:** Python `3.12.16`, `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41`

### Fairness & Isolation Controls

- Both strategies receive the exact same extracted document units, questions, query embedding vectors (embedded once via `QueryEmbeddingService`), similarity function (`cosine_distance_to_similarity`), `top_k`, `min_similarity`, and deterministic tie-breaking `(-round(similarity, 10), chunk_index, chunk_id)`.
- Each strategy runs in an isolated `InMemoryVectorIndex`; chunks from one strategy can never appear in the other's results.
- Zero writes are made to production PostgreSQL tables, Docker volumes, or uploaded document storage.

## 3. Metric Definitions & Deterministic Relevance Rule

Ground-truth spans are chunk-ID-independent (`doc_id`, `page_number`, `source_locator`, `char_start`, `char_end`, and exact verbatim `text`). A retrieved chunk matches an evidence span if and only if:

1. `chunk.doc_id == span.doc_id`.
2. `chunk.source_page_number == span.page_number` (when `page_number` is set), or `chunk.source_locator == span.source_locator` for non-paginated formats.
3. Character overlap ratio `overlap_chars / (span.char_end - span.char_start) >= overlap_threshold` (`0.5`), falling back to normalized text containment / unique word overlap only when offsets are absent.

Aggregate metrics:

- **Precision@K (`K=5`):** `relevant_retrieved_chunks / K` (fixed denominator `K`, even if fewer than `K` chunks pass `min_similarity`).
- **Recall@K (`K=5`):** `unique_matched_evidence_spans / total_annotated_evidence_spans` (deduplicates multiple overlapping chunks matching the same span).
- **MRR (Mean Reciprocal Rank):** Mean of `1 / rank` of the first relevant chunk (`0.0` if none retrieved).
- **Retrieval latency (p50, p95, mean ms):** Measured strictly over index search calls after warm-up; chunking time, chunk embedding time, and query embedding time are reported separately.
- **Chunk statistics:** Chunk counts, character lengths, token lengths, adjacent same-unit overlap, and valid `source_locator` percentage reported separately with explicit units.

## 4. Experiment 1 — Default Configurations (Baseline)

**Source reports:** `backend/evaluation_results/corpus_v1/` (`summary.json`, `comparison_report.md`, `chunk_statistics.csv`, `per_query_results.csv`; generated `2026-12-30T14:49:25.075130+00:00`).

Experiment 1 compared both strategies using their production default configurations:

- **`token`:** `chunk_size_tokens = 800`, `chunk_overlap_tokens = 120`
- **`recursive_character`:** `chunk_size_chars = 1000`, `chunk_overlap_chars = 150`

Because `800` tokens (~`2,383` avg chars) is much coarser than `1,000` characters (~`124` avg tokens), Experiment 1 conflated chunking algorithm behavior with chunk-size granularity (`65` vs. `205` chunks).

| Metric (unit) | `token` (`800 / 120`) | `recursive_character` (`1000 / 150`) |
| :--- | ---: | ---: |
| Precision@5 mean | `0.1429` | `0.2143` |
| Recall@5 mean | `0.6250` | `0.6845` |
| MRR | `0.4625` | `0.5310` |
| Retrieval latency p50 (ms) | `5.3307` | `14.1655` |
| Retrieval latency p95 (ms) | `8.8704` | `25.2982` |
| Retrieval latency mean (ms) | `5.4145` | `15.6038` |
| Chunking time (ms) | `1898.1949` | `15.1062` |
| Chunk embedding time (ms) | `14147.2138` | `24833.9312` |
| Query embedding time (ms) | `27036.0878` | `27036.0878` |
| Total chunks (count) | `65` | `205` |
| Avg / median chunk length (chars) | `2383.15` / `2428.00` | `856.96` / `944.00` |
| Min / max chunk length (chars) | `237` / `3906` | `39` / `1000` |
| Avg / median chunk size (tokens) | `551.38` / `620.00` | `124.09` / `139.00` |
| Min / max chunk size (tokens) | `67` / `799` | `6` / `162` |
| Overlap pairs / avg overlap (chars) | `6` / `111.83` (`0.0923` ratio) | `146` / `147.81` (`0.1569` ratio) |
| Valid source locators (%) | `100.00%` (`65/65`) | `100.00%` (`205/205`) |

## 5. Experiment 2 — Controlled Approximate Granularity Matching

**Source reports:** `backend/evaluation_results/corpus_v1_controlled/` (`summary.json`, `comparison_report.md`, `chunk_statistics.csv`, `per_query_results.csv`; generated `2026-12-30T15:01:24.138880+00:00`).

To reduce the granularity confound from Experiment 1 without altering production defaults, Experiment 2 used per-run CLI overrides to approximately match chunk sizes while keeping all documents, annotations, embeddings, and retrieval settings identical:

- **`token`:** `chunk_size_tokens = 160`, `chunk_overlap_tokens = 24` (`15%` overlap)
- **`recursive_character`:** `chunk_size_chars = 1000`, `chunk_overlap_chars = 150` (`15%` overlap)

> **Approximate matching note:** These parameters are *approximately* matched in average token count (`135.93` vs. `124.09` avg tokens), not guaranteed to produce identical chunk counts or character distributions. Because `token` splits strictly on tokenizer token budgets while `recursive_character` splits on structural separators (`\n\n`, `\n`, `. `, etc.) up to `1,000` characters, `token` produced `286` chunks (avg `599.84` chars) versus `205` chunks (avg `856.96` chars) for `recursive_character`.

| Metric (unit) | `token` (`160 / 24`) | `recursive_character` (`1000 / 150`) |
| :--- | ---: | ---: |
| Precision@5 mean | `0.1786` | `0.2143` |
| Recall@5 mean | `0.5774` | `0.6845` |
| MRR | `0.4994` | `0.5310` |
| Retrieval latency p50 (ms) | `20.9953` | `9.1004` |
| Retrieval latency p95 (ms) | `42.0068` | `10.8061` |
| Retrieval latency mean (ms) | `23.5461` | `9.3201` |
| Chunking time (ms) | `2509.3001` | `42.7494` |
| Chunk embedding time (ms) | `42082.4689` | `34329.1702` |
| Query embedding time (ms) | `35435.6807` | `35435.6807` |
| Total chunks (count) | `286` | `205` |
| Avg / median chunk length (chars) | `599.84` / `709.00` | `856.96` / `944.00` |
| Min / max chunk length (chars) | `40` / `925` | `39` / `1000` |
| Avg / median chunk size (tokens) | `135.93` / `150.00` | `124.09` / `139.00` |
| Min / max chunk size (tokens) | `9` / `160` | `6` / `162` |
| Overlap pairs / avg overlap (chars) | `227` / `73.99` (`0.1053` ratio) | `146` / `147.81` (`0.1569` ratio) |
| Valid source locators (%) | `100.00%` (`286/286`) | `100.00%` (`205/205`) |

## 6. Cross-Experiment Comparison & Analysis

### Side-by-Side Summary

| Configuration | Chunks | Avg Tokens | Avg Chars | P@5 | R@5 | MRR | p50 Latency (ms) | Chunking (ms) | Embedding (ms) | Valid Locators |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1: `token` (`800/120`) | `65` | `551.38` | `2383.15` | `0.1429` | `0.6250` | `0.4625` | `5.3307` | `1898.1949` | `14147.2138` | `100.00%` |
| Exp 2: `token` (`160/24`) | `286` | `135.93` | `599.84` | `0.1786` | `0.5774` | `0.4994` | `20.9953` | `2509.3001` | `42082.4689` | `100.00%` |
| Exp 1: `recursive_character` (`1000/150`) | `205` | `124.09` | `856.96` | `0.2143` | `0.6845` | `0.5310` | `14.1655` | `15.1062` | `24833.9312` | `100.00%` |
| Exp 2: `recursive_character` (`1000/150`) | `205` | `124.09` | `856.96` | `0.2143` | `0.6845` | `0.5310` | `9.1004` | `42.7494` | `34329.1702` | `100.00%` |

### Key Observations

- **Retrieval quality:** `recursive_character` (`1000/150`) achieved higher `Precision@5` (`0.2143`), `Recall@5` (`0.6845`), and `MRR` (`0.5310`) than `token` in **both** Experiment 1 (`800/120`) and Experiment 2 (`160/24`). Reducing `token` chunk size from `800` to `160` tokens improved `Precision@5` (`0.1429` → `0.1786`) and `MRR` (`0.4625` → `0.4994`), but reduced `Recall@5` (`0.6250` → `0.5774`) as more spans were split across smaller boundaries.
- **Latency & processing time:** Retrieval latency scales roughly with indexed chunk count inside `InMemoryVectorIndex`. In Experiment 1, `token` (`65` chunks) was faster at search time (`5.3307 ms` p50 vs. `14.1655 ms`) and chunk embedding (`14.15 s` vs. `24.83 s`). Once chunk granularity was approximately matched in Experiment 2, `recursive_character` (`205` chunks) was faster than `token` (`286` chunks) across retrieval (`9.1004 ms` vs. `20.9953 ms` p50), chunking (`42.75 ms` vs. `2509.30 ms`), and chunk embedding (`34.33 s` vs. `42.08 s`). Note that wall-clock timings for `recursive_character` varied across runs (`14.17 ms` vs. `9.10 ms` p50) due to normal host/container CPU scheduling variance, whereas all retrieval accuracy metrics remained identical.
- **Source-locator coverage:** Every chunk in every run (`65/65`, `286/286`, and `205/205`) preserved a valid non-placeholder `page:N` source locator (`100.00%`).
- **Per-question behavior (28 questions):**
  - `recursive_character` produced **100% identical** per-question `Recall@5` and `MRR` across Experiment 1 and Experiment 2, confirming deterministic retrieval.
  - Six questions (`q01`, `q09`, `q14`, `q16`, `q17`, `q27`) returned `0` relevant hits in top-5 across all configurations, indicating semantic-retrieval misses from the embedding model rather than chunk-boundary differences alone.
  - Shrinking `token` from `800/120` to `160/24` gained hits on `q03`, `q05`, and `q18`, but lost hits on `q08` and `q28` (reducing full-recall questions from `17/28` to `13/28`, compared to `18/28` for `recursive_character`).
  - In Experiment 2 head-to-head, `recursive_character` achieved higher `Recall@5` on `7` questions (`q04`, `q08`, `q15`, `q19`, `q21`, `q23`, `q26`), while `token` (`160/24`) achieved higher `Recall@5` on `1` question (`q12`).

### Interpretation

On this corpus and evaluation setup, `recursive_character` chunking performed better on the measured retrieval metrics (`Precision@5`, `Recall@5`, and `MRR`) in both the default-parameter and approximately size-matched experiments, while also running faster during chunking. However, these results are **corpus- and workload-specific** and do **not** establish universal superiority of `recursive_character` over `token` chunking. Production defaults (`CHUNKING_STRATEGY=token`, `800/120`) remain unchanged.

## 7. Limitations

- **Single corpus:** Only one `59`-page English technical PDF (`NIST SP 800-207`) was evaluated; `.docx`, `.txt`, multi-document corpora, scanned/OCR PDFs, and non-technical domains are not yet represented.
- **Small query set:** `28` manually annotated questions (`39` evidence spans) provide directional signal but have limited statistical power.
- **Single embedding model:** Only `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim, max sequence length `256` tokens) was tested; longer-context embedding models may interact differently with `800`-token chunks.
- **Retrieval only:** The framework evaluates retrieval quality only and does not measure downstream Gemini answer quality, synthesis across chunks, or citation accuracy.
- **Approximate size matching:** Experiment 2 approximately matched average token count (`135.93` vs. `124.09`), not exact chunk counts (`286` vs. `205`) or character-length distributions.
- **Generalizability:** Results may vary on other document layouts, languages, chunking parameters, and query distributions.

## 8. Reproducibility Commands

Run from `D:\doc` inside the Linux Docker backend container (`docqa-backend`, where `backend/evaluation_results` is bind-mounted):

```powershell
# Experiment 1 — Default configurations (token 800/120 vs recursive_character 1000/150)
docker compose exec backend python -m app.evaluation.cli run `
  --dataset evaluation_datasets/corpus_v1/manifest.json `
  --output evaluation_results/corpus_v1 `
  --strategy both `
  --top-k 5 `
  --min-similarity 0.2 `
  --warmup 2 `
  --repetitions 5

# Experiment 2 — Controlled approximate granularity matching (token 160/24 vs recursive_character 1000/150)
docker compose exec backend python -m app.evaluation.cli run `
  --dataset evaluation_datasets/corpus_v1/manifest.json `
  --output evaluation_results/corpus_v1_controlled `
  --strategy both `
  --token-chunk-size 160 `
  --token-chunk-overlap 24 `
  --recursive-chunk-size 1000 `
  --recursive-chunk-overlap 150 `
  --top-k 5 `
  --min-similarity 0.2 `
  --warmup 2 `
  --repetitions 5
```

Each run writes four gitignored report artifacts to its output directory: `summary.json`, `per_query_results.csv`, `chunk_statistics.csv`, and `comparison_report.md`.
