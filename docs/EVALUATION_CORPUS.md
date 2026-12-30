# Evaluation Corpus Documentation (`corpus_v1`)

Phase 11 establishes a representative, legally usable, public-domain document corpus and a manually verified ground-truth question set for reproducible offline chunking-strategy evaluation in Document Q&A with Citations.

## 1. Directory Structure

```text
backend/evaluation_datasets/corpus_v1/
├── checksums.sha256
├── manifest.json
├── README.md
└── documents/
    └── NIST.SP.800-207.pdf
```

Evaluation outputs are written to `backend/evaluation_results/` (excluded from Git via `.gitignore`):
- Experiment 1 (defaults): `backend/evaluation_results/corpus_v1/`
- Experiment 2 (controlled): `backend/evaluation_results/corpus_v1_controlled/`

## 2. Source Document & Provenance

| Attribute | Value |
| :--- | :--- |
| Title | *Zero Trust Architecture* (NIST Special Publication 800-207) |
| Authors | Scott Rose, Oliver Borchert (NIST), Stu Mitchell (Stu2Labs), Sean Connelly (CISA, DHS) |
| Publisher | National Institute of Standards and Technology (NIST), U.S. Department of Commerce |
| Publication Date | August 2020 (`CODEN: NSPUE2`) |
| Official Landing Page / DOI | `https://doi.org/10.6028/NIST.SP.800-207` |
| Direct PDF URL | `https://nvlpubs.nist.gov/nistpubs/specialpublications/NIST.SP.800-207.pdf` |
| Retrieval Date | `2026-12-30` |
| Format & Size | `.pdf`, `966,908` bytes |
| Actual PDF Pages | `59` pages (`59` extracted units, `154,234` total source characters via `pymupdf`) |
| Substantive Content Pages | Numbered pages `1`–`50` (PDF pages `10`–`59`) |
| SHA-256 Checksum | `0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d` |

## 3. License & Attribution

Verbatim notice from PDF page 3 of `NIST.SP.800-207.pdf`:

> "This publication may be used by nongovernmental organizations on a voluntary basis and is not subject to copyright in the United States. Attribution would, however, be appreciated by NIST."

Statutory basis: 17 U.S.C. § 105 (works of the United States Government).

## 4. Ground-Truth Dataset & Annotation Methodology

- **Dataset Name / Version:** `nist_sp_800_207_corpus_v1` (`1.0.0`, `is_sample_dataset: false`)
- **Total Questions:** `28` (`10` multi-span questions, including cross-page evidence spans)
- **Total Annotated Evidence Spans:** `39`
- **Distinct PDF Pages Covered:** `22` (`13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 28, 29, 30, 33, 34, 37, 39, 40, 41, 49, 57`)
- **Question Categories:**
  - `definition`: Zero Trust (ZT), ZTA, three ZTA approaches, SDP PA role, enclave-based model, application sandboxing, external TA input, control vs. data plane
  - `direct_fact`: TIC/perimeter limitations, ZT tenets 1–2 & 6, remote network hostility, PKI & SIEM data sources, micro-segmentation gateways, network requirement 2, multi-cloud routing, encrypted traffic ML analysis, NPE false positives/negatives
  - `comparison`: PE vs. PA vs. PEP, enhanced identity governance trade-off, agent/gateway vs. BYOD, resource portal benefit/limit, criteria- vs. score-based TA, singular vs. contextual TA
  - `procedure`: CDM monitoring role, reporting-only initial deployment
  - `multi_part`: ZTA decision subversion & DoS mitigations, RMF & Privacy Framework interaction, proprietary API interoperability gap & emerging standards

### Verification Rule

Every evidence span was extracted directly from the backend's `ExtractionFactory` (`pymupdf`) output and programmatically verified in `backend/tests/unit/test_corpus_v1.py` to satisfy:
- `1 <= page_number <= 59`
- `source_locator == f"page:{page_number}"`
- `0 <= char_start < char_end <= len(page_text)`
- `page_text[char_start:char_end] == span.text` (exact verbatim match, zero paraphrasing)

## 5. Completed Real Evaluation Runs

Both real evaluation runs were executed inside the Linux Docker backend container (`docqa-backend`, Python `3.12.16`, `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41`) using `sentence-transformers/all-MiniLM-L6-v2` (`top_k=5`, `min_similarity=0.2`, `warmup=2`, `repetitions=5`).

| Experiment & Strategy | Params | Chunks | P@5 | R@5 | MRR | p50 Latency (ms) | Valid Locators |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 — `token` | `800 / 120` tokens | `65` | `0.1429` | `0.6250` | `0.4625` | `5.3307` | `100.00%` |
| Exp 1 — `recursive_character` | `1000 / 150` chars | `205` | `0.2143` | `0.6845` | `0.5310` | `14.1655` | `100.00%` |
| Exp 2 — `token` | `160 / 24` tokens | `286` | `0.1786` | `0.5774` | `0.4994` | `20.9953` | `100.00%` |
| Exp 2 — `recursive_character` | `1000 / 150` chars | `205` | `0.2143` | `0.6845` | `0.5310` | `9.1004` | `100.00%` |

See `docs/CHUNKING_EVALUATION.md` for full side-by-side tables, chunk distributions, timing comparisons, per-question analysis, and exact Docker CLI commands.

## 6. Known Limitations

- Single-document `59`-page PDF corpus (`NIST.SP.800-207.pdf`): does not yet cover `.docx`, `.txt`, scanned/OCR PDFs, or multi-document retrieval disambiguation.
- Small `28`-question ground-truth set evaluated with one embedding model (`all-MiniLM-L6-v2`) and retrieval-only metrics (no LLM answer-quality or citation-accuracy evaluation).
- Ground-truth character offsets are anchored to `pymupdf` extraction output; switching PDF extractors requires re-verifying offsets.
- Experiment 2 chunk sizes are approximately matched rather than guaranteed to have identical chunk counts or character distributions.
