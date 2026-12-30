# Evaluation Corpus v1 — NIST SP 800-207

Representative, public-domain document corpus and manually verified ground-truth question set for reproducible offline chunking-strategy evaluation (Phase 11).

## Source Document

- **Title:** *Zero Trust Architecture* (NIST Special Publication 800-207)
- **Authors:** Scott Rose, Oliver Borchert (NIST), Stu Mitchell (Stu2Labs), Sean Connelly (CISA, DHS)
- **Publisher:** National Institute of Standards and Technology (NIST), U.S. Department of Commerce
- **Publication Date:** August 2020 (`CODEN: NSPUE2`)
- **Official Landing Page / DOI:** `https://doi.org/10.6028/NIST.SP.800-207`
- **Direct PDF URL:** `https://nvlpubs.nist.gov/nistpubs/specialpublications/NIST.SP.800-207.pdf`
- **Retrieval Date:** `2026-12-30`
- **File:** `documents/NIST.SP.800-207.pdf` (`966,908` bytes, `59` PDF pages; numbered substantive pages `1`–`50` correspond to PDF pages `10`–`59`)

## License & Attribution

Verbatim notice from PDF page 3:

> "This publication may be used by nongovernmental organizations on a voluntary basis and is not subject to copyright in the United States. Attribution would, however, be appreciated by NIST."

Statutory basis: 17 U.S.C. § 105 (works of the United States Government).

## Integrity Checksum

See `checksums.sha256`:

```
0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d  documents/NIST.SP.800-207.pdf
```

## Dataset Summary (`manifest.json`)

- **Dataset Name:** `nist_sp_800_207_corpus_v1`
- **Version:** `1.0.0`
- **Questions:** `28` (`10` multi-span questions including cross-page evidence)
- **Evidence Spans:** `39` exact verbatim spans spanning `22` distinct PDF pages (`13`–`57`)
- **Categories:** `definition`, `direct_fact`, `comparison`, `procedure`, `multi_part`
- **Locator Scheme:** 1-indexed PDF page numbers (`page_number` and `source_locator: "page:N"`) with exact character offsets (`char_start`, `char_end`) verified against the backend's `ExtractionFactory` (`pymupdf`) output.

## Running the Evaluation

From `D:\doc\backend`:

```powershell
.venv\Scripts\python.exe -m app.evaluation.cli run `
  --dataset evaluation_datasets/corpus_v1/manifest.json `
  --output evaluation_results/corpus_v1 `
  --strategy both `
  --top-k 5 `
  --min-similarity 0.2 `
  --warmup 2 `
  --repetitions 5
```

Generated reports are written to `backend/evaluation_results/corpus_v1/` (gitignored). See `docs/EVALUATION_CORPUS.md` for full documentation, methodology, and observed results.
