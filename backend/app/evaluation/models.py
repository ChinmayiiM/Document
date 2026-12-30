"""Data models for reproducible, offline chunking-strategy evaluation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

StrategyChoice = Literal["token", "recursive_character"]
CLIStrategyChoice = Literal["token", "recursive_character", "both"]


class EvaluationUnitSpec(BaseModel):
    """Inline extracted source unit inside a self-contained evaluation manifest."""

    model_config = ConfigDict(extra="forbid")

    unit_index: int = Field(..., ge=1)
    source_page_number: int | None = Field(default=None, ge=1)
    source_locator: str = Field(..., min_length=1)
    section_title: str | None = None
    extraction_method: str = "inline"
    text: str


class EvaluationDocumentSpec(BaseModel):
    """Source document entry in an evaluation corpus manifest."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)
    file_extension: Literal[".pdf", ".docx", ".txt"]
    title: str | None = None
    path: str | None = None
    units: list[EvaluationUnitSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_source_and_page_rules(self) -> "EvaluationDocumentSpec":
        if not self.path and not self.units:
            raise ValueError(f"Document '{self.doc_id}' must provide either 'path' or 'units'.")
        if self.file_extension in (".docx", ".txt"):
            for unit in self.units:
                if unit.source_page_number is not None:
                    raise ValueError(
                        f"Document '{self.doc_id}' ({self.file_extension}) must not fabricate "
                        "source_page_number values."
                    )
        return self


class EvaluationEvidenceSpan(BaseModel):
    """Stable, chunk-ID-independent ground-truth evidence reference."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    source_locator: str | None = None
    section_title: str | None = None
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, gt=0)
    text: str | None = None

    @model_validator(mode="after")
    def _validate_span(self) -> "EvaluationEvidenceSpan":
        has_offsets = self.char_start is not None or self.char_end is not None
        if has_offsets:
            if self.char_start is None or self.char_end is None:
                raise ValueError(
                    f"Evidence span '{self.evidence_id}' must provide both char_start and char_end."
                )
            if self.char_end <= self.char_start:
                raise ValueError(
                    f"Evidence span '{self.evidence_id}' requires char_end > char_start."
                )
        if not (self.text and self.text.strip()) and not has_offsets:
            raise ValueError(
                f"Evidence span '{self.evidence_id}' must provide non-empty 'text' "
                "or valid character offsets."
            )
        return self


class EvaluationQuestion(BaseModel):
    """Evaluation query paired with one or more annotated evidence spans."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    evidence_spans: list[EvaluationEvidenceSpan] = Field(..., min_length=1)
    category: str | None = None
    notes: str | None = None


class EvaluationDataset(BaseModel):
    """Versioned corpus manifest and annotated ground-truth question set."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(..., min_length=1)
    dataset_version: str = Field(..., min_length=1)
    description: str = ""
    is_sample_dataset: bool = False
    documents: list[EvaluationDocumentSpec] = Field(..., min_length=1)
    questions: list[EvaluationQuestion] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_integrity(self) -> "EvaluationDataset":
        doc_by_id: dict[str, EvaluationDocumentSpec] = {}
        for doc in self.documents:
            if doc.doc_id in doc_by_id:
                raise ValueError(f"Duplicate doc_id '{doc.doc_id}' in evaluation dataset.")
            doc_by_id[doc.doc_id] = doc

        seen_qids: set[str] = set()
        for q in self.questions:
            if q.question_id in seen_qids:
                raise ValueError(f"Duplicate question_id '{q.question_id}' in evaluation dataset.")
            seen_qids.add(q.question_id)

            seen_eids: set[str] = set()
            for span in q.evidence_spans:
                if span.evidence_id in seen_eids:
                    raise ValueError(
                        f"Duplicate evidence_id '{span.evidence_id}' in question '{q.question_id}'."
                    )
                seen_eids.add(span.evidence_id)
                doc = doc_by_id.get(span.doc_id)
                if doc is None:
                    raise ValueError(
                        f"Evidence span '{span.evidence_id}' references unknown doc_id "
                        f"'{span.doc_id}'."
                    )
                if doc.file_extension in (".docx", ".txt") and span.page_number is not None:
                    raise ValueError(
                        f"Evidence span '{span.evidence_id}' must not specify page_number "
                        f"for {doc.file_extension} document '{doc.doc_id}'."
                    )
        return self


class EvaluationConfig(BaseModel):
    """Explicit reproducibility configuration recorded with each strategy run."""

    dataset_name: str
    dataset_version: str
    is_sample_dataset: bool
    strategy_name: StrategyChoice
    chunking_params: dict[str, object]
    embedding_model: str
    embedding_dimension: int
    top_k: int
    min_similarity: float
    warmup_runs: int
    repetitions: int
    overlap_threshold: float
    python_version: str
    platform: str
    timestamp_utc: str


class RetrievedCandidate(BaseModel):
    """Single ranked candidate chunk retrieved during evaluation."""

    rank: int
    chunk_id: str
    doc_id: str
    chunk_index: int
    similarity: float
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    char_start: int | None
    char_end: int | None
    matched_evidence_ids: list[str] = Field(default_factory=list)
    is_relevant: bool = False


class PerQueryEvaluation(BaseModel):
    """Retrieval metrics and latency measurements for a single evaluation question."""

    question_id: str
    query: str
    category: str | None = None
    top_k: int
    retrieved_count: int
    relevant_retrieved_count: int
    total_evidence_spans: int
    unique_evidence_retrieved: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    latency_ms_runs: list[float]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    candidates: list[RetrievedCandidate] = Field(default_factory=list)


class ChunkStatistics(BaseModel):
    """Chunk size, overlap, and source-locator statistics with explicit units."""

    strategy_name: StrategyChoice
    total_chunks: int
    length_unit: str = "characters"
    size_unit: str = "tokens"
    avg_chunk_chars: float
    median_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int
    avg_chunk_tokens: float
    median_chunk_tokens: float
    min_chunk_tokens: int
    max_chunk_tokens: int
    total_source_chars: int
    total_chunk_chars: int
    chunks_per_document: dict[str, int]
    overlap_pair_count: int
    avg_overlap_chars: float
    overlap_ratio_mean: float
    valid_locator_count: int
    missing_or_invalid_locator_count: int
    valid_locator_pct: float
    locator_limitations: list[str] = Field(default_factory=list)


class StrategyEvaluationResult(BaseModel):
    """Complete evaluation outcome for one chunking strategy."""

    config: EvaluationConfig
    chunk_statistics: ChunkStatistics
    ingestion_time_ms: float
    embedding_time_ms: float
    query_embedding_time_ms: float
    precision_at_k_mean: float
    recall_at_k_mean: float
    mrr: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    per_query_results: list[PerQueryEvaluation]


class EvaluationComparisonReport(BaseModel):
    """Top-level report bundling evaluated strategies for reproducible comparison."""

    dataset_name: str
    dataset_version: str
    dataset_description: str
    is_sample_dataset: bool
    generated_at_utc: str
    precision_denominator_note: str = (
        "Precision@K uses K as the fixed denominator even when fewer than K chunks are returned."
    )
    results: dict[str, StrategyEvaluationResult]
