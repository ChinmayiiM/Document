"""Grounded answer-generation orchestration reusing Phase 4 retrieval and Google Gemini."""

import logging
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import RequestValidationException
from app.services.generation.base import BaseLLMProvider, LLMGenerationRequest
from app.services.generation.citation_validator import (
    CitationValidator,
    RejectedCitation,
    ValidatedCitation,
)
from app.services.generation.context_assembler import ContextAssembler
from app.services.generation.prompt_builder import build_grounded_prompts
from app.services.generation.provider_factory import get_llm_provider
from app.services.retrieval.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

AnswerStatus = Literal["answered", "insufficient_evidence"]

_NO_RETRIEVAL_RESULTS_ANSWER = (
    "I could not find any relevant passages in the indexed documents to answer your question."
)
_NO_RETRIEVAL_RESULTS_REASON = (
    "No indexed document passages matched the query above the minimum similarity threshold."
)
_UNVERIFIED_CITATIONS_ANSWER = (
    "I cannot provide a verified answer because the generated response could not be "
    "grounded in valid citations from the retrieved document passages."
)


@dataclass(slots=True)
class RetrievalSummary:
    """Metadata summarizing the retrieval and context-assembly stage."""

    top_k: int
    min_similarity: float
    retrieved_chunks_count: int
    context_chunks_count: int
    context_chars: int
    truncated_chunks_count: int
    embedding_model: str


@dataclass(slots=True)
class ProviderSummary:
    """Sanitized metadata describing the LLM generation provider invocation."""

    provider: str
    model: str
    llm_called: bool
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


@dataclass(slots=True)
class AnswerResult:
    """Complete grounded answer result returned by AnswerGenerationService."""

    question: str
    answer: str
    status: AnswerStatus
    citations: list[ValidatedCitation] = field(default_factory=list)
    rejected_citations: list[RejectedCitation] = field(default_factory=list)
    insufficient_evidence_reason: str | None = None
    retrieval: RetrievalSummary | None = None
    provider: ProviderSummary | None = None


class AnswerGenerationService:
    """Retrieve evidence, assemble bounded context, invoke Gemini, and validate citations."""

    def __init__(
        self,
        settings: Settings,
        *,
        retrieval_service: RetrievalService | None = None,
        llm_provider: BaseLLMProvider | None = None,
        context_assembler: ContextAssembler | None = None,
        citation_validator: CitationValidator | None = None,
    ) -> None:
        self.settings = settings
        self.retrieval_service = retrieval_service or RetrievalService(settings=settings)
        self.llm_provider = llm_provider or get_llm_provider(settings)
        self.context_assembler = context_assembler or ContextAssembler(
            max_context_chars=settings.answer_max_context_chars,
            max_context_chunks=settings.answer_max_context_chunks,
        )
        self.citation_validator = citation_validator or CitationValidator()

    def _normalize_question(self, raw_question: str) -> str:
        if not isinstance(raw_question, str):
            raise RequestValidationException("Question must be a string.")
        cleaned = raw_question.strip()
        if not cleaned:
            raise RequestValidationException("Question cannot be empty.")
        if len(cleaned) > self.settings.answer_max_question_length:
            raise RequestValidationException(
                f"Question exceeds the maximum length of "
                f"{self.settings.answer_max_question_length} characters."
            )
        return cleaned

    def generate_answer(
        self,
        db: Session,
        *,
        question: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
        conversation_history: str | None = None,
    ) -> AnswerResult:
        """Execute grounded retrieval -> context assembly -> Gemini -> citation validation."""
        started = time.perf_counter()
        cleaned_question = self._normalize_question(question)

        # 1. Reuse Phase 4 semantic retrieval.
        retrieval_result = self.retrieval_service.search(
            db=db,
            query=cleaned_question,
            top_k=top_k,
            min_similarity=min_similarity,
            document_ids=document_ids,
            include_neighbors=False,
        )

        # 2. Short-circuit if retrieval returned no relevant passages (do not call the LLM).
        if not retrieval_result.results:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Answer short-circuited due to empty retrieval "
                "(question_len=%d, top_k=%d, min_sim=%.3f, elapsed_ms=%.1f).",
                len(cleaned_question),
                retrieval_result.top_k,
                retrieval_result.min_similarity,
                elapsed_ms,
            )
            return AnswerResult(
                question=cleaned_question,
                answer=_NO_RETRIEVAL_RESULTS_ANSWER,
                status="insufficient_evidence",
                citations=[],
                rejected_citations=[],
                insufficient_evidence_reason=_NO_RETRIEVAL_RESULTS_REASON,
                retrieval=RetrievalSummary(
                    top_k=retrieval_result.top_k,
                    min_similarity=retrieval_result.min_similarity,
                    retrieved_chunks_count=0,
                    context_chunks_count=0,
                    context_chars=0,
                    truncated_chunks_count=0,
                    embedding_model=retrieval_result.embedding_model,
                ),
                provider=ProviderSummary(
                    provider=self.llm_provider.provider_name,
                    model=self.llm_provider.model_name,
                    llm_called=False,
                ),
            )

        # 3. Assemble bounded, deduplicated, source-delimited context.
        assembled = self.context_assembler.assemble(retrieval_result.results)

        # 4. Build strict grounded prompt and invoke Gemini provider.
        system_prompt, user_prompt = build_grounded_prompts(
            question=cleaned_question,
            assembled_context=assembled,
            conversation_history=conversation_history,
        )
        llm_response = self.llm_provider.generate(
            LLMGenerationRequest(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=self.settings.gemini_temperature,
                max_tokens=self.settings.gemini_max_tokens,
                expect_json=True,
            )
        )

        # 5. Parse and validate every generated citation against retrieved database records.
        validated = self.citation_validator.validate(
            raw_text=llm_response.raw_text,
            assembled_context=assembled,
        )

        status: AnswerStatus = (
            "answered" if validated.sufficient_evidence else "insufficient_evidence"
        )
        final_answer = validated.answer
        if (
            status == "insufficient_evidence"
            and not validated.validated_citations
            and validated.rejected_citations
        ):
            # Do not present unverified claims backed only by rejected citations as facts.
            final_answer = _UNVERIFIED_CITATIONS_ANSWER

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        rejected_categories = dict(
            Counter(item.failure_category for item in validated.rejected_citations)
        )
        logger.info(
            "Grounded answer completed (status=%s, retrieved=%d, context=%d, "
            "valid_citations=%d, rejected_citations=%d, rejected_categories=%s, "
            "question_len=%d, elapsed_ms=%.1f).",
            status,
            retrieval_result.total_results,
            len(assembled.sources),
            len(validated.validated_citations),
            len(validated.rejected_citations),
            rejected_categories,
            len(cleaned_question),
            elapsed_ms,
        )

        return AnswerResult(
            question=cleaned_question,
            answer=final_answer,
            status=status,
            citations=validated.validated_citations,
            rejected_citations=validated.rejected_citations,
            insufficient_evidence_reason=validated.insufficient_evidence_reason,
            retrieval=RetrievalSummary(
                top_k=retrieval_result.top_k,
                min_similarity=retrieval_result.min_similarity,
                retrieved_chunks_count=retrieval_result.total_results,
                context_chunks_count=len(assembled.sources),
                context_chars=assembled.total_chars,
                truncated_chunks_count=assembled.truncated_chunks_count,
                embedding_model=retrieval_result.embedding_model,
            ),
            provider=ProviderSummary(
                provider=llm_response.provider_name,
                model=llm_response.model_name,
                llm_called=True,
                prompt_tokens=llm_response.prompt_tokens,
                completion_tokens=llm_response.completion_tokens,
                latency_ms=llm_response.latency_ms,
            ),
        )
