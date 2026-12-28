"""Strict application-side parser and validator for model-generated citations."""

import json
import logging
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.core.exceptions import LLMGenerationError
from app.services.generation.context_assembler import AssembledContext, AssembledSource

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_INLINE_SOURCE_MARKER_RE = re.compile(r"\[(S\d+)\]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_SPACE_RE = re.compile(r" {2,}")


@dataclass(slots=True)
class ValidatedCitation:
    """Authoritative citation verified against a retrieved database chunk."""

    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    source_page_number: int | None
    source_locator: str | None
    section_title: str | None
    char_start: int | None
    char_end: int | None
    similarity: float
    excerpt: str | None = None


@dataclass(slots=True)
class RejectedCitation:
    """Unsupported or invalid model citation rejected during application-side validation."""

    reason: str
    raw_source_id: str | None = None
    raw_document_id: str | None = None
    raw_chunk_id: str | None = None
    raw_source_page_number: Any = None
    raw_source_locator: str | None = None
    failure_category: str = "validation_failed"


@dataclass(slots=True)
class ValidatedModelOutput:
    """Validated structured output produced from raw LLM JSON."""

    answer: str
    sufficient_evidence: bool
    insufficient_evidence_reason: str | None
    validated_citations: list[ValidatedCitation] = field(default_factory=list)
    rejected_citations: list[RejectedCitation] = field(default_factory=list)


def _normalize_ws(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip()


def _strip_unverified_inline_markers(answer: str, valid_source_ids: set[str]) -> str:
    """Remove any inline [S#] marker not backed by a validated citation."""

    def _replace(match: re.Match[str]) -> str:
        source_id = match.group(1)
        return match.group(0) if source_id in valid_source_ids else ""

    cleaned = _INLINE_SOURCE_MARKER_RE.sub(_replace, answer)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def _parse_uuid(value: Any) -> uuid.UUID | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return uuid.UUID(value.strip())
    except ValueError:
        return None


def parse_model_json(raw_text: str) -> dict[str, Any]:
    """Parse raw model output into a JSON object, rejecting malformed or empty payloads."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMGenerationError("Language model returned an empty response.")

    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except ValueError as exc:
        raise LLMGenerationError(
            "Language model returned malformed JSON output."
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMGenerationError("Language model output must be a JSON object.")

    return parsed


class CitationValidator:
    """Validate every generated citation against exact retrieved database chunk records."""

    def _validate_single_citation(
        self,
        raw_item: Any,
        *,
        by_chunk_id: dict[uuid.UUID, AssembledSource],
        by_source_id: dict[str, AssembledSource],
    ) -> tuple[ValidatedCitation | None, RejectedCitation | None]:
        if not isinstance(raw_item, dict):
            return None, RejectedCitation(
                reason="Citation entry is not a JSON object.",
                failure_category="malformed_entry",
            )

        raw_source_id = (
            raw_item.get("source_id").strip()
            if isinstance(raw_item.get("source_id"), str) and raw_item.get("source_id").strip()
            else None
        )
        raw_doc_id_str = (
            raw_item.get("document_id").strip()
            if isinstance(raw_item.get("document_id"), str)
            else None
        )
        raw_chunk_id_str = (
            raw_item.get("chunk_id").strip()
            if isinstance(raw_item.get("chunk_id"), str)
            else None
        )
        raw_page = raw_item.get("source_page_number")
        raw_locator = (
            raw_item.get("source_locator").strip()
            if isinstance(raw_item.get("source_locator"), str)
            and raw_item.get("source_locator").strip()
            else None
        )
        raw_excerpt = (
            raw_item.get("excerpt").strip()
            if isinstance(raw_item.get("excerpt"), str) and raw_item.get("excerpt").strip()
            else None
        )

        def _reject(reason: str, category: str) -> tuple[None, RejectedCitation]:
            return None, RejectedCitation(
                reason=reason,
                raw_source_id=raw_source_id,
                raw_document_id=raw_doc_id_str,
                raw_chunk_id=raw_chunk_id_str,
                raw_source_page_number=raw_page,
                raw_source_locator=raw_locator,
                failure_category=category,
            )

        if raw_source_id is None:
            return _reject(
                "Missing required source_id matching a retrieved source block.",
                "missing_source_id",
            )

        matched_by_sid = by_source_id.get(raw_source_id)
        if matched_by_sid is None:
            return _reject(
                "source_id is not present in the retrieved context.",
                "unknown_source_id",
            )

        if raw_chunk_id_str is None or not raw_chunk_id_str:
            return _reject("Missing required chunk_id UUID.", "missing_chunk_id")

        parsed_chunk_id = _parse_uuid(raw_chunk_id_str)
        if parsed_chunk_id is None:
            return _reject("Invalid chunk_id UUID format.", "invalid_chunk_id")

        stored = by_chunk_id.get(parsed_chunk_id)
        if stored is None:
            return _reject(
                "chunk_id is not present in the retrieved context.",
                "unknown_chunk_id",
            )

        if matched_by_sid.chunk_id != stored.chunk_id:
            return _reject(
                "source_id does not match the cited chunk_id.",
                "source_id_mismatch",
            )

        if raw_doc_id_str is None or not raw_doc_id_str:
            return _reject("Missing required document_id UUID.", "missing_document_id")

        parsed_doc_id = _parse_uuid(raw_doc_id_str)
        if parsed_doc_id is None:
            return _reject("Invalid document_id UUID format.", "invalid_document_id")

        if parsed_doc_id != stored.document_id:
            return _reject(
                "document_id does not match the retrieved chunk's document_id.",
                "document_id_mismatch",
            )

        # Enforce required PDF source_page_number and reject fabricated DOCX/TXT page numbers.
        if stored.source_page_number is not None:
            if raw_page is None:
                return _reject(
                    "Missing required source_page_number for paginated PDF source.",
                    "missing_page_number",
                )
            if isinstance(raw_page, bool) or not isinstance(raw_page, int):
                return _reject(
                    "source_page_number must be an integer or null.",
                    "invalid_page_number",
                )
            if raw_page != stored.source_page_number:
                return _reject(
                    "source_page_number does not match stored PDF page number.",
                    "page_number_mismatch",
                )
        elif raw_page is not None:
            if isinstance(raw_page, bool) or not isinstance(raw_page, int):
                return _reject(
                    "source_page_number must be an integer or null.",
                    "invalid_page_number",
                )
            return _reject(
                "Fabricated source_page_number for non-paginated document (DOCX/TXT).",
                "fabricated_page_number",
            )

        # Enforce required source_locator when present on stored chunk metadata.
        if stored.source_locator is not None:
            if raw_locator is None:
                return _reject(
                    "Missing required source_locator matching stored chunk metadata.",
                    "missing_locator",
                )
            if raw_locator != stored.source_locator:
                return _reject(
                    "source_locator does not match stored chunk metadata.",
                    "locator_mismatch",
                )
        elif raw_locator is not None:
            return _reject(
                "Fabricated source_locator not present on stored chunk.",
                "fabricated_locator",
            )

        # Validate excerpt presence inside the cited passage when supplied.
        if raw_excerpt is not None:
            norm_excerpt = _normalize_ws(raw_excerpt)
            norm_passage = _normalize_ws(stored.text)
            if norm_excerpt not in norm_passage:
                return _reject(
                    "Cited excerpt is not present in the retrieved chunk text.",
                    "excerpt_mismatch",
                )

        return (
            ValidatedCitation(
                source_id=stored.source_id,
                chunk_id=stored.chunk_id,
                document_id=stored.document_id,
                filename=stored.filename,
                chunk_index=stored.chunk_index,
                source_page_number=stored.source_page_number,
                source_locator=stored.source_locator,
                section_title=stored.section_title,
                char_start=stored.char_start,
                char_end=stored.char_end,
                similarity=stored.similarity,
                excerpt=raw_excerpt,
            ),
            None,
        )

    def validate(
        self,
        *,
        raw_text: str,
        assembled_context: AssembledContext,
    ) -> ValidatedModelOutput:
        """Parse model JSON and verify every citation against retrieved context records."""
        parsed = parse_model_json(raw_text)

        raw_answer = parsed.get("answer")
        if not isinstance(raw_answer, str) or not raw_answer.strip():
            raise LLMGenerationError("Language model returned an empty answer field.")
        answer = raw_answer.strip()

        raw_sufficient = parsed.get("sufficient_evidence", True)
        if not isinstance(raw_sufficient, bool):
            raise LLMGenerationError(
                "Language model returned an invalid sufficient_evidence flag."
            )
        sufficient_evidence = raw_sufficient

        raw_reason = parsed.get("insufficient_evidence_reason")
        insufficient_reason = (
            raw_reason.strip()
            if isinstance(raw_reason, str) and raw_reason.strip()
            else None
        )

        raw_citations = parsed.get("citations", [])
        if raw_citations is None:
            raw_citations = []
        if not isinstance(raw_citations, list):
            raise LLMGenerationError("Language model returned a non-list citations field.")

        by_chunk_id = assembled_context.by_chunk_id()
        by_source_id = assembled_context.by_source_id()

        validated: list[ValidatedCitation] = []
        rejected: list[RejectedCitation] = []
        seen_valid_chunks: set[uuid.UUID] = set()
        duplicate_count = 0

        for item in raw_citations:
            valid_item, rejected_item = self._validate_single_citation(
                item,
                by_chunk_id=by_chunk_id,
                by_source_id=by_source_id,
            )
            if rejected_item is not None:
                rejected.append(rejected_item)
                logger.warning(
                    "Rejected citation during validation (source_id=%s, category=%s).",
                    rejected_item.raw_source_id or "none",
                    rejected_item.failure_category,
                )
                continue
            if valid_item is not None:
                if valid_item.chunk_id in seen_valid_chunks:
                    duplicate_count += 1
                    logger.debug(
                        "Deduplicated repeated valid citation (source_id=%s).",
                        valid_item.source_id,
                    )
                    continue
                seen_valid_chunks.add(valid_item.chunk_id)
                validated.append(valid_item)

        # Never present an answer with zero verified citations as a fully supported answer.
        if sufficient_evidence and not validated:
            sufficient_evidence = False
            if rejected:
                insufficient_reason = (
                    "Model citations failed verification against retrieved source records."
                )
            else:
                insufficient_reason = (
                    "Model did not provide any verifiable citations from the retrieved passages."
                )

        if not sufficient_evidence:
            # Clear citations on abstention so ungrounded answers never carry verified citations.
            validated = []
            if not insufficient_reason:
                insufficient_reason = (
                    "The retrieved document passages do not contain sufficient evidence "
                    "to answer this question."
                )

        # Strip any inline [S#] marker from the final answer that is not in validated citations.
        valid_source_ids = {item.source_id for item in validated}
        sanitized_answer = _strip_unverified_inline_markers(answer, valid_source_ids)

        if rejected or duplicate_count:
            category_counts = dict(Counter(item.failure_category for item in rejected))
            logger.info(
                "Citation validation summary (valid=%d, rejected=%d, duplicates=%d, "
                "sufficient_evidence=%s, rejected_categories=%s).",
                len(validated),
                len(rejected),
                duplicate_count,
                sufficient_evidence,
                category_counts,
            )

        return ValidatedModelOutput(
            answer=sanitized_answer,
            sufficient_evidence=sufficient_evidence,
            insufficient_evidence_reason=insufficient_reason if not sufficient_evidence else None,
            validated_citations=validated,
            rejected_citations=rejected,
        )
