"""Load and validate versioned evaluation corpus manifests and ground truth."""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from app.core.config import Settings
from app.evaluation.models import EvaluationDataset, EvaluationDocumentSpec
from app.services.chunking.base import ChunkSourceUnit
from app.services.extraction.extraction_factory import ExtractionFactory


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation dataset manifest cannot be loaded or fails validation."""


@dataclass(slots=True)
class LoadedEvaluationCorpus:
    """Validated dataset paired with normalized ChunkSourceUnit inputs."""

    dataset: EvaluationDataset
    units: list[ChunkSourceUnit]
    doc_uuid_by_logical_id: dict[str, uuid.UUID]
    logical_id_by_doc_uuid: dict[str, str]
    total_source_chars: int


def _stable_doc_uuid(dataset_name: str, dataset_version: str, doc_id: str) -> uuid.UUID:
    """Derive a deterministic UUID for an evaluation document without mutating production IDs."""
    return uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"docqa-eval://{dataset_name}/{dataset_version}/{doc_id}",
    )


def _load_document_units(
    doc: EvaluationDocumentSpec,
    *,
    doc_uuid: uuid.UUID,
    manifest_dir: Path,
    extraction_factory: ExtractionFactory | None,
) -> list[ChunkSourceUnit]:
    """Load source units from inline manifest entries or extract from a referenced file."""
    if doc.units:
        return [
            ChunkSourceUnit(
                document_id=doc_uuid,
                page_id=uuid.uuid5(doc_uuid, f"unit-{unit.unit_index}"),
                unit_index=unit.unit_index,
                source_page_number=unit.source_page_number,
                source_locator=unit.source_locator,
                section_title=unit.section_title,
                text=unit.text,
                extraction_method=unit.extraction_method,
                metadata={"eval_doc_id": doc.doc_id, "filename": doc.filename},
            )
            for unit in sorted(doc.units, key=lambda u: u.unit_index)
        ]

    assert doc.path is not None
    file_path = (manifest_dir / doc.path).resolve()
    if not file_path.is_file():
        raise EvaluationDatasetError(
            f"Document '{doc.doc_id}' file not found: '{file_path}'."
        )

    factory = extraction_factory or ExtractionFactory(Settings(_env_file=None))
    extractor = factory.get_extractor(doc.file_extension)
    result = extractor.extract(file_path)
    if not result.success:
        raise EvaluationDatasetError(
            f"Extraction failed for evaluation document '{doc.doc_id}': {result.error_message}"
        )

    return [
        ChunkSourceUnit(
            document_id=doc_uuid,
            page_id=uuid.uuid5(doc_uuid, f"unit-{u.unit_index}"),
            unit_index=u.unit_index,
            source_page_number=(
                u.page_number if doc.file_extension == ".pdf" else None
            ),
            source_locator=u.source_locator,
            section_title=u.section_title,
            text=u.cleaned_text if u.cleaned_text is not None else u.raw_text,
            extraction_method=u.extraction_method,
            metadata={"eval_doc_id": doc.doc_id, "filename": doc.filename},
        )
        for u in sorted(result.units, key=lambda item: item.unit_index)
    ]


def load_evaluation_dataset(
    dataset_path: Path,
    *,
    settings: Settings | None = None,
) -> LoadedEvaluationCorpus:
    """Load, validate, and normalize an evaluation corpus manifest from JSON."""
    resolved = dataset_path.resolve()
    if not resolved.is_file():
        raise EvaluationDatasetError(f"Evaluation dataset file not found: '{resolved}'.")

    try:
        raw_payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise EvaluationDatasetError(f"Failed to parse dataset JSON '{resolved}': {exc}") from exc

    try:
        dataset = EvaluationDataset.model_validate(raw_payload)
    except ValidationError as exc:
        raise EvaluationDatasetError(f"Invalid evaluation dataset '{resolved}': {exc}") from exc

    extraction_factory = ExtractionFactory(settings) if settings is not None else None
    manifest_dir = resolved.parent
    all_units: list[ChunkSourceUnit] = []
    doc_uuid_by_logical_id: dict[str, uuid.UUID] = {}
    logical_id_by_doc_uuid: dict[str, str] = {}

    for doc in dataset.documents:
        doc_uuid = _stable_doc_uuid(dataset.dataset_name, dataset.dataset_version, doc.doc_id)
        doc_uuid_by_logical_id[doc.doc_id] = doc_uuid
        logical_id_by_doc_uuid[str(doc_uuid)] = doc.doc_id
        doc_units = _load_document_units(
            doc,
            doc_uuid=doc_uuid,
            manifest_dir=manifest_dir,
            extraction_factory=extraction_factory,
        )
        all_units.extend(doc_units)

    total_source_chars = sum(len(u.text.strip()) for u in all_units if u.text.strip())
    return LoadedEvaluationCorpus(
        dataset=dataset,
        units=all_units,
        doc_uuid_by_logical_id=doc_uuid_by_logical_id,
        logical_id_by_doc_uuid=logical_id_by_doc_uuid,
        total_source_chars=total_source_chars,
    )
