"""Validation tests for the Phase 11 NIST SP 800-207 evaluation corpus."""

import hashlib
import json
from pathlib import Path

from app.core.config import Settings
from app.evaluation.dataset_loader import load_evaluation_dataset
from app.evaluation.models import EvaluationDataset

CORPUS_DIR = Path(__file__).resolve().parents[2] / "evaluation_datasets" / "corpus_v1"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
CHECKSUM_PATH = CORPUS_DIR / "checksums.sha256"


def test_corpus_manifest_validates_and_is_not_sample() -> None:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset = EvaluationDataset.model_validate(raw)

    assert dataset.is_sample_dataset is False
    assert dataset.dataset_name == "nist_sp_800_207_corpus_v1"
    assert len(dataset.documents) == 1
    assert len(dataset.questions) >= 25
    assert len(dataset.questions) == len({q.question_id for q in dataset.questions})

    total_spans = sum(len(q.evidence_spans) for q in dataset.questions)
    assert total_spans >= 30
    multi_span_count = sum(1 for q in dataset.questions if len(q.evidence_spans) > 1)
    assert multi_span_count >= 5


def test_corpus_document_exists_and_matches_sha256() -> None:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset = EvaluationDataset.model_validate(raw)
    doc = dataset.documents[0]

    assert doc.path is not None
    assert not Path(doc.path).is_absolute()
    doc_path = (CORPUS_DIR / doc.path).resolve()
    assert doc_path.is_file()

    expected_lines = [
        line.strip()
        for line in CHECKSUM_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert expected_lines
    expected_sha256 = expected_lines[0].split()[0].lower()
    actual_sha256 = hashlib.sha256(doc_path.read_bytes()).hexdigest().lower()
    assert actual_sha256 == expected_sha256


def test_corpus_evidence_spans_match_extracted_pdf_verbatim() -> None:
    corpus = load_evaluation_dataset(MANIFEST_PATH, settings=Settings(_env_file=None))
    assert len(corpus.units) == 59

    units_by_page = {
        u.source_page_number: u.text
        for u in corpus.units
        if u.source_page_number is not None
    }
    assert len(units_by_page) == 59

    for q in corpus.dataset.questions:
        for span in q.evidence_spans:
            assert span.page_number is not None
            assert 1 <= span.page_number <= 59
            assert span.source_locator == f"page:{span.page_number}"
            assert span.char_start is not None and span.char_end is not None
            assert span.text is not None

            page_text = units_by_page[span.page_number]
            assert 0 <= span.char_start < span.char_end <= len(page_text)
            assert page_text[span.char_start : span.char_end] == span.text
