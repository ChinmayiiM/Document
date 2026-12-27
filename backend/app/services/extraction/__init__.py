"""Modular document text extraction package."""

from app.services.extraction.base import (
    BaseExtractor,
    ExtractedUnit,
    ExtractionResult,
    clean_extracted_text,
)
from app.services.extraction.docx_extractor import DocxExtractor
from app.services.extraction.extraction_factory import ExtractionFactory
from app.services.extraction.pdf_extractor import PdfExtractor
from app.services.extraction.txt_extractor import TxtExtractor

__all__ = [
    "BaseExtractor",
    "DocxExtractor",
    "ExtractedUnit",
    "ExtractionFactory",
    "ExtractionResult",
    "PdfExtractor",
    "TxtExtractor",
    "clean_extracted_text",
]
