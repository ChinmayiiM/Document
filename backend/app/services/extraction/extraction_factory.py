"""Factory mapping supported file extensions to dedicated extractors."""

from app.core.config import Settings
from app.core.exceptions import UnsupportedMediaTypeError
from app.services.extraction.base import BaseExtractor
from app.services.extraction.docx_extractor import DocxExtractor
from app.services.extraction.pdf_extractor import PdfExtractor
from app.services.extraction.txt_extractor import TxtExtractor


class ExtractionFactory:
    """Resolve the appropriate extractor implementation for a file extension."""

    def __init__(self, settings: Settings) -> None:
        self._extractors: dict[str, BaseExtractor] = {}
        self.register(
            PdfExtractor(
                max_pages=settings.effective_max_extraction_pages,
                max_chars=settings.max_extracted_chars_per_document,
                scanned_page_min_chars=settings.scanned_page_min_chars,
            )
        )
        self.register(
            DocxExtractor(
                max_chars=settings.max_extracted_chars_per_document,
                max_uncompressed_bytes=settings.max_docx_uncompressed_size_mb * 1024 * 1024,
            )
        )
        self.register(
            TxtExtractor(
                max_chars=settings.max_extracted_chars_per_document,
            )
        )

    def register(self, extractor: BaseExtractor) -> None:
        """Register an extractor for all of its supported extensions."""
        for ext in extractor.supported_extensions:
            normalized = ext.strip().lower()
            if not normalized.startswith("."):
                normalized = f".{normalized}"
            self._extractors[normalized] = extractor

    def get_extractor(self, file_extension: str) -> BaseExtractor:
        """Return the extractor registered for `file_extension`."""
        normalized = file_extension.strip().lower()
        if not normalized.startswith("."):
            normalized = f".{normalized}"
        extractor = self._extractors.get(normalized)
        if extractor is None:
            raise UnsupportedMediaTypeError(
                f"No extractor is configured for file extension '{normalized}'."
            )
        return extractor
