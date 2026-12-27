"""PDF text extraction service powered by PyMuPDF."""

from pathlib import Path

import pymupdf

from app.services.extraction.base import (
    BaseExtractor,
    ExtractedUnit,
    ExtractionResult,
    clean_extracted_text,
    sanitize_metadata_str,
)


class PdfExtractor(BaseExtractor):
    """Extract page-ordered text and metadata from PDF files using PyMuPDF."""

    extraction_method = "pymupdf"
    supported_extensions = (".pdf",)

    def __init__(
        self,
        *,
        max_pages: int = 1000,
        max_chars: int = 10_000_000,
        scanned_page_min_chars: int = 20,
    ) -> None:
        self.max_pages = max_pages
        self.max_chars = max_chars
        self.scanned_page_min_chars = scanned_page_min_chars

    def extract(self, file_path: Path) -> ExtractionResult:
        """Extract raw and cleaned text for every 1-based PDF page."""
        doc: pymupdf.Document | None = None
        try:
            doc = pymupdf.open(str(file_path))
        except (pymupdf.FileDataError, RuntimeError, ValueError, OSError):
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="Malformed or unreadable PDF document.",
            )

        try:
            if doc.is_encrypted or doc.needs_pass:
                return ExtractionResult(
                    success=False,
                    extraction_method=self.extraction_method,
                    error_message=(
                        "Encrypted or password-protected PDF documents are not supported."
                    ),
                )

            page_count = doc.page_count
            if page_count <= 0:
                return ExtractionResult(
                    success=False,
                    extraction_method=self.extraction_method,
                    error_message="PDF document contains no pages.",
                )

            if page_count > self.max_pages:
                return ExtractionResult(
                    success=False,
                    extraction_method=self.extraction_method,
                    error_message=(
                        f"PDF document exceeds the maximum allowed page limit ({self.max_pages})."
                    ),
                )

            pdf_meta = doc.metadata or {}
            title = sanitize_metadata_str(pdf_meta.get("title"), max_length=512)
            author = sanitize_metadata_str(pdf_meta.get("author"), max_length=256)

            units: list[ExtractedUnit] = []
            doc_warnings: list[str] = []
            empty_pages: list[int] = []
            ocr_required_pages: list[int] = []
            total_chars = 0

            for zero_based_idx in range(page_count):
                page_number = zero_based_idx + 1
                page = doc.load_page(zero_based_idx)
                raw_text = page.get_text("text") or ""
                cleaned_text = clean_extracted_text(raw_text)
                total_chars += len(cleaned_text)

                if total_chars > self.max_chars:
                    return ExtractionResult(
                        success=False,
                        extraction_method=self.extraction_method,
                        error_message=(
                            "Extracted text exceeds the maximum allowed character limit."
                        ),
                    )

                images = page.get_images(full=False)
                image_count = len(images)
                is_empty = len(cleaned_text) == 0
                needs_ocr = False
                page_warnings: list[str] = []

                if is_empty and image_count == 0:
                    empty_pages.append(page_number)
                    page_warnings.append(f"Page {page_number} contains no extractable text.")
                elif len(cleaned_text) < self.scanned_page_min_chars and image_count > 0:
                    needs_ocr = True
                    ocr_required_pages.append(page_number)
                    page_warnings.append(
                        f"Page {page_number} appears to be image-only or scanned and requires OCR "
                        "(OCR is not implemented in Phase 2)."
                    )

                units.append(
                    ExtractedUnit(
                        unit_index=page_number,
                        page_number=page_number,
                        source_locator=f"page:{page_number}",
                        raw_text=raw_text,
                        cleaned_text=cleaned_text,
                        section_title=None,
                        extraction_method=self.extraction_method,
                        needs_ocr=needs_ocr,
                        warnings=page_warnings,
                        metadata={
                            "page_number": page_number,
                            "image_count": image_count,
                            "is_empty": is_empty,
                            "needs_ocr": needs_ocr,
                        },
                    )
                )

            if empty_pages:
                doc_warnings.append(
                    f"Empty pages with no extractable text detected: {empty_pages}."
                )
            if ocr_required_pages:
                doc_warnings.append(
                    f"Scanned/image-only pages requiring OCR detected: {ocr_required_pages}. "
                    "OCR is not implemented yet."
                )

            return ExtractionResult(
                success=True,
                extraction_method=self.extraction_method,
                units=units,
                page_count=page_count,
                title=title,
                author=author,
                warnings=doc_warnings,
                metadata={
                    "page_count": page_count,
                    "empty_pages": empty_pages,
                    "ocr_required_pages": ocr_required_pages,
                    "ocr_implemented": False,
                    "total_extracted_chars": total_chars,
                },
            )
        except (pymupdf.FileDataError, RuntimeError, ValueError, OSError):
            return ExtractionResult(
                success=False,
                extraction_method=self.extraction_method,
                error_message="Failed to extract text from PDF document.",
            )
        finally:
            if doc is not None:
                doc.close()
