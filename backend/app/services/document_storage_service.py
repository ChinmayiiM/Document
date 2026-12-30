"""Secure document storage, streaming upload validation, and recoverable deletion."""

import hashlib
import logging
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.config import Settings
from app.core.exceptions import (
    InvalidDocumentError,
    PayloadTooLargeError,
    StorageOperationError,
    UnsupportedMediaTypeError,
)

logger = logging.getLogger(__name__)

_ALLOWED_MIME_BY_EXTENSION: dict[str, set[str]] = {
    ".pdf": {
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",
    },
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    },
    ".txt": {
        "text/plain",
        "application/octet-stream",
    },
}

_CANONICAL_MIME_BY_EXTENSION: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}

_BINARY_SIGNATURES_FORBIDDEN_IN_TXT: tuple[bytes, ...] = (
    b"%PDF-",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
    b"MZ",
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(slots=True)
class StoredDocumentFile:
    """Metadata describing a validated and atomically stored uploaded file."""

    document_id: uuid.UUID
    original_filename: str
    stored_filename: str
    relative_storage_path: str
    absolute_path: Path
    file_extension: str
    mime_type: str
    file_size_bytes: int
    checksum_sha256: str


@dataclass(slots=True)
class StagedDeletion:
    """Handle for a recoverable two-phase filesystem deletion."""

    document_id: uuid.UUID
    original_dir: Path
    staged_dir: Path | None


class DocumentStorageService:
    """Manage validated document writes and safe, recoverable deletions on local storage."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.storage_root = settings.storage_path.resolve()
        self.originals_root = self.storage_root / "originals"
        self.tmp_root = self.storage_root / ".tmp"
        self.trash_root = self.storage_root / ".trash"

    def _ensure_directories(self) -> None:
        """Create required internal storage subdirectories if missing."""
        try:
            self.originals_root.mkdir(parents=True, exist_ok=True)
            self.tmp_root.mkdir(parents=True, exist_ok=True)
            self.trash_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to initialize document storage directories.")
            raise StorageOperationError("Unable to initialize document storage.") from exc

    def ensure_writable(self) -> Path:
        """Initialize storage subdirectories and verify write/delete permissions."""
        self._ensure_directories()
        probe_path: Path | None = None
        try:
            fd, raw_path = tempfile.mkstemp(prefix=".write_probe_", dir=self.tmp_root)
            probe_path = Path(raw_path)
            with os.fdopen(fd, "wb") as handle:
                handle.write(b"ok")
            probe_path.unlink(missing_ok=True)
        except OSError as exc:
            if probe_path is not None:
                probe_path.unlink(missing_ok=True)
            logger.error(
                "Document storage directory is not writable (error=%s). "
                "Verify mount permissions for the configured STORAGE_DIR.",
                type(exc).__name__,
            )
            raise StorageOperationError(
                "Document storage directory is not writable. "
                "Check directory ownership and permissions for STORAGE_DIR."
            ) from exc
        return self.storage_root

    def resolve_safe_path(self, relative_storage_path: str) -> Path:
        """Resolve a stored relative path and strictly prevent path traversal."""
        if not relative_storage_path or "\x00" in relative_storage_path:
            raise InvalidDocumentError("Invalid storage path.")
        candidate = (self.storage_root / relative_storage_path).resolve()
        try:
            candidate.relative_to(self.storage_root)
        except ValueError as exc:
            raise InvalidDocumentError("Path traversal attempt rejected.") from exc
        return candidate

    def sanitize_original_filename(self, raw_filename: str | None) -> str:
        """Sanitize an uploaded filename for safe metadata display without using it as a path."""
        if not raw_filename or "\x00" in raw_filename:
            raise InvalidDocumentError("Uploaded file must include a valid filename.")

        # Strip both POSIX and Windows directory components to neutralize path traversal.
        normalized = raw_filename.replace("\\", "/")
        basename = normalized.rsplit("/", maxsplit=1)[-1]
        cleaned = _CONTROL_CHARS_RE.sub("", basename).strip()

        if not cleaned or cleaned in {".", ".."}:
            raise InvalidDocumentError("Uploaded filename is invalid.")

        if len(cleaned) > 255:
            stem = Path(cleaned).stem[:240]
            suffix = Path(cleaned).suffix[:15]
            cleaned = f"{stem}{suffix}"

        return cleaned

    def validate_extension_and_mime(
        self,
        original_filename: str,
        declared_mime_type: str | None,
    ) -> tuple[str, str]:
        """Validate extension against allowed list and check declared MIME compatibility."""
        ext = Path(original_filename).suffix.lower()
        if not ext or ext not in self.settings.allowed_extension_set:
            allowed = ", ".join(sorted(self.settings.allowed_extension_set))
            raise UnsupportedMediaTypeError(
                f"Unsupported file extension '{ext or '(none)'}'. Allowed extensions: {allowed}."
            )

        normalized_mime = (
            declared_mime_type.split(";", maxsplit=1)[0].strip().lower()
            if declared_mime_type
            else ""
        )
        allowed_mimes = _ALLOWED_MIME_BY_EXTENSION.get(ext, set())
        if normalized_mime and allowed_mimes and normalized_mime not in allowed_mimes:
            raise UnsupportedMediaTypeError(
                f"MIME type '{normalized_mime}' is not compatible with '{ext}' files."
            )

        canonical_mime = _CANONICAL_MIME_BY_EXTENSION.get(
            ext,
            normalized_mime or "application/octet-stream",
        )
        return ext, canonical_mime

    def validate_file_signature(self, file_path: Path, file_extension: str) -> None:
        """Validate actual file magic bytes and structural signature on disk."""
        try:
            with file_path.open("rb") as fh:
                header = fh.read(2048)
        except OSError as exc:
            raise StorageOperationError("Unable to inspect uploaded file.") from exc

        if file_extension == ".pdf":
            if b"%PDF-" not in header[:1024]:
                raise InvalidDocumentError(
                    "File content does not match a valid PDF signature (%PDF-)."
                )
            return

        if file_extension == ".docx":
            if not header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
                raise InvalidDocumentError(
                    "File content does not match a valid DOCX (ZIP) signature."
                )
            max_uncompressed = self.settings.max_docx_uncompressed_size_mb * 1024 * 1024
            try:
                with zipfile.ZipFile(file_path, "r") as zf:
                    names = set(zf.namelist())
                    if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                        raise InvalidDocumentError(
                            "Uploaded ZIP archive is not a valid DOCX document."
                        )
                    total_uncompressed = sum(info.file_size for info in zf.infolist())
                    if total_uncompressed > max_uncompressed:
                        raise PayloadTooLargeError(
                            "DOCX uncompressed content exceeds the configured safety limit."
                        )
            except zipfile.BadZipFile as exc:
                raise InvalidDocumentError("Uploaded DOCX file is corrupted or malformed.") from exc
            return

        if file_extension == ".txt":
            if any(header.startswith(sig) for sig in _BINARY_SIGNATURES_FORBIDDEN_IN_TXT):
                raise InvalidDocumentError(
                    "File content appears to be binary rather than a plain-text (.txt) file."
                )
            if b"\x00" in header:
                raise InvalidDocumentError(
                    "Plain-text file contains binary NUL bytes and cannot be accepted."
                )
            return

        raise UnsupportedMediaTypeError(f"Unsupported file extension '{file_extension}'.")

    def save_uploaded_stream(
        self,
        *,
        document_id: uuid.UUID,
        file_stream: BinaryIO,
        raw_filename: str | None,
        declared_mime_type: str | None,
    ) -> StoredDocumentFile:
        """Stream an uploaded file to a temp file, validate it, hash it, and store atomically."""
        original_filename = self.sanitize_original_filename(raw_filename)
        file_extension, canonical_mime = self.validate_extension_and_mime(
            original_filename=original_filename,
            declared_mime_type=declared_mime_type,
        )

        self._ensure_directories()

        chunk_size = self.settings.upload_stream_chunk_size_bytes
        max_bytes = self.settings.max_upload_size_bytes
        sha256 = hashlib.sha256()
        total_bytes = 0
        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".upload_{document_id.hex}_",
                suffix=".part",
                dir=self.tmp_root,
                delete=False,
            ) as tmp_file:
                temp_path = Path(tmp_file.name)
                while True:
                    chunk = file_stream.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise PayloadTooLargeError(
                            f"Uploaded file exceeds the maximum allowed size of "
                            f"{self.settings.effective_max_upload_size_mb} MB."
                        )
                    sha256.update(chunk)
                    tmp_file.write(chunk)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            if total_bytes == 0:
                raise InvalidDocumentError("Uploaded file is empty.")

            self.validate_file_signature(temp_path, file_extension)

            stored_filename = f"{document_id}{file_extension}"
            relative_storage_path = f"originals/{document_id}/{stored_filename}"
            target_path = self.resolve_safe_path(relative_storage_path)
            target_dir = target_path.parent

            if target_path.exists():
                raise StorageOperationError("Target document storage path already exists.")

            target_dir.mkdir(parents=True, exist_ok=False)
            os.replace(temp_path, target_path)
            temp_path = None

            logger.info(
                "Stored uploaded document %s (ext=%s, size_bytes=%d)",
                document_id,
                file_extension,
                total_bytes,
            )

            return StoredDocumentFile(
                document_id=document_id,
                original_filename=original_filename,
                stored_filename=stored_filename,
                relative_storage_path=relative_storage_path,
                absolute_path=target_path,
                file_extension=file_extension,
                mime_type=canonical_mime,
                file_size_bytes=total_bytes,
                checksum_sha256=sha256.hexdigest(),
            )
        except (InvalidDocumentError, UnsupportedMediaTypeError, PayloadTooLargeError):
            raise
        except StorageOperationError:
            raise
        except OSError as exc:
            logger.error("Filesystem error while storing document %s.", document_id)
            raise StorageOperationError("Failed to store uploaded document safely.") from exc
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Failed to clean up temporary upload file for %s.", document_id)

    def delete_immediately(self, document_id: uuid.UUID, relative_storage_path: str) -> None:
        """Remove a stored document file and its dedicated directory (used on upload rollback)."""
        try:
            target_path = self.resolve_safe_path(relative_storage_path)
            doc_dir = target_path.parent
            if doc_dir.exists() and doc_dir.parent == self.originals_root:
                shutil.rmtree(doc_dir, ignore_errors=True)
            elif target_path.exists():
                target_path.unlink(missing_ok=True)
        except (OSError, InvalidDocumentError):
            logger.warning("Best-effort cleanup failed for document %s.", document_id)

    def stage_delete(self, document_id: uuid.UUID, relative_storage_path: str) -> StagedDeletion:
        """Phase 1 of recoverable deletion: move document directory into .trash staging."""
        self._ensure_directories()
        target_path = self.resolve_safe_path(relative_storage_path)
        doc_dir = target_path.parent

        if not doc_dir.exists() or doc_dir.parent != self.originals_root:
            return StagedDeletion(
                document_id=document_id,
                original_dir=doc_dir,
                staged_dir=None,
            )

        staged_dir = self.trash_root / f"{document_id}_{uuid.uuid4().hex[:8]}"
        try:
            os.replace(doc_dir, staged_dir)
        except OSError as exc:
            logger.error("Failed to stage storage deletion for document %s.", document_id)
            raise StorageOperationError("Failed to prepare document file for deletion.") from exc

        return StagedDeletion(
            document_id=document_id,
            original_dir=doc_dir,
            staged_dir=staged_dir,
        )

    def restore_staged_delete(self, staged: StagedDeletion) -> None:
        """Rollback phase: restore a staged directory if DB deletion failed."""
        if staged.staged_dir is None or not staged.staged_dir.exists():
            return
        try:
            if not staged.original_dir.exists():
                os.replace(staged.staged_dir, staged.original_dir)
        except OSError:
            logger.error(
                "Failed to restore staged storage directory for document %s after DB rollback.",
                staged.document_id,
            )

    def commit_staged_delete(self, staged: StagedDeletion) -> None:
        """Phase 2 of recoverable deletion: permanently remove staged files after DB commit."""
        if staged.staged_dir is None or not staged.staged_dir.exists():
            return
        try:
            shutil.rmtree(staged.staged_dir)
        except OSError:
            logger.warning(
                "Document %s was deleted from PostgreSQL, but staged file cleanup in .trash "
                "could not complete immediately.",
                staged.document_id,
            )
