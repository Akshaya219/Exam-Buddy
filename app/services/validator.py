"""
app/services/validator.py
──────────────────────────
Async file-validation pipeline.

Validation steps (in order):
  1. File size         — reject above MAX_FILE_SIZE_MB
  2. Extension check   — must be in ALLOWED_EXTENSIONS
  3. MIME sniff        — byte-level detection via python-magic
  4. MIME ↔ extension  — cross-check to catch extension spoofing
  5. Integrity probe   — attempt to open with the format-specific parser

All CPU-bound work is off-loaded to a thread pool via asyncio.to_thread so the
FastAPI event loop stays unblocked.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Custom exceptions
# ─────────────────────────────────────────────────────────────────────────────


class FileTooLargeError(ValueError):
    """Raised when the uploaded file exceeds the size limit."""


class UnsupportedFormatError(ValueError):
    """Raised when the file format/MIME type is not supported."""


class CorruptedFileError(ValueError):
    """Raised when the file cannot be opened by its format parser."""


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ValidationResult:
    ok: bool
    mime_detected: str
    size_bytes: int
    format_label: str  # "pdf" | "docx" | "png" | "jpg"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Integrity score: 1.0 = MIME/ext agree + parse succeeded
    #                  0.5 = only one of the two checks passed
    #                  0.0 = validation failed entirely
    integrity_score: float = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Internal sync helpers (run inside thread pool)
# ─────────────────────────────────────────────────────────────────────────────


def _sniff_mime(path: Path) -> str:
    """Return MIME type detected by libmagic byte-level sniffing."""
    try:
        import magic  # python-magic-bin

        return magic.from_file(str(path), mime=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("MIME sniffing failed: %s — falling back to 'application/octet-stream'", exc)
        return "application/octet-stream"


def _probe_pdf(path: Path) -> None:
    """Open the PDF with pypdf; raise CorruptedFileError on failure."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        reader = PdfReader(str(path))
        if len(reader.pages) == 0:
            raise CorruptedFileError("PDF has 0 pages — file may be corrupted.")
    except CorruptedFileError:
        raise
    except PdfReadError as exc:
        raise CorruptedFileError(f"PDF integrity check failed: {exc}") from exc
    except Exception as exc:
        raise CorruptedFileError(f"PDF integrity check failed: {exc}") from exc


def _probe_docx(path: Path) -> None:
    """Open the DOCX with python-docx; raise CorruptedFileError on failure."""
    try:
        from docx import Document

        Document(str(path))
    except Exception as exc:
        raise CorruptedFileError(f"DOCX integrity check failed: {exc}") from exc


def _probe_image(path: Path) -> None:
    """Open the image with Pillow; raise CorruptedFileError on failure."""
    try:
        from PIL import Image

        with Image.open(str(path)) as img:
            img.verify()  # verify checks the file without fully decoding
    except Exception as exc:
        raise CorruptedFileError(f"Image integrity check failed: {exc}") from exc


def _probe_pptx(path: Path) -> None:
    """Open the PPTX with python-pptx; raise CorruptedFileError on failure."""
    try:
        from pptx import Presentation

        Presentation(str(path))
    except Exception as exc:
        raise CorruptedFileError(f"PPTX integrity check failed: {exc}") from exc


_PROBES = {
    "pdf": _probe_pdf,
    "docx": _probe_docx,
    "pptx": _probe_pptx,
    "png": _probe_image,
    "jpg": _probe_image,
}


def _validate_sync(path: Path, filename: str, size_bytes: int) -> ValidationResult:
    """Synchronous validation logic — called from asyncio.to_thread."""
    errors: list[str] = []
    warnings: list[str] = []
    integrity_score = 1.0

    # ── 1. Size ───────────────────────────────────────────────────────────────
    if size_bytes > settings.max_file_size_bytes:
        raise FileTooLargeError(
            f"File size {size_bytes / 1_048_576:.1f} MB exceeds the "
            f"{settings.max_file_size_mb} MB limit."
        )

    # ── 2. Extension ──────────────────────────────────────────────────────────
    ext = Path(filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"File extension '{ext}' is not supported. "
            f"Allowed: {', '.join(sorted(settings.ALLOWED_EXTENSIONS))}"
        )

    # ── 3. MIME sniff ─────────────────────────────────────────────────────────
    mime = _sniff_mime(path)
    if mime in settings.ALLOWED_MIME_TYPES:
        format_label = settings.ALLOWED_MIME_TYPES[mime]
    elif mime in ("application/zip", "application/x-zip-compressed", "application/octet-stream") and ext in settings.ALLOWED_EXTENSIONS:
        format_label = ext.lstrip(".")
    else:
        raise UnsupportedFormatError(
            f"Detected MIME type '{mime}' is not supported. "
            f"Allowed: {', '.join(settings.ALLOWED_MIME_TYPES)}"
        )

    # ── 4. MIME ↔ extension cross-check ───────────────────────────────────────
    expected_mimes = settings.EXT_TO_MIME.get(ext, [])
    if expected_mimes and mime not in expected_mimes:
        # Extension spoofing detected — treat as suspicious but not fatal
        warnings.append(
            f"Extension '{ext}' does not match detected MIME '{mime}'. "
            "File may have been renamed."
        )
        integrity_score -= 0.3
        logger.warning("MIME/extension mismatch for '%s': ext=%s mime=%s", filename, ext, mime)

    # ── 5. Integrity probe ────────────────────────────────────────────────────
    probe_fn = _PROBES.get(format_label)
    if probe_fn:
        try:
            probe_fn(path)
        except CorruptedFileError:
            raise
        except Exception as exc:  # pragma: no cover
            errors.append(f"Integrity probe raised unexpected error: {exc}")
            integrity_score -= 0.2

    return ValidationResult(
        ok=len(errors) == 0,
        mime_detected=mime,
        size_bytes=size_bytes,
        format_label=format_label,
        errors=errors,
        warnings=warnings,
        integrity_score=max(0.0, integrity_score),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public async entry point
# ─────────────────────────────────────────────────────────────────────────────


async def validate_file(path: Path, filename: str, size_bytes: int) -> ValidationResult:
    """
    Async wrapper that runs the full validation pipeline in a thread pool.

    Raises
    ------
    FileTooLargeError
        If the file exceeds the configured size limit.
    UnsupportedFormatError
        If the MIME type or extension is not allowed.
    CorruptedFileError
        If the file fails the format-specific integrity probe.
    """
    return await asyncio.to_thread(_validate_sync, path, filename, size_bytes)
