"""
app/services/extractor.py
──────────────────────────
Format-specific metadata and text extraction.

Each extractor runs inside asyncio.to_thread (CPU-bound), returns an
ExtractionResult containing:
  • pages         — int
  • text_blocks   — list of per-page/section text strings
  • raw_metadata  — dict with author, title, dates, dimensions …
  • extraction_confidence — 0.0–1.0 based on parse success ratio
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ExtractionResult:
    pages: int
    text_blocks: List[str]           # One entry per page/section
    raw_metadata: Dict[str, Any]
    extraction_confidence: float     # 0.0–1.0
    ocr_applied: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# PDF extractor
# ─────────────────────────────────────────────────────────────────────────────


def _extract_pdf(path: Path) -> ExtractionResult:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(f"Cannot open PDF: {exc}") from exc

    total_pages = len(reader.pages)
    text_blocks: list[str] = []
    successful = 0

    for page in reader.pages:
        try:
            text = page.extract_text() or ""
            text_blocks.append(text)
            if text.strip():
                successful += 1
        except Exception as exc:
            logger.warning("PDF page extraction failed: %s", exc)
            text_blocks.append("")

    meta_raw = reader.metadata or {}
    raw_metadata: dict[str, Any] = {
        "author": meta_raw.get("/Author") or None,
        "title": meta_raw.get("/Title") or None,
        "subject": meta_raw.get("/Subject") or None,
        "creator": meta_raw.get("/Creator") or None,
        "producer": meta_raw.get("/Producer") or None,
        "creation_date": meta_raw.get("/CreationDate") or None,
        "modification_date": meta_raw.get("/ModDate") or None,
    }

    confidence = (successful / total_pages) if total_pages > 0 else 0.0
    # Scanned PDFs have no text layer — structural parse was OK
    if confidence == 0.0 and total_pages > 0:
        confidence = 0.3

    return ExtractionResult(
        pages=total_pages,
        text_blocks=text_blocks,
        raw_metadata=raw_metadata,
        extraction_confidence=confidence,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DOCX extractor
# ─────────────────────────────────────────────────────────────────────────────


def _extract_docx(path: Path) -> ExtractionResult:
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError

    try:
        doc = Document(str(path))
    except PackageNotFoundError as exc:
        raise ValueError(f"Cannot open DOCX: {exc}") from exc

    # Treat each section as a "page" (best approximation without rendering)
    sections = doc.sections
    num_sections = max(len(sections), 1)

    # Group paragraphs by section index
    section_texts: list[list[str]] = [[] for _ in range(num_sections)]
    for i, para in enumerate(doc.paragraphs):
        sec_idx = min(i // max(len(doc.paragraphs) // num_sections, 1), num_sections - 1)
        if para.text.strip():
            section_texts[sec_idx].append(para.text)

    text_blocks = ["\n".join(lines) for lines in section_texts]
    non_empty = sum(1 for t in text_blocks if t.strip())

    props = doc.core_properties
    raw_metadata: dict[str, Any] = {
        "author": props.author or None,
        "title": props.title or None,
        "subject": props.subject or None,
        "creator": props.author or None,
        "creation_date": str(props.created) if props.created else None,
        "modification_date": str(props.modified) if props.modified else None,
    }

    confidence = non_empty / num_sections if num_sections > 0 else 0.0
    return ExtractionResult(
        pages=num_sections,
        text_blocks=text_blocks,
        raw_metadata=raw_metadata,
        extraction_confidence=max(confidence, 0.5),  # DOCX always has structure
    )


# ─────────────────────────────────────────────────────────────────────────────
# Image extractor (PNG / JPG)
# ─────────────────────────────────────────────────────────────────────────────


def _extract_image(path: Path) -> ExtractionResult:
    from PIL import Image
    from PIL.ExifTags import TAGS

    ocr_applied = False
    text = ""

    with Image.open(str(path)) as img:
        width, height = img.size
        mode = img.mode

        # EXIF metadata
        exif_data: dict[str, Any] = {}
        try:
            raw_exif = img._getexif()  # type: ignore[attr-defined]
            if raw_exif:
                for tag_id, value in raw_exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if isinstance(value, (str, int, float, bytes)):
                        exif_data[str(tag)] = (
                            value.decode("utf-8", errors="replace")
                            if isinstance(value, bytes)
                            else value
                        )
        except AttributeError:
            pass  # PNG images have no EXIF

        # OCR — graceful fallback if Tesseract not installed
        if settings.ocr_enabled:
            try:
                import pytesseract

                text = pytesseract.image_to_string(img)
                ocr_applied = bool(text.strip())
            except Exception as exc:
                logger.warning("OCR failed (Tesseract may not be installed): %s", exc)

    raw_metadata: dict[str, Any] = {
        "image_width": width,
        "image_height": height,
        "image_mode": mode,
        **exif_data,
    }

    confidence = 0.9 if ocr_applied else 0.6
    return ExtractionResult(
        pages=1,
        text_blocks=[text] if text.strip() else ["[Image — no text extracted]"],
        raw_metadata=raw_metadata,
        extraction_confidence=confidence,
        ocr_applied=ocr_applied,
    )


def _extract_pptx(path: Path) -> ExtractionResult:
    """Extract text and metadata slide-by-slide from a PPTX presentation."""
    from pptx import Presentation

    prs = Presentation(str(path))
    text_blocks: list[str] = []
    num_slides = len(prs.slides)

    for i, slide in enumerate(prs.slides, start=1):
        slide_texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_texts.append(shape.text.strip())

        slide_content = "\n".join(slide_texts)
        if slide_content:
            text_blocks.append(f"[Slide {i}]\n{slide_content}")
        else:
            text_blocks.append(f"[Slide {i}]\n(Blank slide)")

    props = prs.core_properties
    raw_metadata: dict[str, Any] = {
        "author": props.author or None,
        "title": props.title or None,
        "subject": props.subject or None,
        "creator": props.author or None,
        "creation_date": str(props.created) if props.created else None,
        "modification_date": str(props.modified) if props.modified else None,
    }

    non_empty = sum(1 for b in text_blocks if "(Blank" not in b)
    confidence = non_empty / num_slides if num_slides > 0 else 0.5

    return ExtractionResult(
        pages=num_slides,
        text_blocks=text_blocks,
        raw_metadata=raw_metadata,
        extraction_confidence=max(confidence, 0.5),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Dispatch table
# ─────────────────────────────────────────────────────────────────────────────


_EXTRACTORS = {
    "pdf": _extract_pdf,
    "docx": _extract_docx,
    "pptx": _extract_pptx,
    "png": _extract_image,
    "jpg": _extract_image,
}


# ─────────────────────────────────────────────────────────────────────────────
# Public async entry point
# ─────────────────────────────────────────────────────────────────────────────


async def extract_document(path: Path, format_label: str) -> ExtractionResult:
    """
    Async dispatcher: runs the appropriate sync extractor in a thread pool.

    Parameters
    ----------
    path:
        Path to the temporary file on disk.
    format_label:
        One of ``"pdf"``, ``"docx"``, ``"png"``, ``"jpg"``.

    Returns
    -------
    ExtractionResult
    """
    extractor = _EXTRACTORS.get(format_label)
    if extractor is None:
        raise ValueError(f"No extractor registered for format '{format_label}'.")
    return await asyncio.to_thread(extractor, path)
