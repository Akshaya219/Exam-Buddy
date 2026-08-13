"""
app/routers/ingest.py  (extended)
──────────────────────────────────
POST /api/v1/ingest — document ingestion endpoint.

Extended pipeline (on top of Prompt 1):
  1. Stream UploadFile → temp path
  2. Validate (size, MIME, integrity)
  3. Extract text (pypdf / python-docx / Pillow + OCR for images)
  4. OCR engine (for images and scanned PDFs)
  5. Text normalisation
  6. Chunk document
  7. Embed chunks via Ollama (Nomic) → store in ChromaDB
  8. Compute file hash
  9. Assemble and return IngestionResponse
  10. Clean up temp file
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import aiofiles
from fastapi import APIRouter, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.config import settings
from app.models.schemas import (
    ChunkMeta,
    ConfidenceMetrics,
    ErrorDetail,
    ErrorResponse,
    IngestionResponse,
    RawDocumentMetadata,
    SupportedFormat,
    ValidationStatus,
)
from app.services.chunker import build_chunks
from app.services.embedder import embed_batch
from app.services.extractor import extract_document
from app.services.language_detector import detect_languages
from app.services.ocr_engine import run_ocr
from app.services.text_processor import process_text
from app.services.validator import (
    CorruptedFileError,
    FileTooLargeError,
    UnsupportedFormatError,
    validate_file,
)
from app.services.vector_store import find_document_by_hash, upsert_chunks
from app.utils.helpers import (
    content_preview,
    generate_doc_id,
    sha256_file,
    utc_now,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


# ─────────────────────────────────────────────────────────────────────────────
# Optional API-key guard
# ─────────────────────────────────────────────────────────────────────────────


def _check_api_key(request: Request) -> None:
    """API key check disabled — open upload access."""
    return


# ─────────────────────────────────────────────────────────────────────────────
# Stream upload to disk
# ─────────────────────────────────────────────────────────────────────────────


async def _save_upload(upload: UploadFile, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    limit = settings.max_file_size_bytes

    async with aiofiles.open(dest, "wb") as out:
        while chunk := await upload.read(65_536):
            total_bytes += len(chunk)
            if total_bytes > limit:
                raise FileTooLargeError(
                    f"Upload exceeded {settings.max_file_size_mb} MB limit mid-stream."
                )
            await out.write(chunk)

    return total_bytes


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint
# ─────────────────────────────────────────────────────────────────────────────


@router.post(
    "",
    response_model=IngestionResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest a document into the RAG pipeline",
    description=(
        "Upload a PDF, DOCX, PNG, or JPG. The pipeline validates, extracts text "
        "via OCR if needed, normalises, chunks, embeds, and stores in ChromaDB "
        "ready for Q&A queries."
    ),
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"description": "Missing file field"},
        500: {"model": ErrorResponse},
    },
)
async def ingest_document(request: Request, file: UploadFile) -> JSONResponse:
    _check_api_key(request)

    doc_id = generate_doc_id()
    upload_ts = utc_now()
    original_filename = file.filename or "unknown"
    temp_path = settings.upload_temp_dir / f"{doc_id}_{uuid.uuid4().hex[:8]}"

    def _error_response(http_status: int, code: str, message: str,
                        field: Optional[str] = None) -> JSONResponse:
        body = ErrorResponse(
            doc_id=doc_id,
            original_filename=original_filename,
            validation_status=ValidationStatus.FAILED,
            errors=[ErrorDetail(code=code, message=message, field=field)],
            upload_timestamp=upload_ts,
        )
        return JSONResponse(status_code=http_status, content=body.model_dump(mode="json"))

    try:
        # ── 1. Save & compute SHA-256 hash for deduplication ───────────────────
        try:
            size_bytes = await _save_upload(file, temp_path)
        except FileTooLargeError as exc:
            return _error_response(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                   "FILE_TOO_LARGE", str(exc), "file")

        logger.info("[%s] Saved '%s' (%d bytes).", doc_id, original_filename, size_bytes)
        file_hash = await sha256_file(temp_path)

        # ── Check if duplicate file already ingested ─────────────────────────
        existing_doc = await find_document_by_hash(file_hash)
        if existing_doc:
            logger.info(
                "[%s] Duplicate file detected (hash=%s, existing doc_id=%s). Skipping re-processing.",
                doc_id, file_hash, existing_doc["doc_id"]
            )
            existing_chunks = [
                ChunkMeta(
                    chunk_id=f"{existing_doc['doc_id']}_chunk_{i}",
                    doc_id=existing_doc["doc_id"],
                    page_range=(1, existing_doc["pages"]),
                    word_count=len(doc_text.split()) if (doc_text := existing_doc.get("all_docs", [""])[i] if i < len(existing_doc.get("all_docs", [])) else "") else 0,
                    char_count=len(doc_text) if doc_text else 0,
                    estimated_tokens=int(len(doc_text.split()) * 1.3) if doc_text else 0,
                )
                for i in range(existing_doc["chunks_count"])
            ]
            response = IngestionResponse(
                doc_id=existing_doc["doc_id"],
                original_filename=original_filename,
                format=SupportedFormat(existing_doc["format"] if existing_doc["format"] in ["pdf","docx","pptx","png","jpg"] else "pdf"),
                pages=existing_doc["pages"],
                content_preview=existing_doc.get("content_preview") or f"Duplicate file reused (doc_id={existing_doc['doc_id']})",
                language_detected=["eng"],
                validation_status=ValidationStatus.SUCCESS,
                file_hash=file_hash,
                file_size_bytes=size_bytes,
                mime_detected=file.content_type or "application/octet-stream",
                chunks_count=existing_doc["chunks_count"],
                chunks=existing_chunks,
                upload_timestamp=upload_ts,
                confidence_metrics=ConfidenceMetrics(
                    file_integrity_score=1.0,
                    text_extraction_confidence=1.0,
                    language_confidence=1.0,
                    ocr_applied=False,
                ),
            )
            return JSONResponse(status_code=status.HTTP_200_OK, content=response.model_dump(mode="json"))

        # ── 2. Validate ───────────────────────────────────────────────────────
        try:
            val_result = await validate_file(temp_path, original_filename, size_bytes)
        except FileTooLargeError as exc:
            return _error_response(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                   "FILE_TOO_LARGE", str(exc), "file")
        except UnsupportedFormatError as exc:
            return _error_response(status.HTTP_400_BAD_REQUEST,
                                   "UNSUPPORTED_FORMAT", str(exc), "file")
        except CorruptedFileError as exc:
            return _error_response(status.HTTP_400_BAD_REQUEST,
                                   "CORRUPTED_FILE", str(exc), "file")

        format_label = val_result.format_label

        # ── 3. Extract text ───────────────────────────────────────────────────
        try:
            ext_result = await extract_document(temp_path, format_label)
        except Exception as exc:
            logger.exception("[%s] Extraction failed: %s", doc_id, exc)
            return _error_response(status.HTTP_400_BAD_REQUEST,
                                   "EXTRACTION_FAILED", str(exc))

        # ── 4. OCR (for images and scanned PDFs) ──────────────────────────────
        ocr_result = None
        ocr_confidence: Optional[float] = None
        if format_label in ("png", "jpg") or (
            format_label == "pdf" and not any(t.strip() for t in ext_result.text_blocks)
        ):
            ocr_result = await run_ocr(temp_path, format_label)
            if ocr_result.ocr_applied and ocr_result.blocks:
                # Override text blocks with OCR output
                ext_result.text_blocks = [b.text for b in ocr_result.blocks]
                ocr_confidence = ocr_result.average_confidence

        # ── 5. Text normalisation ─────────────────────────────────────────────
        full_text_raw = "\n".join(ext_result.text_blocks)
        processed = await process_text(full_text_raw)
        full_text = processed.expanded_text

        # ── 6. Language detection ─────────────────────────────────────────────
        lang_result = await detect_languages(full_text)

        # ── 7. Chunking ───────────────────────────────────────────────────────
        chunks: List[ChunkMeta] = build_chunks(doc_id, ext_result.text_blocks, ext_result.pages)

        # ── 8. Embed chunks + store in ChromaDB ───────────────────────────────
        if chunks:
            chunk_texts = [
                "\n".join(ext_result.text_blocks[
                    c.page_range[0] - 1: c.page_range[1]
                ])
                for c in chunks
            ]
            embeddings = await embed_batch(chunk_texts)

            metadatas = [
                {
                    "doc_id": doc_id,
                    "original_filename": original_filename,
                    "format": format_label,
                    "upload_timestamp": upload_ts.isoformat(),
                    "pages": ext_result.pages,
                    "page_range": f"{c.page_range[0]}-{c.page_range[1]}",
                    "chunk_index": i,
                    "file_hash": file_hash,
                }
                for i, c in enumerate(chunks)
            ]

            await upsert_chunks(
                chunk_ids=[c.chunk_id for c in chunks],
                texts=chunk_texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            logger.info("[%s] Stored %d chunks in ChromaDB.", doc_id, len(chunks))

        # ── 9. Assemble response ─────────────────────────────────────────────
        validation_status = (
            ValidationStatus.SUCCESS
            if val_result.ok and not val_result.errors
            else ValidationStatus.PARTIAL
        )

        confidence = ConfidenceMetrics(
            file_integrity_score=round(val_result.integrity_score, 4),
            text_extraction_confidence=round(ext_result.extraction_confidence, 4),
            language_confidence=round(lang_result.primary_confidence, 4),
            ocr_applied=ocr_result.ocr_applied if ocr_result else False,
        )

        raw_meta_dict = ext_result.raw_metadata
        raw_meta = RawDocumentMetadata(
            author=raw_meta_dict.get("author"),
            title=raw_meta_dict.get("title"),
            subject=raw_meta_dict.get("subject"),
            creator=raw_meta_dict.get("creator"),
            producer=raw_meta_dict.get("producer"),
            creation_date=raw_meta_dict.get("creation_date"),
            modification_date=raw_meta_dict.get("modification_date"),
            image_width=raw_meta_dict.get("image_width"),
            image_height=raw_meta_dict.get("image_height"),
            image_mode=raw_meta_dict.get("image_mode"),
            extra={k: v for k, v in raw_meta_dict.items()
                   if k not in {"author","title","subject","creator","producer",
                                "creation_date","modification_date","image_width",
                                "image_height","image_mode"}},
        )

        response = IngestionResponse(
            doc_id=doc_id,
            original_filename=original_filename,
            format=SupportedFormat(format_label),
            pages=ext_result.pages,
            content_preview=content_preview(full_text),
            language_detected=lang_result.languages,
            validation_status=validation_status,
            file_hash=file_hash,
            file_size_bytes=size_bytes,
            mime_detected=val_result.mime_detected,
            chunks_count=len(chunks),
            chunks=chunks,
            upload_timestamp=upload_ts,
            raw_metadata=raw_meta,
            confidence_metrics=confidence,
        )

        logger.info("[%s] Ingestion complete — %s %dp %dchunks %s",
                    doc_id, format_label, ext_result.pages, len(chunks), validation_status)

        return JSONResponse(status_code=status.HTTP_200_OK,
                            content=response.model_dump(mode="json"))

    except Exception as exc:
        logger.exception("[%s] Unexpected error: %s", doc_id, exc)
        return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR,
                               "INTERNAL_ERROR",
                               "An unexpected error occurred.")
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except Exception as cleanup_exc:
            logger.warning("[%s] Temp file cleanup failed: %s", doc_id, cleanup_exc)
