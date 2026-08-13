"""
app/main.py  (extended)
────────────────────────
FastAPI application entry point — AntiGravity RAG Document Q&A System.

New in this version:
  - Query router registered at /api/v1/query
  - Job queue worker started in lifespan
  - VRAM / Ollama health info in /health response
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.routers import ingest, query as query_router, study as study_router
from app.services.embedder import is_ollama_available
from app.services.validator import CorruptedFileError, FileTooLargeError, UnsupportedFormatError
from app.utils.job_queue import job_queue

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create required directories
    for d in [settings.upload_temp_dir, settings.chunks_dir,
              settings.chroma_db_dir, settings.data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Start background job worker
    job_queue.start_worker()

    ollama_ok = is_ollama_available()
    logger.info(
        "AI Buddy RAG started | Ollama: %s | temp=%s | chroma=%s",
        "✓ online" if ollama_ok else "✗ offline (degraded mode)",
        settings.upload_temp_dir,
        settings.chroma_db_dir,
    )
    if not ollama_ok:
        logger.warning(
            "Ollama is not reachable at %s. "
            "Q&A will use BM25-only fallback. "
            "Run: ollama serve && ollama pull %s && ollama pull %s",
            settings.ollama_base_url,
            settings.ollama_llm_model,
            settings.ollama_embed_model,
        )

    yield

    job_queue.stop_worker()
    logger.info("AI Buddy RAG shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────


app = FastAPI(
    title="AI Buddy — Conversational AI & RAG Document Chat",
    description=(
        "Chat with AI Buddy or upload PDF / DOCX / PNG / JPG documents "
        "for instant context-aware document Q&A."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Global exception handlers
# ─────────────────────────────────────────────────────────────────────────────


def _err_json(code: str, message: str, http_status: int) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content={
            "validation_status": "failed",
            "errors": [{"code": code, "message": message}],
            "upload_timestamp": datetime.now(tz=timezone.utc).isoformat(),
        },
    )


@app.exception_handler(FileTooLargeError)
async def handle_too_large(_: Request, exc: FileTooLargeError) -> JSONResponse:
    return _err_json("FILE_TOO_LARGE", str(exc), status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)


@app.exception_handler(UnsupportedFormatError)
async def handle_unsupported(_: Request, exc: UnsupportedFormatError) -> JSONResponse:
    return _err_json("UNSUPPORTED_FORMAT", str(exc), status.HTTP_400_BAD_REQUEST)


@app.exception_handler(CorruptedFileError)
async def handle_corrupted(_: Request, exc: CorruptedFileError) -> JSONResponse:
    return _err_json("CORRUPTED_FILE", str(exc), status.HTTP_400_BAD_REQUEST)


# ─────────────────────────────────────────────────────────────────────────────
# Routers
# ─────────────────────────────────────────────────────────────────────────────

app.include_router(ingest.router, prefix="/api/v1")
app.include_router(query_router.router, prefix="/api/v1")
app.include_router(study_router.router, prefix="/api/v1")


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/health", tags=["Health"], summary="System liveness probe")
async def health_check() -> dict:
    ollama_ok = is_ollama_available()
    return {
        "status": "ok",
        "version": app.version,
        "service": "Exam Buddy — AI-Powered Study Assistant",
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "ollama": {
            "available": ollama_ok,
            "base_url": settings.ollama_base_url,
            "llm_model": settings.ollama_llm_model,
            "embed_model": settings.ollama_embed_model,
        },
        "config": {
            "max_file_size_mb": settings.max_file_size_mb,
            "ocr_enabled": settings.ocr_enabled,
            "retrieval_top_k": settings.retrieval_top_k,
            "hybrid_alpha": settings.hybrid_alpha,
            "confidence_flag_threshold": settings.confidence_flag_threshold,
        },
    }
