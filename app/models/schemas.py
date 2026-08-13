"""
app/models/schemas.py  (extended)
──────────────────────────────────
Pydantic v2 models for the full AntiGravity system.

Sections:
  - Enumerations
  - Ingestion models (Prompt 1)
  - Q&A / Query models (Prompts 5-7)
  - Job status models (Prompt 8)
  - Document listing
  - Metrics
  - Error models
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────


class ValidationStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"


class SupportedFormat(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    PNG = "png"
    JPG = "jpg"


class JobStatusEnum(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


class RetrievalMode(str, Enum):
    SEMANTIC = "semantic"
    BM25 = "bm25"
    HYBRID = "hybrid"
    FALLBACK = "fallback"


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion models (Prompt 1 — unchanged)
# ─────────────────────────────────────────────────────────────────────────────


class ConfidenceMetrics(BaseModel):
    file_integrity_score: float = Field(ge=0.0, le=1.0)
    text_extraction_confidence: float = Field(ge=0.0, le=1.0)
    language_confidence: float = Field(ge=0.0, le=1.0)
    ocr_applied: bool = False


class ChunkMeta(BaseModel):
    chunk_id: str
    page_range: Tuple[int, int]
    estimated_tokens: int = Field(ge=0)
    char_count: int = Field(ge=0)


class RawDocumentMetadata(BaseModel):
    author: Optional[str] = None
    title: Optional[str] = None
    subject: Optional[str] = None
    creator: Optional[str] = None
    producer: Optional[str] = None
    creation_date: Optional[str] = None
    modification_date: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_mode: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class IngestionResponse(BaseModel):
    doc_id: str
    original_filename: str
    format: SupportedFormat
    pages: int = Field(ge=0)
    content_preview: str
    language_detected: List[str]
    validation_status: ValidationStatus
    file_hash: str
    file_size_bytes: int = Field(ge=0)
    mime_detected: str
    chunks_count: int = Field(ge=0)
    chunks: List[ChunkMeta] = Field(default_factory=list)
    upload_timestamp: datetime
    raw_metadata: RawDocumentMetadata = Field(default_factory=RawDocumentMetadata)
    confidence_metrics: ConfidenceMetrics


# ─────────────────────────────────────────────────────────────────────────────
# Q&A / Query models
# ─────────────────────────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """POST /api/v1/query body."""
    question: str = Field(min_length=1, max_length=2000, description="Natural-language question.")
    doc_ids: Optional[List[str]] = Field(
        default=None,
        description="Restrict search to these document IDs. Null = search all docs.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve.")
    alpha: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Retrieval blend: 0=BM25-only, 1=semantic-only.",
    )
    stream: bool = Field(default=False, description="Return streaming SSE response.")


class RetrievedSource(BaseModel):
    chunk_id: str
    doc_id: str
    doc_filename: str
    page_range: Tuple[int, int]
    relevance_score: float
    excerpt: str = Field(description="First 300 chars of the chunk text.")


class ConfidenceBreakdown(BaseModel):
    retrieval_quality: float
    llm_quality: float
    ocr_quality: float
    entity_coverage: float


class QueryResponse(BaseModel):
    """Synchronous answer response."""
    question: str
    answer: str
    confidence_score: float = Field(ge=0.0, le=100.0)
    confidence_interval: float
    flagged_for_review: bool
    confidence_explanation: str
    signal_breakdown: ConfidenceBreakdown
    retrieval_mode: RetrievalMode
    sources: List[RetrievedSource]
    model: str
    latency_seconds: float
    prompt_tokens: int
    completion_tokens: int
    timestamp: datetime


# ─────────────────────────────────────────────────────────────────────────────
# Job status models (async processing)
# ─────────────────────────────────────────────────────────────────────────────


class IngestJobSubmission(BaseModel):
    """Response when a document is queued for async ingestion."""
    job_id: str
    doc_id: str
    original_filename: str
    status: JobStatusEnum
    estimated_wait_seconds: int
    created_at: datetime


class JobStatusResponse(BaseModel):
    """GET /api/v1/jobs/{job_id}"""
    job_id: str
    status: JobStatusEnum
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    elapsed_seconds: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    doc_id: Optional[str] = None
    original_filename: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# Document listing
# ─────────────────────────────────────────────────────────────────────────────


class DocumentSummary(BaseModel):
    doc_id: str
    original_filename: str
    format: str
    upload_timestamp: str
    pages: int
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    documents: List[DocumentSummary]
    total: int


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────


class SystemMetrics(BaseModel):
    total_documents: int
    total_chunks: int
    jobs_queued: int
    jobs_complete: int
    jobs_failed: int
    ollama_available: bool
    ollama_models: List[str]
    chroma_collection_size: int


# ─────────────────────────────────────────────────────────────────────────────
# Error models
# ─────────────────────────────────────────────────────────────────────────────


class ErrorDetail(BaseModel):
    code: str
    message: str
    field: Optional[str] = None


class ErrorResponse(BaseModel):
    doc_id: Optional[str] = None
    original_filename: Optional[str] = None
    validation_status: ValidationStatus = ValidationStatus.FAILED
    errors: List[ErrorDetail]
    upload_timestamp: datetime


# ─────────────────────────────────────────────────────────────────────────────
# Exam Buddy Study Models
# ─────────────────────────────────────────────────────────────────────────────


class QuizQuestion(BaseModel):
    id: int
    question: str
    options: List[str]  # ["A. ...", "B. ...", "C. ...", "D. ..."]
    correct_answer: str # "A", "B", "C", or "D"
    explanation: str
    source_reference: Optional[str] = None


class QuizRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    num_questions: int = Field(default=5, ge=1, le=20)
    topic: Optional[str] = None
    difficulty: Optional[str] = Field(default="Medium", description="Easy, Medium, or Hard")


class QuizResponse(BaseModel):
    topic: str
    questions: List[QuizQuestion]
    total_questions: int


class Flashcard(BaseModel):
    id: int
    concept: str
    definition: str
    category: Optional[str] = "General"


class FlashcardRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    num_cards: int = Field(default=8, ge=1, le=30)
    topic: Optional[str] = None
    difficulty: Optional[str] = Field(default="Medium", description="Easy, Medium, or Hard")


class FlashcardResponse(BaseModel):
    topic: str
    cards: List[Flashcard]
    total_cards: int


class StudyGuideRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    topic: Optional[str] = None
    difficulty: Optional[str] = Field(default="Medium", description="Easy, Medium, or Hard")


class StudyGuideResponse(BaseModel):
    title: str
    summary: str
    key_terms: List[Dict[str, str]]
    important_takeaways: List[str]
    practice_prompts: List[str]

