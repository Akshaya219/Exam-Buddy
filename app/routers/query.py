"""
Document Q&A endpoints.

Endpoints:
  POST /api/v1/query              — synchronous Q&A (answer in response body)
  POST /api/v1/query/async        — queue query as background job
  GET  /api/v1/jobs/{job_id}      — poll job status / result
  GET  /api/v1/documents          — list all ingested documents
  DELETE /api/v1/documents/{doc_id} — remove document and its chunks
  GET  /api/v1/metrics            — system health + stats

RAG pipeline (per query):
  question → embed → hybrid retrieval → prompt build → LLM → confidence → response
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.models.schemas import (
    ConfidenceBreakdown,
    DocumentListResponse,
    DocumentSummary,
    JobStatusEnum,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    RetrievedSource,
    SystemMetrics,
)
from app.services.confidence_scorer import compute_confidence
from app.services.embedder import is_ollama_available_async
from app.services.security import require_api_key
from app.services.llm_service import generate_answer, stream_answer
from app.services.prompt_builder import build_qa_prompt
from app.services.retriever import retrieve_chunks
from app.services.vector_store import collection_size, delete_document, list_documents
from app.utils.job_queue import Job, job_queue
from app.utils.helpers import generate_doc_id, utc_now

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Q&A"])

# ─────────────────────────────────────────────────────────────────────────────
# Internal pipeline helper
# ─────────────────────────────────────────────────────────────────────────────


def _build_search_query(req: QueryRequest) -> str:
    """Build search query incorporating recent conversation context for ambiguous follow-up questions."""
    if not req.chat_history:
        return req.question

    q_lower = req.question.lower()
    pronouns = {"it", "its", "they", "them", "this", "that", "these", "those", "he", "she", "his", "her", "above", "previous", "former", "latter"}
    words = set(q_lower.split())
    is_follow_up = bool(words & pronouns) or len(words) < 6

    if not is_follow_up:
        return req.question

    history_snippets = []
    for msg in reversed(req.chat_history[-4:]):
        content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else "")
        if content:
            history_snippets.append(content[:120].strip())

    if history_snippets:
        return " ".join(reversed(history_snippets)) + " " + req.question
    return req.question


async def _run_rag_pipeline(req: QueryRequest) -> dict:
    """Execute the full RAG pipeline and return a serialisable dict."""
    t_start = __import__("time").monotonic()

    # ── 1. Hybrid retrieval ───────────────────────────────────────────────────
    search_query = _build_search_query(req)
    chunks = await retrieve_chunks(
        query=search_query,
        k=req.top_k,
        filter_doc_ids=req.doc_ids,
        alpha=req.alpha,
    )

    # ── 2. Determine retrieval mode ───────────────────────────────────────────
    ollama_up = await is_ollama_available_async()
    if not chunks:
        mode_str = "fallback"
    elif not ollama_up:
        mode_str = "bm25"
    elif req.alpha >= 0.9:
        mode_str = "semantic"
    elif req.alpha <= 0.1:
        mode_str = "bm25"
    else:
        mode_str = "hybrid"

    # ── 3. Build RAG prompt ───────────────────────────────────────────────────
    prompt = build_qa_prompt(req.question, chunks, chat_history=req.chat_history)

    # ── 4. Generate answer ────────────────────────────────────────────────────
    llm_resp = await generate_answer(prompt, chunks)

    # ── 5. Confidence scoring ─────────────────────────────────────────────────
    scored = compute_confidence(
        chunks=chunks,
        answer=llm_resp.answer,
        retrieval_mode=llm_resp.mode,
        query=req.question,
    )

    # ── 6. Assemble response ──────────────────────────────────────────────────
    sources = [
        RetrievedSource(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            doc_filename=c.doc_filename or c.doc_id,
            page_range=c.page_range,
            relevance_score=round(c.similarity, 4),
            excerpt=c.text[:300].strip(),
        )
        for c in chunks[:req.top_k]
    ]

    resp = QueryResponse(
        question=req.question,
        answer=llm_resp.answer,
        confidence_score=scored.score,
        confidence_interval=scored.interval,
        flagged_for_review=scored.flagged_for_review,
        confidence_explanation=scored.explanation,
        signal_breakdown=ConfidenceBreakdown(**scored.signal_breakdown),
        retrieval_mode=RetrievalMode(mode_str),
        sources=sources,
        model=llm_resp.model,
        latency_seconds=round(__import__("time").monotonic() - t_start, 2),
        prompt_tokens=llm_resp.prompt_tokens,
        completion_tokens=llm_resp.completion_tokens,
        timestamp=utc_now(),
    )
    return resp.model_dump(mode="json")


# ─────────────────────────────────────────────────────────────────────────────
# Synchronous Q&A
# ─────────────────────────────────────────────────────────────────────────────


@router.post(
    "",
    response_model=QueryResponse,
    summary="Ask a question over ingested documents",
    description=(
        "Runs the full RAG pipeline: hybrid retrieval → prompt assembly → "
        "Llama 3.1 generation → confidence scoring. "
        "Returns answer with sources and confidence breakdown."
    ),
)
async def query_documents(
    req: QueryRequest,
    _: None = Depends(require_api_key),
) -> JSONResponse:
    if not req.stream:
        result = await _run_rag_pipeline(req)
        return JSONResponse(content=result)

    # ── Streaming SSE path ────────────────────────────────────────────────────
    search_query = _build_search_query(req)
    chunks = await retrieve_chunks(query=search_query, k=req.top_k,
                                   filter_doc_ids=req.doc_ids, alpha=req.alpha)
    prompt = build_qa_prompt(req.question, chunks, chat_history=req.chat_history)

    async def _sse_generator():
        async for token in stream_answer(prompt):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_sse_generator(), media_type="text/event-stream")


# ─────────────────────────────────────────────────────────────────────────────
# Async job polling
# ─────────────────────────────────────────────────────────────────────────────


@router.post(
    "/async",
    response_model=dict,
    summary="Queue a Q&A query for async processing",
)
async def query_async(
    req: QueryRequest,
    _: None = Depends(require_api_key),
) -> JSONResponse:
    job_id = f"qjob_{generate_doc_id()}"
    job = Job(
        job_id=job_id,
        original_filename=f"query: {req.question[:40]}",
    )

    async def _work():
        return await _run_rag_pipeline(req)

    job_queue.enqueue(job, _work())
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "job_id": job_id,
            "status": "queued",
            "estimated_wait_seconds": job_queue.queue_size() * 15,
            "created_at": job.created_at.isoformat(),
        },
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Poll async job status",
)
async def get_job_status(job_id: str) -> JSONResponse:
    job = job_queue.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    resp = JobStatusResponse(
        job_id=job.job_id,
        status=JobStatusEnum(job.status.value),
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        elapsed_seconds=job.elapsed_seconds(),
        result=job.result,
        error=job.error,
        doc_id=job.doc_id,
        original_filename=job.original_filename,
    )
    return JSONResponse(content=resp.model_dump(mode="json"))


# ─────────────────────────────────────────────────────────────────────────────
# Document management
# ─────────────────────────────────────────────────────────────────────────────


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all ingested documents",
)
async def list_all_documents() -> JSONResponse:
    docs = await list_documents()
    summaries = [
        DocumentSummary(
            doc_id=d["doc_id"],
            original_filename=d.get("original_filename", ""),
            format=d.get("format", ""),
            upload_timestamp=d.get("upload_timestamp", ""),
            pages=int(d.get("pages", 0)),
        )
        for d in docs
    ]
    return JSONResponse(content=DocumentListResponse(
        documents=summaries, total=len(summaries)
    ).model_dump(mode="json"))


@router.delete(
    "/documents/{doc_id}",
    summary="Delete a document and all its chunks",
)
async def remove_document(
    doc_id: str,
    _: None = Depends(require_api_key),
) -> JSONResponse:
    deleted = await delete_document(doc_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return JSONResponse(content={"doc_id": doc_id, "chunks_deleted": deleted, "status": "deleted"})


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────


@router.get(
    "/metrics",
    response_model=SystemMetrics,
    summary="System health and performance metrics",
)
async def system_metrics(_: None = Depends(require_api_key)) -> JSONResponse:
    docs = await list_documents()
    db_size = await collection_size()
    ollama_up = await is_ollama_available_async()

    jobs = job_queue.all_jobs()
    queued_count = sum(1 for j in jobs.values() if j.status.value == "queued")
    complete_count = sum(1 for j in jobs.values() if j.status.value == "complete")
    failed_count = sum(1 for j in jobs.values() if j.status.value == "failed")

    # Try to list running Ollama models
    models: list[str] = []
    if ollama_up:
        try:
            import ollama
            client = ollama.Client(host=settings.ollama_base_url)
            models = [m["name"] for m in client.list().get("models", [])]
        except Exception:
            pass

    metrics = SystemMetrics(
        total_documents=len(docs),
        total_chunks=db_size,
        jobs_queued=queued_count,
        jobs_complete=complete_count,
        jobs_failed=failed_count,
        ollama_available=ollama_up,
        ollama_models=models,
        chroma_collection_size=db_size,
    )
    return JSONResponse(content=metrics.model_dump(mode="json"))
