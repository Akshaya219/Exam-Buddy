"""
app/services/retriever.py  — Prompt 5
───────────────────────────────────────
Hybrid retrieval: BM25 (lexical) + semantic (cosine) over document chunks.

Strategy:
  1. Semantic search via ChromaDB (if Ollama online)
  2. BM25 search over in-memory corpus (always available)
  3. Reciprocal Rank Fusion of both result lists
  4. Filter by requested doc_ids (scope to specific docs if needed)

alpha = 0.0 → pure BM25  |  alpha = 1.0 → pure semantic  |  0.5 = hybrid
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.config import settings
from app.services.embedder import embed_text
from app.services.vector_store import RetrievedChunk, query_similar

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# BM25 index (in-process, rebuilt per query from ChromaDB corpus)
# ─────────────────────────────────────────────────────────────────────────────


def _bm25_search(
    query: str,
    corpus: List[Dict[str, Any]],  # list of {chunk_id, text, metadata}
    k: int,
) -> List[tuple[str, float]]:
    """
    Return [(chunk_id, bm25_score), ...] sorted descending.
    Uses rank_bm25.BM25Okapi.
    """
    if not corpus:
        return []

    try:
        from rank_bm25 import BM25Okapi

        tokenised = [doc["text"].lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenised)
        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(
            [(corpus[i]["chunk_id"], float(scores[i])) for i in range(len(corpus))],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]
    except ImportError:
        logger.warning("rank_bm25 not installed — BM25 search unavailable.")
        return []
    except Exception as exc:
        logger.error("BM25 search failed: %s", exc)
        return []


def _reciprocal_rank_fusion(
    semantic_ids: List[str],
    bm25_ids: List[str],
    alpha: float,
    k_rrf: int = 60,
) -> List[tuple[str, float]]:
    """
    Fuse two ranked lists using Reciprocal Rank Fusion.
    alpha weights semantic vs BM25 (0 = BM25 only, 1 = semantic only).
    """
    scores: dict[str, float] = {}

    for rank, cid in enumerate(semantic_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + alpha * (1.0 / (k_rrf + rank))

    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + (1.0 - alpha) * (1.0 / (k_rrf + rank))

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Public async API
# ─────────────────────────────────────────────────────────────────────────────


async def retrieve_chunks(
    query: str,
    k: int = None,
    filter_doc_ids: Optional[List[str]] = None,
    alpha: Optional[float] = None,
) -> List[RetrievedChunk]:
    """
    Hybrid retrieval for *query*.

    Parameters
    ----------
    query:
        Natural-language question or search string.
    k:
        Number of top chunks to return (default from settings).
    filter_doc_ids:
        If provided, restrict search to these document IDs.
    alpha:
        Semantic weight (0–1). Default from settings.hybrid_alpha.

    Returns
    -------
    List[RetrievedChunk] sorted by fused score descending.
    """
    k = k or settings.retrieval_top_k
    alpha = alpha if alpha is not None else settings.hybrid_alpha

    # ── Fast path: skip search if filter_doc_ids is empty or vector store is empty
    if filter_doc_ids == []:
        return []

    try:
        from app.services.vector_store import collection_size
        if await collection_size() == 0:
            return []
    except Exception:
        pass

    # ── Step 1: Semantic search (async, may return [] in degraded mode) ───────
    query_embedding = await embed_text(query)
    semantic_chunks: list[RetrievedChunk] = []

    if query_embedding is not None:
        semantic_chunks = await query_similar(
            embedding=query_embedding,
            k=k * 2,  # over-fetch for fusion
            filter_doc_ids=filter_doc_ids,
        )

    # ── Step 2: BM25 search (sync in thread pool) ─────────────────────────────
    # Build BM25 corpus from semantic results first (fast path),
    # expanding with full collection only when semantic is unavailable
    corpus = [
        {"chunk_id": c.chunk_id, "text": c.text, "metadata": c.metadata}
        for c in semantic_chunks
    ]

    if not corpus:
        # Degraded mode: pull raw docs from ChromaDB for BM25
        try:
            import chromadb
            from app.services.vector_store import _get_collection

            def _fetch_corpus():
                col = _get_collection()
                where = {"doc_id": {"$in": filter_doc_ids}} if filter_doc_ids else None
                results = col.get(where=where, include=["documents", "metadatas"])
                return [
                    {"chunk_id": cid, "text": txt, "metadata": meta}
                    for cid, txt, meta in zip(
                        results.get("ids", []),
                        results.get("documents", []),
                        results.get("metadatas", []),
                    )
                ]

            corpus = await asyncio.to_thread(_fetch_corpus)
        except Exception as exc:
            logger.warning("Could not build BM25 corpus: %s", exc)
            corpus = []

    bm25_results = await asyncio.to_thread(_bm25_search, query, corpus, k * 2)

    # ── Step 3: Fusion ────────────────────────────────────────────────────────
    semantic_ids = [c.chunk_id for c in semantic_chunks]
    bm25_ids = [cid for cid, _ in bm25_results]
    fused = _reciprocal_rank_fusion(semantic_ids, bm25_ids, alpha)[:k]

    # ── Step 4: Resolve to RetrievedChunk objects ─────────────────────────────
    chunk_map = {c.chunk_id: c for c in semantic_chunks}
    corpus_map = {doc["chunk_id"]: doc for doc in corpus}

    result: list[RetrievedChunk] = []
    for cid, fused_score in fused:
        if cid in chunk_map:
            ch = chunk_map[cid]
            ch.similarity = round(fused_score * 10, 4)  # scale for display
            result.append(ch)
        elif cid in corpus_map:
            meta = corpus_map[cid]["metadata"] or {}
            page_str = str(meta.get("page_range", "1-1")).split("-")
            try:
                pr = (int(page_str[0]), int(page_str[1]))
            except Exception:
                pr = (1, 1)
            result.append(RetrievedChunk(
                chunk_id=cid,
                doc_id=str(meta.get("doc_id", "")),
                text=corpus_map[cid]["text"],
                similarity=round(fused_score * 10, 4),
                page_range=pr,
                doc_filename=str(meta.get("original_filename", "")),
                metadata=meta,
            ))

    logger.info(
        "Retrieved %d chunks for query '%s...' (semantic=%d bm25=%d alpha=%.1f)",
        len(result), query[:40], len(semantic_chunks), len(bm25_results), alpha,
    )
    return result
