"""
app/services/vector_store.py  — Prompt 4
──────────────────────────────────────────
ChromaDB wrapper for document chunk storage and retrieval.

Collections:
  - document_chunks  : each chunk from every ingested document

Public interface:
  - upsert_chunks(doc_id, chunks, embeddings, metadata)
  - query_similar(embedding, k, filter_doc_ids)
  - delete_document(doc_id)
  - list_documents()
  - get_chunk_by_id(chunk_id)
  - collection_size()

All ChromaDB I/O is run in a thread pool (chromadb is not async-native).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "document_chunks"


# ─────────────────────────────────────────────────────────────────────────────
# Result model
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    similarity: float          # cosine similarity 0–1
    page_range: tuple          # (start, end) 1-indexed
    doc_filename: str
    metadata: Dict[str, Any]


# ─────────────────────────────────────────────────────────────────────────────
# Singleton client
# ─────────────────────────────────────────────────────────────────────────────

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is not None:
        return _collection

    import chromadb
    from chromadb.config import Settings as ChromaSettings

    persist_path = str(settings.chroma_db_dir)
    Path(persist_path).mkdir(parents=True, exist_ok=True)

    _client = chromadb.PersistentClient(
        path=persist_path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    _collection = _client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info("ChromaDB collection '%s' ready (%d items).", _COLLECTION_NAME, _collection.count())
    return _collection


# ─────────────────────────────────────────────────────────────────────────────
# Sync operations (run in thread pool)
# ─────────────────────────────────────────────────────────────────────────────


def _upsert_sync(
    chunk_ids: List[str],
    texts: List[str],
    embeddings: List[Optional[List[float]]],
    metadatas: List[Dict[str, Any]],
) -> None:
    col = _get_collection()
    # Filter out entries with no embedding (degraded mode — BM25-only later)
    valid_ids, valid_texts, valid_embeds, valid_metas = [], [], [], []
    for cid, txt, emb, meta in zip(chunk_ids, texts, embeddings, metadatas):
        if emb is not None:
            valid_ids.append(cid)
            valid_texts.append(txt)
            valid_embeds.append(emb)
            valid_metas.append(meta)

    if valid_ids:
        col.upsert(
            ids=valid_ids,
            documents=valid_texts,
            embeddings=valid_embeds,
            metadatas=valid_metas,
        )
        logger.info("Upserted %d chunks into ChromaDB.", len(valid_ids))
    else:
        logger.warning("No embeddings available — skipping ChromaDB upsert (degraded mode).")


def _query_sync(
    embedding: List[float],
    k: int,
    filter_doc_ids: Optional[List[str]],
) -> List[RetrievedChunk]:
    col = _get_collection()
    if col.count() == 0:
        return []

    where = {"doc_id": {"$in": filter_doc_ids}} if filter_doc_ids else None
    try:
        results = col.query(
            query_embeddings=[embedding],
            n_results=min(k, col.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        logger.error("ChromaDB query failed: %s", exc)
        return []

    chunks: list[RetrievedChunk] = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        # ChromaDB cosine distance: 0 = identical, 2 = opposite
        similarity = max(0.0, 1.0 - dist / 2.0)
        page_range_raw = meta.get("page_range", "1-1")
        try:
            parts = str(page_range_raw).split("-")
            page_range = (int(parts[0]), int(parts[1]))
        except Exception:
            page_range = (1, 1)

        chunks.append(RetrievedChunk(
            chunk_id=cid,
            doc_id=str(meta.get("doc_id", "")),
            text=doc,
            similarity=round(similarity, 4),
            page_range=page_range,
            doc_filename=str(meta.get("original_filename", "")),
            metadata=meta,
        ))

    return sorted(chunks, key=lambda c: c.similarity, reverse=True)


def _delete_doc_sync(doc_id: str) -> int:
    col = _get_collection()
    try:
        results = col.get(where={"doc_id": doc_id})
        ids_to_delete = results.get("ids", [])
        if ids_to_delete:
            col.delete(ids=ids_to_delete)
            logger.info("Deleted %d chunks for doc_id='%s'.", len(ids_to_delete), doc_id)
        return len(ids_to_delete)
    except Exception as exc:
        logger.error("Failed to delete doc '%s': %s", doc_id, exc)
        return 0


def _list_documents_sync() -> List[Dict[str, Any]]:
    col = _get_collection()
    try:
        results = col.get(include=["metadatas"])
        seen: dict[str, dict] = {}
        for meta in results.get("metadatas", []):
            doc_id = str(meta.get("doc_id", ""))
            if doc_id and doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "original_filename": meta.get("original_filename", ""),
                    "format": meta.get("format", ""),
                    "upload_timestamp": meta.get("upload_timestamp", ""),
                    "pages": meta.get("pages", 0),
                    "file_hash": meta.get("file_hash", ""),
                }
        return list(seen.values())
    except Exception as exc:
        logger.error("Failed to list documents: %s", exc)
        return []


def _find_by_hash_sync(file_hash: str) -> Optional[Dict[str, Any]]:
    col = _get_collection()
    if col.count() == 0:
        return None
    try:
        results = col.get(where={"file_hash": file_hash}, include=["metadatas", "documents"])
        metas = results.get("metadatas", [])
        docs = results.get("documents", [])
        if metas:
            first = metas[0]
            doc_id = str(first.get("doc_id", ""))
            return {
                "doc_id": doc_id,
                "original_filename": first.get("original_filename", ""),
                "format": first.get("format", "pdf"),
                "upload_timestamp": first.get("upload_timestamp", ""),
                "pages": int(first.get("pages", 1)),
                "file_hash": file_hash,
                "chunks_count": len(metas),
                "content_preview": docs[0][:300] if docs else "",
                "all_docs": docs,
            }
        return None
    except Exception as exc:
        logger.debug("Check file_hash in ChromaDB failed: %s", exc)
        return None


def _collection_size_sync() -> int:
    return _get_collection().count()


# ─────────────────────────────────────────────────────────────────────────────
# Public async API
# ─────────────────────────────────────────────────────────────────────────────


async def upsert_chunks(
    chunk_ids: List[str],
    texts: List[str],
    embeddings: List[Optional[List[float]]],
    metadatas: List[Dict[str, Any]],
) -> None:
    """Store document chunks with their embeddings and metadata."""
    await asyncio.to_thread(_upsert_sync, chunk_ids, texts, embeddings, metadatas)


async def find_document_by_hash(file_hash: str) -> Optional[Dict[str, Any]]:
    """Look up an existing document in ChromaDB by its SHA-256 file hash for deduplication."""
    return await asyncio.to_thread(_find_by_hash_sync, file_hash)


async def query_similar(
    embedding: List[float],
    k: int = 5,
    filter_doc_ids: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """Return top-K most similar chunks to *embedding*."""
    return await asyncio.to_thread(_query_sync, embedding, k, filter_doc_ids)


async def delete_document(doc_id: str) -> int:
    """Remove all chunks belonging to *doc_id*. Returns count deleted."""
    return await asyncio.to_thread(_delete_doc_sync, doc_id)


async def list_documents() -> List[Dict[str, Any]]:
    """Return one metadata dict per unique document in the store."""
    return await asyncio.to_thread(_list_documents_sync)


async def collection_size() -> int:
    """Return total number of chunks in the vector store."""
    return await asyncio.to_thread(_collection_size_sync)

