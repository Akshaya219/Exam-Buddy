"""
app/services/chunker.py
────────────────────────
Page-aware document chunking for large documents.

Documents with more than MAX_PAGES_BEFORE_CHUNK pages are split into
overlapping windows of CHUNK_SIZE pages each.  The overlap ensures that
context spanning chunk boundaries is not lost during RAG retrieval.

No actual text is stored here — ChunkMeta records the page range and
estimated token count so callers can lazy-load the text slices later.
"""
from __future__ import annotations

import logging
import math
from typing import List

from app.config import settings
from app.models.schemas import ChunkMeta
from app.utils.helpers import estimate_tokens

logger = logging.getLogger(__name__)

# Overlap between consecutive chunks (pages).
_CHUNK_OVERLAP = 1


def build_chunks(
    doc_id: str,
    text_blocks: List[str],
    total_pages: int,
) -> List[ChunkMeta]:
    """
    Build a list of :class:`ChunkMeta` objects for *doc_id*.

    Parameters
    ----------
    doc_id:
        The document identifier (used to compose chunk IDs).
    text_blocks:
        Per-page/section extracted text strings.  Must have ``len == total_pages``.
    total_pages:
        Total page/section count.

    Returns
    -------
    List[ChunkMeta]
        A single-element list when ``total_pages <= MAX_PAGES_BEFORE_CHUNK``,
        or a multi-chunk list for large documents.
    """
    if total_pages == 0:
        return []

    chunk_size = settings.chunk_size
    threshold = settings.max_pages_before_chunk

    # ── Small document — single "chunk" covering the whole document ───────────
    if total_pages <= threshold:
        full_text = "\n".join(text_blocks)
        return [
            ChunkMeta(
                chunk_id=f"{doc_id}_chunk_01",
                page_range=(1, total_pages),
                estimated_tokens=estimate_tokens(full_text),
                char_count=len(full_text),
            )
        ]

    # ── Large document — sliding window with overlap ──────────────────────────
    chunks: list[ChunkMeta] = []
    step = chunk_size - _CHUNK_OVERLAP
    num_chunks = math.ceil((total_pages - _CHUNK_OVERLAP) / step)
    logger.info(
        "Document '%s' has %d pages — splitting into ~%d chunks (size=%d, overlap=%d).",
        doc_id,
        total_pages,
        num_chunks,
        chunk_size,
        _CHUNK_OVERLAP,
    )

    start = 0  # 0-indexed into text_blocks
    chunk_idx = 1

    while start < total_pages:
        end = min(start + chunk_size, total_pages)  # exclusive
        chunk_text_blocks = text_blocks[start:end]
        chunk_text = "\n".join(chunk_text_blocks)

        chunks.append(
            ChunkMeta(
                chunk_id=f"{doc_id}_chunk_{chunk_idx:02d}",
                page_range=(start + 1, end),   # 1-indexed, inclusive
                estimated_tokens=estimate_tokens(chunk_text),
                char_count=len(chunk_text),
            )
        )
        chunk_idx += 1
        start += step

        # Break if we've covered all pages
        if end == total_pages:
            break

    return chunks
