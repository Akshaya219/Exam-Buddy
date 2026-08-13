"""
Async embedding generation via Ollama's nomic-embed-text model.

Features:
- Async batch embedding with configurable concurrency
- 768-dimensional L2-normalised vectors
- Graceful degradation when Ollama is offline (returns None)
- Retry logic with exponential back-off (2 attempts)
"""
from __future__ import annotations

import asyncio
import logging
import math
from typing import List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

_EMBED_DIM = 768   # nomic-embed-text output dimension


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────


def _l2_normalise(vec: List[float]) -> List[float]:
    """Return L2-normalised vector (unit sphere)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


async def _embed_single(text: str, attempt: int = 1) -> Optional[List[float]]:
    """Embed one text string via Ollama REST API."""
    try:
        import ollama

        client = ollama.AsyncClient(host=settings.ollama_base_url)
        # Truncate text to 2000 chars to avoid Ollama context length exceeded (500) errors
        safe_text = text[:2000] if text else ""
        response = await asyncio.wait_for(
            client.embeddings(model=settings.ollama_embed_model, prompt=safe_text),
            timeout=settings.ollama_timeout_seconds,
        )
        vec = response["embedding"]
        return _l2_normalise(vec)
    except asyncio.TimeoutError:
        logger.warning("Embedding timeout (attempt %d) for text[:50]='%s'", attempt, text[:50])
        if attempt < 2:
            await asyncio.sleep(1.0 * attempt)
            return await _embed_single(text, attempt + 1)
        return None
    except Exception as exc:
        if attempt < 2:
            logger.debug("Embedding error (attempt %d): %s — retrying", attempt, exc)
            await asyncio.sleep(1.0)
            return await _embed_single(text, attempt + 1)
        logger.warning(
            "Ollama embedding unavailable: %s. Running in degraded mode (BM25-only).", exc
        )
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


async def embed_text(text: str) -> Optional[List[float]]:
    """
    Generate a 768-dim L2-normalised embedding for *text*.

    Returns ``None`` when Ollama is unavailable (degraded mode).
    """
    if not text.strip():
        return None
    return await _embed_single(text)


async def embed_batch(texts: List[str], max_concurrent: int = 4) -> List[Optional[List[float]]]:
    """
    Embed a list of texts with bounded concurrency to avoid overwhelming Ollama.

    Returns a list of embeddings in the same order as *texts*.
    Entries are ``None`` for failed/empty inputs.
    """
    sem = asyncio.Semaphore(max_concurrent)

    async def _guarded(text: str) -> Optional[List[float]]:
        async with sem:
            return await embed_text(text)

    return await asyncio.gather(*(_guarded(t) for t in texts))


def is_ollama_available() -> bool:
    """Quick synchronous probe: try to reach the Ollama endpoint."""
    try:
        import urllib.request
        url = f"{settings.ollama_base_url}/api/tags"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


async def is_ollama_available_async() -> bool:
    """Run availability probe in a thread to avoid blocking async endpoints."""
    return await asyncio.to_thread(is_ollama_available)
