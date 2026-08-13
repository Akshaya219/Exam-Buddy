"""
LLM generation layer via Ollama.

Features:
- Async streaming and non-streaming generation
- Auto-detects installed Ollama models if target model tag differs
- Configurable temperature / top_p / max_tokens / repeat_penalty
- 30-second timeout with friendly fallback for greetings & documents
- Fallback mode when Ollama is offline
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import AsyncGenerator, List, Optional

from app.config import settings
from app.services.prompt_builder import BuiltPrompt
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


# ─────────────────────────────────────────────────────────────────────────────
# Response model
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class LLMResponse:
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    mode: str = "llm"   # "llm" | "fallback"
    retrieved_sources: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback behavior (when Ollama is offline or model loading)
# ─────────────────────────────────────────────────────────────────────────────

_GREETINGS = {"hi", "hello", "hey", "greetings", "hi there", "hello there", "who are you", "what is your name"}


def _build_fallback(chunks: List[RetrievedChunk], question: str) -> LLMResponse:
    """
    When Ollama is unavailable, return a helpful friendly message or the top chunk.
    """
    q_clean = question.strip().lower()

    if not chunks:
        if any(g in q_clean for g in _GREETINGS) or len(q_clean) <= 10:
            answer = (
                "Hello. I can help with study questions and document-based Q&A.\n\n"
                "Ollama is currently loading or offline. To enable full LLM responses, "
                "run `ollama serve` and pull the configured model."
            )
        else:
            answer = (
                "Fallback mode: the LLM model is currently offline or loading, "
                "and no matching study document excerpts were found.\n\n"
                "To enable general AI chat, start Ollama (`ollama serve`). "
                "Or attach lecture slides/notes to search their contents!"
            )
    else:
        top = chunks[0]
        answer = (
            f"Fallback mode: LLM model unavailable. Showing top relevant excerpt "
            f"(relevance: {top.similarity:.0%}):\n\n"
            f"**From {top.doc_filename or top.doc_id} "
            f"(pages {top.page_range[0]}–{top.page_range[1]}):**\n\n"
            f"{top.text[:800].strip()}"
        )

    return LLMResponse(
        answer=answer,
        model="fallback/bm25",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        latency_seconds=0.0,
        mode="fallback",
        retrieved_sources=[c.doc_filename or c.doc_id for c in chunks[:3]],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model auto-resolver
# ─────────────────────────────────────────────────────────────────────────────


async def _resolve_model(client: Any) -> str:
    """Resolve target LLM model or auto-fallback to any available installed Ollama LLM model."""
    target = settings.ollama_llm_model
    try:
        models_resp = await client.list()
        raw_models = getattr(models_resp, "models", [])
        if isinstance(models_resp, dict):
            raw_models = models_resp.get("models", [])

        installed_names: list[str] = []
        for m in raw_models:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if not name and isinstance(m, dict):
                name = m.get("model") or m.get("name")
            if name:
                installed_names.append(str(name))

        if not installed_names:
            return target

        # 1. Exact match first
        for name in installed_names:
            if target == name:
                return name

        # 2. Prefix / substring match
        for name in installed_names:
            if target in name or name.startswith(target.split(":")[0]):
                return name

        # Filter out embedding models
        llm_models = [n for n in installed_names if "embed" not in n.lower()]
        if llm_models:
            logger.info("Target model '%s' not found. Auto-selected '%s'.", target, llm_models[0])
            return llm_models[0]

        return installed_names[0]
    except Exception as exc:
        logger.debug("Model list check failed: %s", exc)
        return target


# ─────────────────────────────────────────────────────────────────────────────
# Ollama generation (async)
# ─────────────────────────────────────────────────────────────────────────────


def _extract_chunk_content(chunk: Any) -> str:
    """Extract content string safely whether chunk is dict or Pydantic ChatResponse object."""
    if isinstance(chunk, dict):
        msg = chunk.get("message", {})
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "")
        return str(getattr(msg, "content", "") or "")
    msg = getattr(chunk, "message", None)
    if msg:
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "")
        return str(getattr(msg, "content", "") or "")
    return ""


async def _collect_stream(stream_resp: Any) -> str:
    tokens = []
    async for chunk in stream_resp:
        content = _extract_chunk_content(chunk)
        if content:
            tokens.append(content)
    return "".join(tokens).strip()


async def generate_answer(
    prompt: BuiltPrompt,
    retrieved_chunks: List[RetrievedChunk],
) -> LLMResponse:
    """
    Generate an answer using Ollama.
    Falls back gracefully if Ollama is offline or times out.
    """
    import time

    try:
        import ollama

        client = ollama.AsyncClient(host=settings.ollama_base_url)
        model_to_use = await _resolve_model(client)

        max_predict = 100 if not retrieved_chunks else settings.llm_max_tokens
        num_ctx = 1024 if not retrieved_chunks else 2048

        start = time.monotonic()
        stream_resp = await client.chat(
            model=model_to_use,
            messages=[
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            options={
                "temperature": settings.llm_temperature,
                "top_p": settings.llm_top_p,
                "num_ctx": num_ctx,
                "num_predict": max_predict,
                "repeat_penalty": settings.llm_repeat_penalty,
            },
            keep_alive="10m",
            stream=True,
        )

        answer_text = await asyncio.wait_for(_collect_stream(stream_resp), timeout=settings.ollama_timeout_seconds)
        latency = time.monotonic() - start

        if not answer_text:
            return _build_fallback(retrieved_chunks, prompt.user)

        p_tok = _estimate_tokens(prompt.system + " " + prompt.user)
        c_tok = _estimate_tokens(answer_text)

        return LLMResponse(
            answer=answer_text,
            model=model_to_use,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_seconds=round(latency, 3),
            mode="llm",
            retrieved_sources=[c.doc_filename or c.doc_id for c in retrieved_chunks[:3]],
        )

    except asyncio.TimeoutError:
        logger.warning("Ollama generation timed out after %ds — using fallback.", settings.ollama_timeout_seconds)
        return _build_fallback(retrieved_chunks, prompt.user)
    except Exception as exc:
        logger.warning("Ollama generation unavailable (%s) — using fallback.", exc)
        return _build_fallback(retrieved_chunks, prompt.user)


async def stream_answer(
    prompt: BuiltPrompt,
) -> AsyncGenerator[str, None]:
    """Streaming generation — yields text tokens as they arrive."""
    try:
        import ollama

        client = ollama.AsyncClient(host=settings.ollama_base_url)
        model_to_use = await _resolve_model(client)

        async for chunk in await client.chat(
            model=model_to_use,
            messages=[
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            options={
                "temperature": settings.llm_temperature,
                "top_p": settings.llm_top_p,
                "num_predict": settings.llm_max_tokens,
                "repeat_penalty": settings.llm_repeat_penalty,
            },
            stream=True,
        ):
            token = _extract_chunk_content(chunk)
            if token:
                yield token

    except Exception as exc:
        logger.warning("Streaming failed (%s) — yielding fallback.", exc)
        yield "Ollama is currently offline. Start `ollama serve` to enable full streaming."
