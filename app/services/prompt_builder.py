"""
RAG prompt assembly for document Q&A.

Builds a structured prompt that:
  1. Defines the assistant's role (document expert)
  2. Injects retrieved chunk context with source attribution
  3. Appends the user's question
  4. Enforces token budget (input 2K + context 3K + output 3K = 8K)
    5. Produces clear, grounded responses

Token estimation: word_count × 1.3 (GPT-style approximation).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from app.config import settings
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ─────────────────────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a study assistant focused on accurate document-grounded answers.

Your task is to answer the student's question accurately, clearly, and concisely using the retrieved study materials (slides, notes, textbooks) below.

Rules:
- Base your answer strictly on the provided study context when answering document-specific questions.
- Reference slide numbers or page numbers when helpful (e.g., [Slide 3] or Page 5).
- Explain complex concepts simply with clear bullet points.
- Keep responses concise and structured."""

GENERAL_SYSTEM_PROMPT = """You are a study assistant.

Provide helpful, encouraging, and clear explanations for students preparing for exams or reviewing study materials."""

_CONTEXT_HEADER = "=== RETRIEVED DOCUMENT EXCERPTS ==="
_CONTEXT_FOOTER = "=== END OF EXCERPTS ==="
_QUESTION_HEADER = "=== USER QUESTION ==="


# ─────────────────────────────────────────────────────────────────────────────
# Token budget helper
# ─────────────────────────────────────────────────────────────────────────────


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def _truncate_to_budget(text: str, max_tokens: int) -> str:
    words = text.split()
    budget_words = int(max_tokens / 1.3)
    if len(words) <= budget_words:
        return text
    return " ".join(words[:budget_words]) + "\n[...truncated for context budget...]"


# ─────────────────────────────────────────────────────────────────────────────
# Prompt dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class BuiltPrompt:
    system: str
    user: str
    context_chunks_used: int
    estimated_tokens: int
    truncated: bool


# ─────────────────────────────────────────────────────────────────────────────
# Builder
# ─────────────────────────────────────────────────────────────────────────────


def build_qa_prompt(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    max_context_tokens: int = None,
    chat_history: Optional[List[Any]] = None,
) -> BuiltPrompt:
    """
    Assemble the full RAG prompt for Llama 3.1 / Qwen 2.5.

    Parameters
    ----------
    question:
        The user's natural-language question.
    retrieved_chunks:
        Ordered list of retrieved document chunks (most relevant first).
    max_context_tokens:
        Maximum tokens to use for the context section.
        Defaults to ``settings.max_context_tokens``.
    chat_history:
        Optional previous conversation turns for multi-turn conversational context.
    """
    max_ctx = max_context_tokens or settings.max_context_tokens

    # Reserve budget: total 8K − system (~200) − question (~100) − output (~1K)
    context_budget = max_ctx
    context_parts: list[str] = []
    tokens_used = 0
    truncated = False

    for i, chunk in enumerate(retrieved_chunks, start=1):
        source_label = (
            f"[Source {i}: {chunk.doc_filename or chunk.doc_id}"
            f", pages {chunk.page_range[0]}–{chunk.page_range[1]},"
            f" relevance {chunk.similarity:.2f}]"
        )
        chunk_text = f"{source_label}\n{chunk.text.strip()}"
        chunk_tokens = _estimate_tokens(chunk_text)

        if tokens_used + chunk_tokens > context_budget:
            # Try to fit a truncated version
            remaining = context_budget - tokens_used
            if remaining > 50:  # at least 50 tokens worth adding
                chunk_text = _truncate_to_budget(chunk_text, remaining)
                context_parts.append(chunk_text)
                tokens_used += _estimate_tokens(chunk_text)
            truncated = True
            break

        context_parts.append(chunk_text)
        tokens_used += chunk_tokens

    # Format chat history if provided
    history_text = ""
    if chat_history:
        # Take last 6 messages (3 conversation turns) for budget efficiency
        recent_history = chat_history[-6:]
        formatted_turns = []
        for msg in recent_history:
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "user")
            content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else "")
            if role and content:
                formatted_turns.append(f"{role.capitalize()}: {content}")
        if formatted_turns:
            history_text = "=== PREVIOUS CONVERSATION HISTORY ===\n" + "\n".join(formatted_turns) + "\n=== END OF CONVERSATION HISTORY ===\n\n"

    if context_parts:
        system_prompt = RAG_SYSTEM_PROMPT
        context_body = "\n\n".join(context_parts)
        user_message = (
            f"{history_text}"
            f"{_CONTEXT_HEADER}\n\n"
            f"{context_body}\n\n"
            f"{_CONTEXT_FOOTER}\n\n"
            f"{_QUESTION_HEADER}\n"
            f"{question}\n\n"
            "Please answer the question based on the excerpts and conversation history above."
        )
    else:
        system_prompt = GENERAL_SYSTEM_PROMPT
        user_message = f"{history_text}{question}" if history_text else question

    total_tokens = _estimate_tokens(system_prompt) + _estimate_tokens(user_message)

    logger.debug(
        "Prompt built: %d chunks, ~%d tokens, truncated=%s",
        len(context_parts), total_tokens, truncated,
    )

    return BuiltPrompt(
        system=system_prompt,
        user=user_message,
        context_chunks_used=len(context_parts),
        estimated_tokens=total_tokens,
        truncated=truncated,
    )
