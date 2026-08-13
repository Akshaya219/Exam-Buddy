"""
app/services/confidence_scorer.py  — Prompt 7
───────────────────────────────────────────────
Multi-signal confidence scoring for document Q&A results.

Signals and weights (configurable via settings):
  - Retrieval quality  40%  — avg cosine similarity of retrieved chunks
  - LLM response       35%  — heuristic quality of LLM output
  - OCR quality        15%  — average Tesseract confidence of source doc
  - Entity coverage    10%  — % of query keywords found in retrieved text

Outputs a composite 0–100 score with:
  - Confidence interval (±N points)
  - Low-confidence flag (<65 by default)
  - Per-signal breakdown
  - Human-readable explanation
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.config import settings
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result model
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ScoredResult:
    score: float                       # 0–100 composite
    interval: float                    # ± margin
    flagged_for_review: bool
    signal_breakdown: Dict[str, float] # per-signal scores (0–100)
    explanation: str
    retrieval_mode: str                # "semantic" | "bm25" | "hybrid" | "fallback"


# ─────────────────────────────────────────────────────────────────────────────
# Individual signal calculators
# ─────────────────────────────────────────────────────────────────────────────


def _retrieval_score(chunks: List[RetrievedChunk]) -> float:
    """Average similarity of top-3 retrieved chunks, scaled to 0–100."""
    if not chunks:
        return 0.0
    top = chunks[:3]
    # similarity is already 0–1 from cosine (or fused score in 0–0.17 range)
    raw = [min(c.similarity, 1.0) for c in top]
    avg = sum(raw) / len(raw)
    return round(avg * 100, 1)


def _llm_quality_score(answer: str, mode: str) -> float:
    """
    Heuristic quality score for the LLM answer:
    - Fallback mode → 20.0
    - Very short (<20 words) → penalised
    - Contains 'I don't know' style phrases → penalised
    - Longer, coherent answer → higher score
    """
    if mode == "fallback":
        return 20.0

    words = answer.split()
    length = len(words)

    # Base score by length
    if length < 10:
        base = 30.0
    elif length < 30:
        base = 55.0
    elif length < 80:
        base = 75.0
    else:
        base = 85.0

    # Penalise uncertainty language
    uncertainty_phrases = [
        "i don't know", "cannot answer", "no information",
        "not available", "unable to", "i'm not sure",
    ]
    lower = answer.lower()
    for phrase in uncertainty_phrases:
        if phrase in lower:
            base -= 15.0
            break

    # Penalise if answer is just "⚠️" warning block
    if answer.strip().startswith("⚠️"):
        base = 20.0

    return round(max(0.0, min(100.0, base)), 1)


def _ocr_quality_score(ocr_confidence: Optional[float]) -> float:
    """Pass through OCR average confidence (already 0–100)."""
    if ocr_confidence is None:
        return 80.0  # assume good if no OCR was needed (native PDF)
    return round(min(100.0, max(0.0, ocr_confidence)), 1)


def _entity_coverage_score(query: str, chunks: List[RetrievedChunk]) -> float:
    """
    % of significant query keywords found in the retrieved chunk texts.
    Stop-words and short words (<3 chars) are ignored.
    """
    _STOPWORDS = {"the", "is", "in", "of", "and", "to", "a", "for", "with",
                  "how", "what", "when", "where", "who", "why", "does", "do",
                  "are", "this", "that", "it", "be", "was", "were", "has"}

    keywords = [
        w.lower() for w in re.findall(r"\b[a-zA-Z]\w+\b", query)
        if len(w) >= 3 and w.lower() not in _STOPWORDS
    ]

    if not keywords:
        return 70.0  # neutral when query has no extractable keywords

    combined_text = " ".join(c.text.lower() for c in chunks)
    found = sum(1 for kw in keywords if kw in combined_text)
    return round((found / len(keywords)) * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Composite scorer
# ─────────────────────────────────────────────────────────────────────────────


def compute_confidence(
    chunks: List[RetrievedChunk],
    answer: str,
    retrieval_mode: str,
    ocr_confidence: Optional[float] = None,
    query: str = "",
) -> ScoredResult:
    """
    Compute the composite confidence score.

    Parameters
    ----------
    chunks:         Retrieved document chunks (ordered by relevance).
    answer:         LLM-generated answer string.
    retrieval_mode: One of "semantic" | "bm25" | "hybrid" | "fallback".
    ocr_confidence: Average Tesseract confidence for the source document (0–100).
    query:          Original user question (used for entity coverage).
    """
    weights = settings.confidence_weights

    ret_score = _retrieval_score(chunks)
    llm_score = _llm_quality_score(answer, retrieval_mode)
    ocr_score = _ocr_quality_score(ocr_confidence)
    ent_score = _entity_coverage_score(query, chunks)

    composite = (
        weights["semantic"] * ret_score
        + weights["llm"] * llm_score
        + weights["ocr"] * ocr_score
        + weights["entity"] * ent_score
    )
    composite = round(min(100.0, max(0.0, composite)), 1)

    # Confidence interval: larger when signals disagree
    signal_values = [ret_score, llm_score, ocr_score, ent_score]
    spread = max(signal_values) - min(signal_values)
    interval = round(max(2.0, spread * 0.08), 1)

    flagged = composite < settings.confidence_flag_threshold

    # Human-readable explanation
    parts = [f"Retrieval: {ret_score:.0f}%", f"LLM: {llm_score:.0f}%",
             f"OCR: {ocr_score:.0f}%", f"Entity coverage: {ent_score:.0f}%"]
    explanation = (
        f"Confidence {composite:.0f}% (±{interval}%). "
        + " | ".join(parts)
        + (" ⚠️ Flagged for review." if flagged else "")
    )

    logger.debug("Confidence scores: ret=%.1f llm=%.1f ocr=%.1f ent=%.1f → %.1f%%",
                 ret_score, llm_score, ocr_score, ent_score, composite)

    return ScoredResult(
        score=composite,
        interval=interval,
        flagged_for_review=flagged,
        signal_breakdown={
            "retrieval_quality": ret_score,
            "llm_quality": llm_score,
            "ocr_quality": ocr_score,
            "entity_coverage": ent_score,
        },
        explanation=explanation,
        retrieval_mode=retrieval_mode,
    )
