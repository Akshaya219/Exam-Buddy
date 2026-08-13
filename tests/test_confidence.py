"""tests/test_confidence.py — Prompt 7 unit tests."""
from __future__ import annotations

import pytest

from app.services.vector_store import RetrievedChunk


def _chunk(text: str, sim: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1", doc_id="d1", text=text,
        similarity=sim, page_range=(1, 1),
        doc_filename="doc.pdf", metadata={},
    )


class TestRetrievalScore:
    def test_perfect_similarity(self):
        from app.services.confidence_scorer import _retrieval_score
        chunks = [_chunk("text", 1.0), _chunk("text", 1.0)]
        assert _retrieval_score(chunks) == 100.0

    def test_zero_similarity(self):
        from app.services.confidence_scorer import _retrieval_score
        chunks = [_chunk("text", 0.0)]
        assert _retrieval_score(chunks) == 0.0

    def test_empty_chunks(self):
        from app.services.confidence_scorer import _retrieval_score
        assert _retrieval_score([]) == 0.0

    def test_top_3_averaged(self):
        from app.services.confidence_scorer import _retrieval_score
        chunks = [_chunk("a", 1.0), _chunk("b", 0.5), _chunk("c", 0.0), _chunk("d", 0.9)]
        score = _retrieval_score(chunks)
        # Only top 3 averaged: (1.0 + 0.5 + 0.0) / 3 = 0.5 → 50%
        assert abs(score - 50.0) < 1.0


class TestLLMQualityScore:
    def test_fallback_mode_returns_low(self):
        from app.services.confidence_scorer import _llm_quality_score
        assert _llm_quality_score("anything", "fallback") == 20.0

    def test_short_answer_penalised(self):
        from app.services.confidence_scorer import _llm_quality_score
        score = _llm_quality_score("I don't know.", "llm")
        assert score < 50.0

    def test_long_answer_rewarded(self):
        from app.services.confidence_scorer import _llm_quality_score
        long_ans = "The document discusses " + "important topics " * 20
        score = _llm_quality_score(long_ans, "llm")
        assert score >= 75.0

    def test_uncertainty_language_penalised(self):
        from app.services.confidence_scorer import _llm_quality_score
        score = _llm_quality_score(
            "I cannot answer this question based on the provided context.", "llm"
        )
        assert score < 60.0


class TestEntityCoverage:
    def test_full_coverage(self):
        from app.services.confidence_scorer import _entity_coverage_score
        chunks = [_chunk("machine learning python", 0.9)]
        score = _entity_coverage_score("machine learning python", chunks)
        assert score == 100.0

    def test_zero_coverage(self):
        from app.services.confidence_scorer import _entity_coverage_score
        chunks = [_chunk("cooking recipes", 0.5)]
        score = _entity_coverage_score("machine learning algorithms", chunks)
        assert score == 0.0

    def test_no_keywords_neutral(self):
        from app.services.confidence_scorer import _entity_coverage_score
        score = _entity_coverage_score("is the in of", [])
        assert score == 70.0  # neutral for stopwords-only query


class TestComputeConfidence:
    def test_basic_composite_score(self):
        from app.services.confidence_scorer import compute_confidence

        chunks = [_chunk("The document talks about Python and machine learning.", 0.85)]
        result = compute_confidence(
            chunks=chunks,
            answer="Python is a programming language used in ML.",
            retrieval_mode="hybrid",
            ocr_confidence=90.0,
            query="What is Python used for?",
        )
        assert 0.0 <= result.score <= 100.0
        assert result.interval > 0.0
        assert isinstance(result.flagged_for_review, bool)
        assert "Confidence" in result.explanation

    def test_flagged_when_score_low(self):
        from app.services.confidence_scorer import compute_confidence

        chunks = [_chunk("irrelevant text about cooking", 0.01)]
        result = compute_confidence(
            chunks=chunks,
            answer="⚠️ AI model unavailable.",
            retrieval_mode="fallback",
            ocr_confidence=40.0,
            query="machine learning model architecture",
        )
        assert result.flagged_for_review is True

    def test_signal_breakdown_has_all_keys(self):
        from app.services.confidence_scorer import compute_confidence

        result = compute_confidence(
            chunks=[_chunk("some text", 0.7)],
            answer="Here is a detailed explanation of the topic.",
            retrieval_mode="semantic",
        )
        bd = result.signal_breakdown
        assert "retrieval_quality" in bd
        assert "llm_quality" in bd
        assert "ocr_quality" in bd
        assert "entity_coverage" in bd
