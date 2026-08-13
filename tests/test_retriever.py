"""tests/test_retriever.py — Prompt 5 unit tests."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.services.vector_store import RetrievedChunk


def _make_chunk(chunk_id: str, text: str, similarity: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc_test",
        text=text,
        similarity=similarity,
        page_range=(1, 1),
        doc_filename="test.pdf",
        metadata={},
    )


class TestBM25Search:
    def test_bm25_returns_results(self):
        pytest.importorskip("rank_bm25", reason="rank-bm25 not installed")
        from app.services.retriever import _bm25_search

        corpus = [
            {"chunk_id": "c1", "text": "machine learning python deep learning", "metadata": {}},
            {"chunk_id": "c2", "text": "cooking recipes baking bread", "metadata": {}},
            {"chunk_id": "c3", "text": "python data science machine learning", "metadata": {}},
        ]
        results = _bm25_search("machine learning", corpus, k=2)
        assert len(results) == 2
        ids = [r[0] for r in results]
        # "c1" and "c3" should rank higher than "c2"
        assert "c2" not in ids

    def test_bm25_empty_corpus(self):
        pytest.importorskip("rank_bm25", reason="rank-bm25 not installed")
        from app.services.retriever import _bm25_search

        results = _bm25_search("anything", [], k=5)
        assert results == []

    def test_bm25_returns_sorted_descending(self):
        pytest.importorskip("rank_bm25", reason="rank-bm25 not installed")
        from app.services.retriever import _bm25_search

        corpus = [
            {"chunk_id": "a", "text": "python", "metadata": {}},
            {"chunk_id": "b", "text": "python python python", "metadata": {}},
        ]
        results = _bm25_search("python", corpus, k=2)
        scores = [r[1] for r in results]
        assert scores[0] >= scores[1]


class TestRRFFusion:
    def test_fusion_combines_both_lists(self):
        from app.services.retriever import _reciprocal_rank_fusion

        semantic = ["c1", "c2", "c3"]
        bm25 = ["c3", "c1", "c4"]
        fused = _reciprocal_rank_fusion(semantic, bm25, alpha=0.5)
        ids = [f[0] for f in fused]
        # c1 and c3 appear in both → should rank high
        assert "c1" in ids
        assert "c3" in ids

    def test_fusion_alpha_0_is_bm25_only(self):
        from app.services.retriever import _reciprocal_rank_fusion

        semantic = ["s1", "s2"]
        bm25 = ["b1", "b2"]
        fused = _reciprocal_rank_fusion(semantic, bm25, alpha=0.0)
        ids = [f[0] for f in fused]
        # With alpha=0, semantic contributes nothing
        assert "b1" in ids[:2]

    def test_fusion_alpha_1_is_semantic_only(self):
        from app.services.retriever import _reciprocal_rank_fusion

        semantic = ["s1", "s2"]
        bm25 = ["b1", "b2"]
        fused = _reciprocal_rank_fusion(semantic, bm25, alpha=1.0)
        ids = [f[0] for f in fused]
        assert "s1" in ids[:2]


class TestHybridRetrieval:
    async def test_retrieve_chunks_returns_list(self):
        from app.services.retriever import retrieve_chunks

        with patch("app.services.retriever.embed_text", new=AsyncMock(return_value=None)), \
             patch("app.services.retriever.query_similar", new=AsyncMock(return_value=[])):
            results = await retrieve_chunks("what is this document about?")

        assert isinstance(results, list)

    async def test_retrieve_with_mock_semantic(self):
        from app.services.retriever import retrieve_chunks

        dummy_embed = [0.1] * 768
        chunks = [_make_chunk("c1", "machine learning algorithms", 0.9)]

        with patch("app.services.retriever.embed_text", new=AsyncMock(return_value=dummy_embed)), \
             patch("app.services.retriever.query_similar", new=AsyncMock(return_value=chunks)):
            results = await retrieve_chunks("machine learning", k=3)

        assert len(results) <= 3
