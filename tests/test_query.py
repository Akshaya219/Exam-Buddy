"""Integration tests for POST /api/v1/query."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.services.vector_store import RetrievedChunk


def _mock_chunk():
    return RetrievedChunk(
        chunk_id="c_test_01",
        doc_id="doc_test",
        text="This is a RAG document Q&A system that uses a local language model.",
        similarity=0.92,
        page_range=(1, 1),
        doc_filename="test_doc.pdf",
        metadata={},
    )


class TestQueryEndpoint:
    async def test_query_returns_200_with_mocks(self, client, mock_chroma, mock_llm):
        with patch("app.routers.query.retrieve_chunks",
                   new=AsyncMock(return_value=[_mock_chunk()])), \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):

            resp = await client.post("/api/v1/query", json={
                "question": "What is this system?",
                "top_k": 3,
                "alpha": 0.5,
                "stream": False,
            })

        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "confidence_score" in data
        assert "sources" in data

    async def test_query_response_has_required_fields(self, client, mock_chroma, mock_llm):
        with patch("app.routers.query.retrieve_chunks",
                   new=AsyncMock(return_value=[_mock_chunk()])), \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):

            resp = await client.post("/api/v1/query", json={
                "question": "Summarise the document."
            })

        assert resp.status_code == 200
        data = resp.json()
        required = ["question", "answer", "confidence_score", "confidence_interval",
                    "flagged_for_review", "signal_breakdown", "sources",
                    "retrieval_mode", "latency_seconds", "timestamp"]
        for field in required:
            assert field in data, f"Missing field: {field}"

    async def test_query_no_docs_returns_fallback(self, client, mock_chroma, mock_llm):
        """When no chunks found, answer is still returned (fallback mode)."""
        with patch("app.routers.query.retrieve_chunks",
                   new=AsyncMock(return_value=[])), \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):

            resp = await client.post("/api/v1/query", json={
                "question": "What documents do you have?"
            })

        assert resp.status_code == 200

    async def test_query_validation_empty_question(self, client):
        resp = await client.post("/api/v1/query", json={"question": ""})
        assert resp.status_code == 422

    async def test_query_validation_too_long(self, client):
        resp = await client.post("/api/v1/query", json={"question": "x" * 3000})
        assert resp.status_code == 422

    async def test_query_with_chat_history(self, client, mock_chroma, mock_llm):
        with patch("app.routers.query.retrieve_chunks",
                   new=AsyncMock(return_value=[_mock_chunk()])) as mock_retrieve, \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):

            resp = await client.post("/api/v1/query", json={
                "question": "How does it work?",
                "chat_history": [
                    {"role": "user", "content": "What is photosystem II?"},
                    {"role": "assistant", "content": "Photosystem II is a protein complex in plants."}
                ],
            })

        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        # Check that retrieve_chunks was called with reformulated search query
        mock_retrieve.assert_called_once()
        query_arg = mock_retrieve.call_args.kwargs.get("query") or mock_retrieve.call_args.args[0]
        assert "Photosystem II" in query_arg


class TestDocumentEndpoints:
    async def test_list_documents_returns_200(self, client):
        with patch("app.routers.query.list_documents", new=AsyncMock(return_value=[])), \
             patch("app.routers.query.collection_size", new=AsyncMock(return_value=0)):
            resp = await client.get("/api/v1/query/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert "documents" in data
        assert "total" in data

    async def test_delete_nonexistent_doc_returns_404(self, client):
        with patch("app.routers.query.delete_document", new=AsyncMock(return_value=0)):
            resp = await client.delete("/api/v1/query/documents/doc_nonexistent")
        assert resp.status_code == 404

    async def test_metrics_returns_200(self, client):
        with patch("app.routers.query.list_documents", new=AsyncMock(return_value=[])), \
             patch("app.routers.query.collection_size", new=AsyncMock(return_value=0)), \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):
            resp = await client.get("/api/v1/query/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "ollama_available" in data
        assert "total_documents" in data


class TestJobQueue:
    async def test_async_query_returns_job_id(self, client, mock_chroma, mock_llm):
        with patch("app.routers.query.retrieve_chunks",
                   new=AsyncMock(return_value=[])), \
             patch("app.routers.query.is_ollama_available_async", new=AsyncMock(return_value=False)):

            resp = await client.post("/api/v1/query/async", json={
                "question": "What is in the document?"
            })

        assert resp.status_code == 202
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "queued"

    async def test_poll_nonexistent_job_returns_404(self, client):
        resp = await client.get("/api/v1/query/jobs/job_doesnotexist")
        assert resp.status_code == 404
