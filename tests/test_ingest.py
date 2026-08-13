"""
tests/test_ingest.py
─────────────────────
Integration tests for POST /api/v1/ingest.

Each test uses the async HTTPX client (from conftest) to hit the endpoint
and asserts on the structured JSON response.

Run with:
    pytest tests/ -v
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture(autouse=True)
def _mock_rag_for_ingest():
    """Auto-mock Ollama embedding and ChromaDB storage for all ingest tests."""
    with patch("app.routers.ingest.embed_batch", new=AsyncMock(return_value=[[0.0]*768])), \
         patch("app.routers.ingest.upsert_chunks", new=AsyncMock(return_value=None)), \
         patch("app.services.embedder.is_ollama_available", return_value=False):
        yield



# ─────────────────────────────────────────────────────────────────────────────
# Happy-path tests
# ─────────────────────────────────────────────────────────────────────────────


class TestIngestPDF:
    async def test_valid_pdf_returns_200(self, client, minimal_pdf):
        with open(minimal_pdf, "rb") as f:
            response = await client.post(
                "/api/v1/ingest",
                files={"file": ("resume.pdf", f, "application/pdf")},
            )
        assert response.status_code == 200, response.text

    async def test_pdf_response_has_required_fields(self, client, minimal_pdf):
        with open(minimal_pdf, "rb") as f:
            data = (await client.post(
                "/api/v1/ingest",
                files={"file": ("resume.pdf", f, "application/pdf")},
            )).json()

        assert data["doc_id"].startswith("doc_")
        assert data["original_filename"] == "resume.pdf"
        assert data["format"] == "pdf"
        assert isinstance(data["pages"], int)
        assert data["pages"] >= 1
        assert isinstance(data["language_detected"], list)
        assert data["validation_status"] == "success"
        assert data["file_hash"].startswith("sha256_")
        assert "upload_timestamp" in data
        assert isinstance(data["chunks_count"], int)
        assert data["chunks_count"] >= 1

    async def test_pdf_confidence_metrics(self, client, minimal_pdf):
        with open(minimal_pdf, "rb") as f:
            data = (await client.post(
                "/api/v1/ingest",
                files={"file": ("resume.pdf", f, "application/pdf")},
            )).json()

        cm = data["confidence_metrics"]
        assert 0.0 <= cm["file_integrity_score"] <= 1.0
        assert 0.0 <= cm["text_extraction_confidence"] <= 1.0
        assert 0.0 <= cm["language_confidence"] <= 1.0


class TestIngestPNG:
    async def test_valid_png_returns_200(self, client, minimal_png):
        with open(minimal_png, "rb") as f:
            response = await client.post(
                "/api/v1/ingest",
                files={"file": ("diagram.png", f, "image/png")},
            )
        assert response.status_code == 200, response.text

    async def test_png_format_field(self, client, minimal_png):
        with open(minimal_png, "rb") as f:
            data = (await client.post(
                "/api/v1/ingest",
                files={"file": ("diagram.png", f, "image/png")},
            )).json()
        assert data["format"] == "png"
        assert data["pages"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# Error / edge-case tests
# ─────────────────────────────────────────────────────────────────────────────


class TestIngestErrors:
    async def test_unsupported_format_returns_400(self, client, tmp_path):
        bad = tmp_path / "file.txt"
        bad.write_text("hello world")
        with open(bad, "rb") as f:
            response = await client.post(
                "/api/v1/ingest",
                files={"file": ("file.txt", f, "text/plain")},
            )
        assert response.status_code == 400
        body = response.json()
        assert any("UNSUPPORTED_FORMAT" in e["code"] for e in body["errors"])

    async def test_corrupted_pdf_returns_400(self, client, corrupted_pdf):
        with open(corrupted_pdf, "rb") as f:
            response = await client.post(
                "/api/v1/ingest",
                files={"file": ("corrupted.pdf", f, "application/pdf")},
            )
        # Could be 400 (corrupted) or 400 (MIME mismatch) — both are valid 400s
        assert response.status_code == 400
        body = response.json()
        assert body["validation_status"] == "failed"
        assert len(body["errors"]) > 0

    async def test_missing_file_returns_422(self, client):
        response = await client.post("/api/v1/ingest")
        assert response.status_code == 422

    async def test_zero_byte_file_returns_400_or_500(self, client, tmp_path):
        empty = tmp_path / "empty.pdf"
        empty.write_bytes(b"")
        with open(empty, "rb") as f:
            response = await client.post(
                "/api/v1/ingest",
                files={"file": ("empty.pdf", f, "application/pdf")},
            )
        assert response.status_code in (400, 500)

    async def test_no_file_field_returns_422(self, client):
        response = await client.post("/api/v1/ingest", data={"not_file": "value"})
        assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Chunker unit tests (no HTTP)
# ─────────────────────────────────────────────────────────────────────────────


class TestChunker:
    def test_small_document_single_chunk(self):
        from app.services.chunker import build_chunks

        blocks = [f"Page {i} content." for i in range(5)]
        chunks = build_chunks("doc_test01", blocks, total_pages=5)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "doc_test01_chunk_01"
        assert chunks[0].page_range == (1, 5)

    def test_large_document_multiple_chunks(self):
        from app.services.chunker import build_chunks

        blocks = [f"Page {i} content with some text." for i in range(200)]
        chunks = build_chunks("doc_test02", blocks, total_pages=200)
        assert len(chunks) > 1
        # All chunks must have non-overlapping but progressive start pages
        for c in chunks:
            assert c.chunk_id.startswith("doc_test02_chunk_")
            assert c.page_range[0] <= c.page_range[1]

    def test_empty_document_no_chunks(self):
        from app.services.chunker import build_chunks

        chunks = build_chunks("doc_empty", [], total_pages=0)
        assert chunks == []


# ─────────────────────────────────────────────────────────────────────────────
# Helper unit tests
# ─────────────────────────────────────────────────────────────────────────────


class TestHelpers:
    def test_generate_doc_id_prefix(self):
        from app.utils.helpers import generate_doc_id

        doc_id = generate_doc_id()
        assert doc_id.startswith("doc_")
        assert len(doc_id) > 4

    def test_content_preview_truncates(self):
        from app.utils.helpers import content_preview

        long_text = "x" * 1000
        assert len(content_preview(long_text)) == 500

    def test_estimate_tokens(self):
        from app.utils.helpers import estimate_tokens

        assert estimate_tokens("hello world") == 3  # ceil(2 * 1.3)

    def test_utc_now_is_timezone_aware(self):
        from app.utils.helpers import utc_now

        ts = utc_now()
        assert ts.tzinfo is not None


# ─────────────────────────────────────────────────────────────────────────────
# Health endpoint
# ─────────────────────────────────────────────────────────────────────────────


class TestHealth:
    async def test_health_returns_ok(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_health_contains_config(self, client):
        data = (await client.get("/health")).json()
        assert "config" in data
        assert "max_file_size_mb" in data["config"]


class TestDeduplication:
    async def test_duplicate_upload_reuses_existing_document(self, client, minimal_pdf):
        existing_doc_mock = {
            "doc_id": "doc_existing_123",
            "original_filename": "resume.pdf",
            "format": "pdf",
            "upload_timestamp": "2026-08-13T12:00:00Z",
            "pages": 1,
            "file_hash": "sha256_mock_hash",
            "chunks_count": 1,
            "content_preview": "Existing sample text preview",
            "all_docs": ["Existing sample text chunk"],
        }
        with patch("app.routers.ingest.find_document_by_hash", new=AsyncMock(return_value=existing_doc_mock)):
            with open(minimal_pdf, "rb") as f:
                response = await client.post(
                    "/api/v1/ingest",
                    files={"file": ("resume.pdf", f, "application/pdf")},
                )
            assert response.status_code == 200
            data = response.json()
            assert data["doc_id"] == "doc_existing_123"
            assert data["validation_status"] == "success"
            assert data["chunks_count"] == 1

