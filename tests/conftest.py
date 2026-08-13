"""
tests/conftest.py  (extended)
───────────────────────────────
Shared pytest fixtures including mocked Ollama, ChromaDB, and RAG services.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app


# ─────────────────────────────────────────────────────────────────────────────
# HTTP client
# ─────────────────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


# ─────────────────────────────────────────────────────────────────────────────
# File fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def minimal_pdf(tmp_path: Path) -> Path:
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 44 >>\nstream\n"
        b"BT /F1 12 Tf 100 700 Td (Hello AntiGravity) Tj ET\n"
        b"endstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"0000000360 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n441\n%%EOF\n"
    )
    p = tmp_path / "test.pdf"
    p.write_bytes(pdf_bytes)
    return p


@pytest.fixture
def minimal_png(tmp_path: Path) -> Path:
    def _make_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat_data = zlib.compress(b"\x00\xFF\xFF\xFF")
    png = (
        signature
        + _make_chunk(b"IHDR", ihdr_data)
        + _make_chunk(b"IDAT", idat_data)
        + _make_chunk(b"IEND", b"")
    )
    p = tmp_path / "test.png"
    p.write_bytes(png)
    return p


@pytest.fixture
def corrupted_pdf(tmp_path: Path) -> Path:
    p = tmp_path / "corrupted.pdf"
    p.write_bytes(b"\x00\x01\x02\x03 NOT A REAL PDF")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Mock fixtures for RAG services
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_embed():
    """Mock Ollama embedder — returns a 768-dim zero vector."""
    dummy = [0.0] * 768
    with patch("app.services.embedder._embed_single", new=AsyncMock(return_value=dummy)):
        with patch("app.services.embedder.embed_text", new=AsyncMock(return_value=dummy)):
            with patch("app.services.embedder.embed_batch",
                       new=AsyncMock(return_value=[[0.0] * 768])):
                yield dummy


@pytest.fixture
def mock_chroma():
    """Mock ChromaDB — upsert/query/list are no-ops."""
    with patch("app.services.vector_store.upsert_chunks", new=AsyncMock(return_value=None)):
        with patch("app.services.vector_store.query_similar", new=AsyncMock(return_value=[])):
            with patch("app.services.vector_store.list_documents", new=AsyncMock(return_value=[])):
                with patch("app.services.vector_store.collection_size",
                           new=AsyncMock(return_value=0)):
                    yield


@pytest.fixture
def mock_llm():
    """Mock LLM service — returns a canned answer."""
    from app.services.llm_service import LLMResponse
    canned = LLMResponse(
        answer="This is a test answer from the mocked LLM.",
        model="mock/llama",
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        latency_seconds=0.1,
        mode="llm",
        retrieved_sources=[],
    )
    with patch("app.services.llm_service.generate_answer", new=AsyncMock(return_value=canned)):
        yield canned
