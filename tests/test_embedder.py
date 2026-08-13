"""tests/test_embedder.py — Prompt 4 unit tests."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


class TestEmbedText:
    async def test_returns_none_for_empty_text(self):
        from app.services.embedder import embed_text

        result = await embed_text("")
        assert result is None

    async def test_returns_none_when_ollama_offline(self):
        from app.services.embedder import embed_text

        with patch("app.services.embedder._embed_single",
                   new=AsyncMock(return_value=None)):
            result = await embed_text("some text")
        assert result is None

    async def test_returns_768_dim_vector(self):
        dummy = [0.1] * 768
        with patch("app.services.embedder._embed_single",
                   new=AsyncMock(return_value=dummy)):
            from app.services.embedder import embed_text
            result = await embed_text("test document")
        assert result is not None
        assert len(result) == 768

    async def test_l2_normalised_output(self):
        from app.services.embedder import _l2_normalise
        import math

        vec = [3.0, 4.0]
        norm = _l2_normalise(vec)
        magnitude = math.sqrt(sum(x * x for x in norm))
        assert abs(magnitude - 1.0) < 1e-6


class TestEmbedBatch:
    async def test_batch_same_length_as_input(self):
        dummy = [0.0] * 768

        with patch("app.services.embedder.embed_text",
                   new=AsyncMock(return_value=dummy)):
            from app.services.embedder import embed_batch
            results = await embed_batch(["text1", "text2", "text3"])

        assert len(results) == 3

    async def test_batch_handles_empty_strings(self):
        from app.services.embedder import embed_batch

        results = await embed_batch(["", ""])
        assert all(r is None for r in results)


class TestOllamaAvailability:
    def test_is_ollama_available_offline(self):
        from app.services.embedder import is_ollama_available

        with patch("urllib.request.urlopen", side_effect=Exception("Connection refused")):
            result = is_ollama_available()
        assert result is False

    def test_l2_normalise_zero_vector(self):
        from app.services.embedder import _l2_normalise

        vec = [0.0, 0.0, 0.0]
        result = _l2_normalise(vec)
        assert result == vec  # unchanged
