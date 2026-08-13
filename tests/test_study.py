"""
tests/test_study.py — Unit & Integration tests for Exam Buddy Study Features
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest


class TestPPTXExtractor:
    def test_pptx_validation(self, tmp_path: Path):
        """Test validator probe for PPTX files."""
        from app.services.validator import _probe_pptx
        from pptx import Presentation

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = "Test Slide Title"
        pptx_path = tmp_path / "test.pptx"
        prs.save(str(pptx_path))

        # Should not raise exception
        _probe_pptx(pptx_path)

    def test_pptx_text_extraction(self, tmp_path: Path):
        """Test _extract_pptx returns slide-by-slide text blocks."""
        from app.services.extractor import _extract_pptx
        from pptx import Presentation

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = "Introduction to AI"
        pptx_path = tmp_path / "lecture.pptx"
        prs.save(str(pptx_path))

        res = _extract_pptx(pptx_path)
        assert res.pages == 1
        assert "[Slide 1]" in res.text_blocks[0]
        assert "Introduction to AI" in res.text_blocks[0]


class TestStudyEngine:
    async def test_generate_quiz_fallback(self):
        from app.services.study_engine import generate_quiz

        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            quiz = await generate_quiz(topic="Neural Networks", num_questions=2)

        assert quiz.total_questions >= 1
        assert len(quiz.questions) >= 1

    async def test_generate_flashcards_fallback(self):
        from app.services.study_engine import generate_flashcards

        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            deck = await generate_flashcards(topic="Database Systems", num_cards=3)

        assert deck.total_cards >= 1
        assert len(deck.cards) >= 1

    async def test_generate_study_guide_fallback(self):
        from app.services.study_engine import generate_study_guide

        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            guide = await generate_study_guide(topic="Operating Systems")

        assert guide.title
        assert guide.summary


class TestStudyRouter:
    async def test_quiz_endpoint(self, client):
        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            resp = await client.post("/api/v1/study/quiz", json={"topic": "Math", "num_questions": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert "questions" in data

    async def test_flashcards_endpoint(self, client):
        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            resp = await client.post("/api/v1/study/flashcards", json={"topic": "Physics", "num_cards": 4})
        assert resp.status_code == 200
        data = resp.json()
        assert "cards" in data

    async def test_study_guide_endpoint(self, client):
        with patch("app.services.study_engine.retrieve_chunks", new=AsyncMock(return_value=[])):
            resp = await client.post("/api/v1/study/guide", json={"topic": "Chemistry"})
        assert resp.status_code == 200
        data = resp.json()
        assert "summary" in data
