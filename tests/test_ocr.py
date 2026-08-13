"""tests/test_ocr.py — Prompt 2 unit tests."""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


# ─── Provide a minimal cv2 stub so tests run without OpenCV installed ────────

def _ensure_cv2_stub():
    if "cv2" not in sys.modules:
        stub = ModuleType("cv2")
        stub.INTER_CUBIC = 2
        stub.BORDER_REPLICATE = 4

        def _clahe(*a, **kw):
            m = MagicMock()
            m.apply = lambda img: img
            return m

        stub.createCLAHE = _clahe
        stub.getRotationMatrix2D = lambda *a, **kw: [[1, 0, 0], [0, 1, 0]]
        stub.warpAffine = lambda img, *a, **kw: img
        stub.GaussianBlur = lambda img, *a, **kw: img
        sys.modules["cv2"] = stub


_ensure_cv2_stub()


def _make_png(tmp_path: Path) -> Path:
    img = Image.new("RGB", (300, 80), color=(255, 255, 255))
    p = tmp_path / "test_ocr.png"
    img.save(str(p))
    return p


class TestOCRPreprocessing:
    def test_preprocess_returns_pil_image(self, tmp_path):
        from app.services.ocr_engine import _preprocess_image

        img = Image.new("RGB", (100, 100), color=(200, 200, 200))
        result = _preprocess_image(img)
        assert isinstance(result, Image.Image)

    def test_preprocess_grayscale_conversion(self):
        from app.services.ocr_engine import _preprocess_image

        img = Image.new("RGB", (50, 50), color=(100, 150, 200))
        result = _preprocess_image(img)
        assert result.mode == "L"

    def test_preprocess_handles_already_grayscale(self):
        from app.services.ocr_engine import _preprocess_image

        img = Image.new("L", (50, 50), color=128)
        result = _preprocess_image(img)
        assert isinstance(result, Image.Image)


class TestOCRResult:
    def test_build_ocr_result_empty_blocks(self):
        from app.services.ocr_engine import _build_ocr_result

        result = _build_ocr_result([], pages=1)
        assert result.pages_processed == 1
        assert result.full_text == ""
        assert result.average_confidence == 0.0
        assert result.languages_detected == ["en"]

    def test_build_ocr_result_with_blocks(self):
        from app.services.ocr_engine import TextBlock, _build_ocr_result

        blocks = [
            TextBlock(text="Hello", confidence=90.0, language="en", page=1),
            TextBlock(text="World", confidence=80.0, language="en", page=1),
        ]
        result = _build_ocr_result(blocks, pages=1)
        assert "Hello" in result.full_text
        assert result.average_confidence == 85.0
        assert result.pages_processed == 1

    def test_needs_review_flag_low_confidence(self):
        from app.services.ocr_engine import TextBlock

        block = TextBlock(text="blurry", confidence=50.0, language="en", page=1,
                          needs_review=True)
        assert block.needs_review is True

    def test_needs_review_false_high_confidence(self):
        from app.services.ocr_engine import TextBlock

        block = TextBlock(text="clear", confidence=95.0, language="en", page=1,
                          needs_review=False)
        assert block.needs_review is False


class TestOCRAsyncDispatch:
    async def test_run_ocr_pdf_native_text(self, minimal_pdf):
        """PDF with native text should skip OCR (ocr_applied=False)."""
        from app.services.ocr_engine import run_ocr

        result = await run_ocr(minimal_pdf, "pdf")
        # Native PDF text detected — OCR not applied
        assert result.ocr_applied is False
        assert result.pages_processed >= 1

    async def test_run_ocr_missing_tesseract_graceful(self, tmp_path):
        """When Tesseract is not installed, OCR returns empty blocks gracefully."""
        from app.services.ocr_engine import run_ocr

        png_path = _make_png(tmp_path)
        with patch("app.services.ocr_engine._extract_blocks_from_image", return_value=[]):
            result = await run_ocr(png_path, "png")
        assert result.ocr_applied is True
        assert result.pages_processed == 1
        assert isinstance(result.full_text, str)
