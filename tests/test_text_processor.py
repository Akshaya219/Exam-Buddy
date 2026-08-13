"""tests/test_text_processor.py — Prompt 3 unit tests."""
from __future__ import annotations

import pytest


class TestUnicodeNormalisation:
    def test_nfc_normalisation(self):
        from app.services.text_processor import _unicode_normalise

        # NFD composed char → NFC
        nfd = "cafe\u0301"   # e + combining accent
        result = _unicode_normalise(nfd)
        assert result == "café"

    def test_removes_zero_width_chars(self):
        from app.services.text_processor import _unicode_normalise

        text = "hello\u200bworld\u200c!"
        result = _unicode_normalise(text)
        assert "\u200b" not in result
        assert "\u200c" not in result
        assert "hello" in result and "world" in result


class TestArtifactStripping:
    def test_collapses_multiple_spaces(self):
        from app.services.text_processor import _strip_artifacts

        result = _strip_artifacts("hello   world")
        assert result == "hello world"

    def test_strips_control_characters(self):
        from app.services.text_processor import _strip_artifacts

        result = _strip_artifacts("hello\x01\x02world")
        assert "\x01" not in result
        assert "\x02" not in result

    def test_collapses_repeated_punctuation(self):
        from app.services.text_processor import _strip_artifacts

        result = _strip_artifacts("wait......!!!")
        # Should collapse runs > 3
        assert len([c for c in result if c == "."]) <= 3


class TestAbbreviationExpansion:
    def test_expands_senior(self):
        from app.services.text_processor import _expand_abbreviations

        result = _expand_abbreviations("Sr. Software Engineer")
        assert "Senior" in result

    def test_expands_machine_learning(self):
        from app.services.text_processor import _expand_abbreviations

        result = _expand_abbreviations("Expert in ML and DL")
        assert "Machine Learning" in result
        assert "Deep Learning" in result

    def test_expands_years_abbreviation(self):
        from app.services.text_processor import _expand_abbreviations

        result = _expand_abbreviations("5 yrs exp")
        assert "years" in result.lower()
        assert "experience" in result.lower()

    def test_expands_cloud_providers(self):
        from app.services.text_processor import _expand_abbreviations

        result = _expand_abbreviations("AWS and GCP experience")
        assert "Amazon Web Services" in result
        assert "Google Cloud Platform" in result


class TestEntityExtraction:
    def test_extracts_email(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("Contact: john@example.com")
        assert "emails" in entities
        assert "john@example.com" in entities["emails"]

    def test_extracts_years_experience(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("10 years of experience in software development")
        assert "years_experience" in entities
        assert entities["years_experience"] == 10.0

    def test_extracts_skills(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("Proficient in Python, Docker, and PostgreSQL")
        assert "skills" in entities
        assert "python" in entities["skills"]
        assert "docker" in entities["skills"]

    def test_extracts_phone(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("Call me at 9876543210")
        assert "phones" in entities

    def test_extracts_url(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("Portfolio: https://github.com/johndoe")
        assert "urls" in entities
        assert any("github.com" in u for u in entities["urls"])

    def test_no_entities_empty_text(self):
        from app.services.text_processor import _extract_entities

        entities = _extract_entities("")
        assert entities == {} or all(v == [] or v == {} for v in entities.values())


class TestAsyncProcessText:
    async def test_process_text_returns_processed_text(self):
        from app.services.text_processor import process_text

        result = await process_text("Sr. Dev with 5 yrs exp in ML")
        assert result.cleaned_text
        assert result.word_count > 0
        assert result.char_count > 0

    async def test_process_text_entity_extraction(self):
        from app.services.text_processor import process_text

        result = await process_text("Reach me at test@email.com, Python and AWS expert")
        assert "emails" in result.entities
        assert "skills" in result.entities
