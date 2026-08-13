"""
app/services/language_detector.py
────────────────────────────────────
Async language detection using langdetect.

Detects up to 3 probable languages from the first 2 000 characters of
extracted text, returning ISO-639-1 codes sorted by probability.
Falls back to ["und"] (undetermined) on detection failure or empty text.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)

# Minimum character count for reliable detection
_MIN_TEXT_LEN = 20
# Sample size fed to langdetect (avoids processing huge text bodies)
_SAMPLE_SIZE = 2_000


@dataclass
class LanguageDetectionResult:
    languages: List[str]          # ISO-639-1 codes, primary first
    probabilities: List[float]    # Corresponding confidence values
    primary_confidence: float     # Convenience accessor


def _detect_sync(text: str) -> LanguageDetectionResult:
    """Synchronous detection — runs in a thread pool."""
    sample = text.strip()[:_SAMPLE_SIZE]

    if len(sample) < _MIN_TEXT_LEN:
        logger.debug("Text too short for language detection (%d chars).", len(sample))
        return LanguageDetectionResult(
            languages=["und"],
            probabilities=[0.0],
            primary_confidence=0.0,
        )

    try:
        from langdetect import detect_langs
        from langdetect.lang_detect_exception import LangDetectException

        results = detect_langs(sample)
        # results is a list of langdetect.language.Language objects
        # sorted descending by probability
        languages: list[str] = []
        probabilities: list[float] = []

        for r in results[:3]:  # top-3 candidates
            lang_code = str(r.lang)
            # Normalise to ISO-639-1 where possible
            try:
                import langcodes

                tag = langcodes.Language.get(lang_code)
                lang_code = tag.language or lang_code
            except Exception:
                pass
            languages.append(lang_code)
            probabilities.append(round(r.prob, 4))

        return LanguageDetectionResult(
            languages=languages,
            probabilities=probabilities,
            primary_confidence=probabilities[0] if probabilities else 0.0,
        )

    except Exception as exc:
        logger.warning("Language detection failed: %s", exc)
        return LanguageDetectionResult(
            languages=["und"],
            probabilities=[0.0],
            primary_confidence=0.0,
        )


async def detect_languages(text: str) -> LanguageDetectionResult:
    """
    Async language detection.

    Accepts the full extracted text and samples the first
    :data:`_SAMPLE_SIZE` characters for efficiency.
    """
    return await asyncio.to_thread(_detect_sync, text)
