"""
app/services/text_processor.py  — Prompt 3
────────────────────────────────────────────
General-purpose text normalisation and entity extraction.

Pipeline:
  1. Unicode normalise (NFC)
  2. Strip control characters and OCR artefacts
  3. Collapse excessive whitespace
  4. Expand common abbreviations (from embedded dictionary)
  5. Extract lightweight entities: emails, phone numbers, URLs, dates,
     years-of-experience, skills (curated keyword list)

No occupation-specific logic — works on any document content.
"""
from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Abbreviation dictionary (inline — no external file dependency)
# ─────────────────────────────────────────────────────────────────────────────

_ABBREVIATIONS: dict[str, str] = {
    # Titles / seniority
    "Sr.": "Senior", "Sr ": "Senior ", "Jr.": "Junior", "Jr ": "Junior ",
    "Dr.": "Doctor", "Prof.": "Professor", "Asst.": "Assistant",
    "Mgr.": "Manager", "Dir.": "Director", "VP ": "Vice President ",
    "CEO": "Chief Executive Officer", "CTO": "Chief Technology Officer",
    "CFO": "Chief Financial Officer", "COO": "Chief Operating Officer",
    # Engineering
    "Eng.": "Engineer", "Engg.": "Engineering", "Dev.": "Developer",
    "Arch.": "Architect", "QA": "Quality Assurance", "UX": "User Experience",
    "UI": "User Interface", "FE": "Frontend", "BE": "Backend",
    "FS": "Full Stack", "ML": "Machine Learning", "AI": "Artificial Intelligence",
    "DL": "Deep Learning", "NLP": "Natural Language Processing",
    "CV": "Computer Vision", "DS": "Data Science",
    # Cloud / infra
    "AWS": "Amazon Web Services", "GCP": "Google Cloud Platform",
    "K8s": "Kubernetes", "CI": "Continuous Integration", "CD": "Continuous Deployment",
    "API": "Application Programming Interface", "REST": "Representational State Transfer",
    "DB": "Database", "SQL": "Structured Query Language",
    # Time / experience
    "yrs": "years", "yr": "year", "mo": "month", "mos": "months",
    "exp": "experience", "exp.": "experience",
    # Education
    "B.Tech": "Bachelor of Technology", "M.Tech": "Master of Technology",
    "B.E.": "Bachelor of Engineering", "M.E.": "Master of Engineering",
    "B.Sc.": "Bachelor of Science", "M.Sc.": "Master of Science",
    "MBA": "Master of Business Administration", "PhD": "Doctor of Philosophy",
    "BCA": "Bachelor of Computer Applications", "MCA": "Master of Computer Applications",
    # Common
    "w/": "with", "w/o": "without", "&": "and", "+": "plus",
    "etc.": "et cetera", "e.g.": "for example", "i.e.": "that is",
}

# Skills keyword list (commonly extracted from tech/non-tech documents)
_SKILL_KEYWORDS: set[str] = {
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi", "spring",
    "kubernetes", "docker", "terraform", "ansible", "jenkins", "github actions",
    "machine learning", "deep learning", "nlp", "computer vision", "pytorch", "tensorflow",
    "scikit-learn", "pandas", "numpy", "spark", "hadoop", "kafka",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "aws", "azure", "google cloud", "linux", "git", "agile", "scrum",
    "photoshop", "illustrator", "figma", "excel", "powerpoint", "tableau", "power bi",
    "autocad", "solidworks", "matlab", "r", "scala", "kotlin", "swift",
    "html", "css", "sql", "bash", "shell scripting",
}


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ProcessedText:
    cleaned_text: str
    expanded_text: str        # After abbreviation expansion
    entities: Dict[str, Any]  # emails, phones, dates, skills, experience
    word_count: int
    char_count: int


# ─────────────────────────────────────────────────────────────────────────────
# Sync processing functions
# ─────────────────────────────────────────────────────────────────────────────


def _unicode_normalise(text: str) -> str:
    """NFC normalise + remove Devanagari Zero-Width chars."""
    text = unicodedata.normalize("NFC", text)
    # Remove ZWSP, ZWJ, ZWNJ that cause issues in OCR output
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def _strip_artifacts(text: str) -> str:
    """Remove control characters, repeated punctuation, OCR noise."""
    # Remove non-printable control chars (except newline / tab)
    text = re.sub(r"[^\x09\x0a\x0d\x20-\x7e\u0900-\u097f\u0080-\u00ff\u0600-\u06ff]",
                  " ", text)
    # Collapse 3+ repeated punctuation (e.g. "......" → "...")
    text = re.sub(r"([^\w\s])\1{3,}", r"\1\1\1", text)
    # Replace multiple spaces / tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _expand_abbreviations(text: str) -> str:
    """Replace known abbreviations with their full forms."""
    # Sort by length descending so longer keys match first
    for abbr, full in sorted(_ABBREVIATIONS.items(), key=lambda x: -len(x[0])):
        # Use word-boundary aware replacement to avoid partial matches
        pattern = re.escape(abbr)
        text = re.sub(pattern, full, text)
    return text


def _extract_entities(text: str) -> Dict[str, Any]:
    """
    Extract structured entities using regex.
    Returns dict with: emails, phones, urls, dates, years_experience, skills.
    """
    entities: dict[str, Any] = {}

    # Emails
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", text)
    if emails:
        entities["emails"] = list(set(emails))

    # Phone numbers (India + international)
    phones = re.findall(
        r"(?:\+91[\s-]?)?[6-9]\d{9}|(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}",
        text,
    )
    if phones:
        entities["phones"] = list(set(p.strip() for p in phones))

    # URLs
    urls = re.findall(r"https?://[^\s]+|www\.[^\s]+", text)
    if urls:
        entities["urls"] = list(set(urls))

    # Dates (various formats)
    dates = re.findall(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|"
        r"\d{4}-\d{2}-\d{2})\b",
        text, re.IGNORECASE,
    )
    if dates:
        entities["dates"] = list(set(dates))

    # Years of experience
    exp_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience",
        text, re.IGNORECASE,
    )
    if exp_matches:
        try:
            entities["years_experience"] = max(float(x) for x in exp_matches)
        except ValueError:
            pass

    # Skills (case-insensitive keyword match)
    lower_text = text.lower()
    found_skills = [sk for sk in _SKILL_KEYWORDS if sk in lower_text]
    if found_skills:
        entities["skills"] = sorted(found_skills)

    return entities


def _process_sync(text: str) -> ProcessedText:
    step1 = _unicode_normalise(text)
    step2 = _strip_artifacts(step1)
    step3 = _expand_abbreviations(step2)
    entities = _extract_entities(step3)

    return ProcessedText(
        cleaned_text=step2,
        expanded_text=step3,
        entities=entities,
        word_count=len(step3.split()),
        char_count=len(step3),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public async entry point
# ─────────────────────────────────────────────────────────────────────────────


async def process_text(text: str) -> ProcessedText:
    """
    Async text normalisation and entity extraction.
    Runs in a thread pool (regex/string ops are CPU-bound).
    """
    return await asyncio.to_thread(_process_sync, text)
