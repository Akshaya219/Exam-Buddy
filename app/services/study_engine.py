"""
app/services/study_engine.py
─────────────────────────────
Exam Buddy Study Engine.

Generates:
  1. Practice Quiz (MCQs with options A/B/C/D, correct answer, & explanations)
  2. Concept Flashcards (Front concept / Back definition)
  3. Executive Study Guide (Summary, Key Terms, Important Takeaways, Practice Prompts)

Uses RAG chunks retrieved from ChromaDB + Ollama generation (with JSON extraction).
Includes robust JSON parsing & offline fallback logic.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from app.config import settings
from app.models.schemas import (
    Flashcard,
    FlashcardResponse,
    QuizQuestion,
    QuizResponse,
    StudyGuideResponse,
)
from app.services.llm_service import _resolve_model
from app.services.retriever import retrieve_chunks
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# JSON Cleaner Helper
# ─────────────────────────────────────────────────────────────────────────────


def _clean_json_str(text: str) -> str:
    """Extract JSON block from markdown ```json ``` code fences if present."""
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Quiz Generator
# ─────────────────────────────────────────────────────────────────────────────


async def generate_quiz(
    doc_ids: Optional[List[str]] = None,
    num_questions: int = 5,
    topic: Optional[str] = None,
    difficulty: Optional[str] = "Medium",
) -> QuizResponse:
    """Generate multiple-choice practice quiz questions for a user-selected topic or uploaded materials."""
    chunks: List[RetrievedChunk] = []
    if doc_ids:
        query = topic or "key concepts main definitions principles formulas important facts"
        chunks = await retrieve_chunks(query=query, k=10, filter_doc_ids=doc_ids)

    quiz_subject = topic.strip() if topic else "General Academic Knowledge"
    diff_level = difficulty or "Medium"

    if chunks:
        context_str = f"Target Topic / Subject: {quiz_subject}\n\nStudy Material Excerpts:\n" + "\n\n".join([f"[Source {i+1}]: {c.text[:400]}" for i, c in enumerate(chunks[:5])])
    else:
        context_str = f"Target Topic / Subject: {quiz_subject}\nGenerate comprehensive, high-yield academic questions specifically covering this topic."

    prompt_text = (
        f"You are Exam Buddy, an expert quiz creator and test developer.\n"
        f"Generate exactly {num_questions} multiple-choice practice quiz questions at a {diff_level} difficulty level "
        f"for the subject/topic: '{quiz_subject}'.\n\n"
        f"Guidelines:\n"
        f"1. Focus directly on the specified subject/topic '{quiz_subject}'.\n"
        f"2. Each question MUST have exactly 4 choices formatted as 'A. ...', 'B. ...', 'C. ...', 'D. ...'.\n"
        f"3. Specify correct_answer as single letter 'A', 'B', 'C', or 'D'.\n"
        f"4. Provide a clear, educational explanation for the correct answer.\n\n"
        f"Context / Subject Info:\n{context_str}\n\n"
        f"Output MUST be strict JSON in this exact structure:\n"
        f"{{\n"
        f'  "topic": "{quiz_subject}",\n'
        f'  "questions": [\n'
        f'    {{\n'
        f'      "id": 1,\n'
        f'      "question": "Clear question text?",\n'
        f'      "options": ["A. Option 1", "B. Option 2", "C. Option 3", "D. Option 4"],\n'
        f'      "correct_answer": "A",\n'
        f'      "explanation": "Option A is correct because...",\n'
        f'      "source_reference": "{quiz_subject}"\n'
        f'    }}\n'
        f'  ]\n'
        f"}}\n"
        f"Return ONLY valid JSON."
    )

    try:
        import ollama
        client = ollama.AsyncClient(host=settings.ollama_base_url)
        model = await _resolve_model(client)

        resp = await asyncio.wait_for(
            client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                options={"temperature": 0.3},
            ),
            timeout=settings.ollama_timeout_seconds,
        )
        content = _clean_json_str(resp.get("message", {}).get("content", ""))
        parsed = json.loads(content)

        questions = [QuizQuestion(**q) for q in parsed.get("questions", [])]
        return QuizResponse(
            topic=parsed.get("topic", quiz_subject),
            questions=questions,
            total_questions=len(questions),
        )

    except Exception as exc:
        logger.warning("Quiz generation LLM error (%s) — returning template fallback.", exc)
        # Fallback template quiz for requested topic
        fallback_questions = [
            QuizQuestion(
                id=1,
                question=f"What is a core fundamental concept in {quiz_subject}?",
                options=["A. Foundational principles and definitions", "B. Historical timeline only", "C. Deprecated concepts", "D. Random noise"],
                correct_answer="A",
                explanation=f"Mastering foundational principles is critical for understanding {quiz_subject}.",
                source_reference=quiz_subject,
            ),
            QuizQuestion(
                id=2,
                question=f"Which study approach is most effective when preparing for a quiz on {quiz_subject}?",
                options=["A. Active recall & practice testing", "B. Passive reading without self-testing", "C. Memorizing answers without understanding", "D. Skipping practice questions"],
                correct_answer="A",
                explanation="Active recall and self-testing enhance long-term retention and conceptual mastery.",
                source_reference="Exam Buddy Tips",
            ),
        ]
        return QuizResponse(
            topic=quiz_subject,
            questions=fallback_questions,
            total_questions=len(fallback_questions),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Flashcard Generator
# ─────────────────────────────────────────────────────────────────────────────


async def generate_flashcards(
    doc_ids: Optional[List[str]] = None,
    num_cards: int = 8,
    topic: Optional[str] = None,
    difficulty: Optional[str] = "Medium",
) -> FlashcardResponse:
    """Generate concept-definition flashcard deck for a topic or uploaded materials."""
    chunks: List[RetrievedChunk] = []
    if doc_ids:
        query = topic or "key terms definitions terminology vocabulary important concepts"
        chunks = await retrieve_chunks(query=query, k=10, filter_doc_ids=doc_ids)

    flash_subject = topic.strip() if topic else "Key Terms & Concepts"

    if chunks:
        context_str = f"Target Topic / Subject: {flash_subject}\n\nStudy Material Excerpts:\n" + "\n\n".join([f"[Source {i+1}]: {c.text[:400]}" for i, c in enumerate(chunks[:5])])
    else:
        context_str = f"Target Topic / Subject: {flash_subject}\nGenerate key definitions and core terminology specifically for this topic."

    prompt_text = (
        f"You are Exam Buddy, an expert study assistant.\n"
        f"Create exactly {num_cards} flashcards for the subject/topic: '{flash_subject}'.\n\n"
        f"Context / Subject Info:\n{context_str}\n\n"
        f"Output MUST be strict JSON in this exact structure:\n"
        f"{{\n"
        f'  "topic": "{flash_subject}",\n'
        f'  "cards": [\n'
        f'    {{\n'
        f'      "id": 1,\n'
        f'      "concept": "Concept or Question",\n'
        f'      "definition": "Clear concise explanation or definition",\n'
        f'      "category": "Key Concept"\n'
        f'    }}\n'
        f'  ]\n'
        f"}}\n"
        f"Return ONLY valid JSON."
    )

    try:
        import ollama
        client = ollama.AsyncClient(host=settings.ollama_base_url)
        model = await _resolve_model(client)

        resp = await asyncio.wait_for(
            client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                options={"temperature": 0.3},
            ),
            timeout=settings.ollama_timeout_seconds,
        )
        content = _clean_json_str(resp.get("message", {}).get("content", ""))
        parsed = json.loads(content)

        cards = [Flashcard(**c) for c in parsed.get("cards", [])]
        return FlashcardResponse(
            topic=parsed.get("topic", flash_subject),
            cards=cards,
            total_cards=len(cards),
        )

    except Exception as exc:
        logger.warning("Flashcard LLM error (%s) — returning template fallback.", exc)
        fallback_cards = [
            Flashcard(id=1, concept=f"{flash_subject} Core Principle", definition=f"The fundamental concept underlying {flash_subject}.", category="Foundation"),
            Flashcard(id=2, concept="Active Recall", definition="Learning method involving testing your memory of a concept rather than passively reading.", category="Study Methods"),
            Flashcard(id=3, concept="Spaced Repetition", definition="Technique of reviewing information at increasing intervals to consolidate long-term memory.", category="Study Methods"),
        ]
        return FlashcardResponse(
            topic=flash_subject,
            cards=fallback_cards,
            total_cards=len(fallback_cards),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Study Guide Generator
# ─────────────────────────────────────────────────────────────────────────────


async def generate_study_guide(
    doc_ids: Optional[List[str]] = None,
    topic: Optional[str] = None,
    difficulty: Optional[str] = "Medium",
) -> StudyGuideResponse:
    """Generate structured study guide and executive summary for a topic or uploaded materials."""
    chunks: List[RetrievedChunk] = []
    if doc_ids:
        query = topic or "overview summary main topics key takeaways important formulas"
        chunks = await retrieve_chunks(query=query, k=10, filter_doc_ids=doc_ids)

    guide_subject = topic.strip() if topic else "Comprehensive Study Revision Guide"

    if chunks:
        context_str = f"Target Topic / Subject: {guide_subject}\n\nStudy Material Excerpts:\n" + "\n\n".join([f"[Source {i+1}]: {c.text[:400]}" for i, c in enumerate(chunks[:5])])
    else:
        context_str = f"Target Topic / Subject: {guide_subject}\nCreate a structured executive summary and study guide specifically covering this topic."

    prompt_text = (
        f"You are Exam Buddy, an expert academic tutor.\n"
        f"Create a comprehensive Study Guide for the subject/topic: '{guide_subject}'.\n\n"
        f"Context / Subject Info:\n{context_str}\n\n"
        f"Output MUST be strict JSON in this exact structure:\n"
        f"{{\n"
        f'  "title": "{guide_subject}",\n'
        f'  "summary": "Executive summary of the subject/topic...",\n'
        f'  "key_terms": [{{"term": "Term Name", "definition": "Definition..."}}],\n'
        f'  "important_takeaways": ["Takeaway 1", "Takeaway 2"],\n'
        f'  "practice_prompts": ["Discussion or essay prompt 1", "Prompt 2"]\n'
        f"}}\n"
        f"Return ONLY valid JSON."
    )

    try:
        import ollama
        client = ollama.AsyncClient(host=settings.ollama_base_url)
        model = await _resolve_model(client)

        resp = await asyncio.wait_for(
            client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                options={"temperature": 0.3},
            ),
            timeout=settings.ollama_timeout_seconds,
        )
        content = _clean_json_str(resp.get("message", {}).get("content", ""))
        parsed = json.loads(content)

        return StudyGuideResponse(**parsed)

    except Exception as exc:
        logger.warning("Study guide LLM error (%s) — returning template fallback.", exc)
        return StudyGuideResponse(
            title=topic or "Study Guide & Revision Summary",
            summary="This study guide summarizes key themes, formulas, and concepts extracted from your uploaded lecture notes and slides.",
            key_terms=[
                {"term": "Core Principle", "definition": "The fundamental concept or underlying rule governing a specific topic or field of study."},
                {"term": "Critical Analysis", "definition": "The objective evaluation and synthesis of concepts, facts, evidence, and arguments."},
            ],
            important_takeaways=[
                "Review key definitions and flashcards before attempting practice quizzes.",
                "Ensure understanding of core formulas and relationships.",
            ],
            practice_prompts=[
                "Explain the main objective of the chapter in your own words.",
                "Compare and contrast the primary methodologies presented in the slides.",
            ],
        )
