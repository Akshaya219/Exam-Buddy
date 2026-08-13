"""
app/routers/study.py
────────────────────
Exam Buddy Study endpoints.

Endpoints:
  POST /api/v1/study/quiz        — Generate practice MCQs with explanations
  POST /api/v1/study/flashcards  — Generate interactive flashcard deck
  POST /api/v1/study/guide       — Generate executive study summary & guide
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse

from app.models.schemas import (
    FlashcardRequest,
    FlashcardResponse,
    QuizRequest,
    QuizResponse,
    StudyGuideRequest,
    StudyGuideResponse,
)
from app.services.study_engine import (
    generate_flashcards,
    generate_quiz,
    generate_study_guide,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/study", tags=["Exam Buddy Study Features"])


@router.post(
    "/quiz",
    response_model=QuizResponse,
    summary="Generate practice multiple-choice quiz questions",
)
async def create_quiz(req: QuizRequest) -> JSONResponse:
    try:
        res = await generate_quiz(
            doc_ids=req.doc_ids,
            num_questions=req.num_questions,
            topic=req.topic,
            difficulty=req.difficulty,
        )
        return JSONResponse(content=res.model_dump(mode="json"))
    except Exception as exc:
        logger.exception("Quiz generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quiz generation failed: {exc}",
        )


@router.post(
    "/flashcards",
    response_model=FlashcardResponse,
    summary="Generate concept-definition flashcards",
)
async def create_flashcards(req: FlashcardRequest) -> JSONResponse:
    try:
        res = await generate_flashcards(
            doc_ids=req.doc_ids,
            num_cards=req.num_cards,
            topic=req.topic,
            difficulty=req.difficulty,
        )
        return JSONResponse(content=res.model_dump(mode="json"))
    except Exception as exc:
        logger.exception("Flashcards generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Flashcards generation failed: {exc}",
        )


@router.post(
    "/guide",
    response_model=StudyGuideResponse,
    summary="Generate executive summary study guide",
)
async def create_guide(req: StudyGuideRequest) -> JSONResponse:
    try:
        res = await generate_study_guide(
            doc_ids=req.doc_ids,
            topic=req.topic,
            difficulty=req.difficulty,
        )
        return JSONResponse(content=res.model_dump(mode="json"))
    except Exception as exc:
        logger.exception("Study guide generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Study guide generation failed: {exc}",
        )
