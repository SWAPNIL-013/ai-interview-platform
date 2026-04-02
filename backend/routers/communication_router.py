"""
routers/communication_router.py — Voice + text communication evaluation.

POST /communication/evaluate-voice  — upload audio → Whisper → LLM eval
POST /communication/evaluate        — text-based evaluation
POST /communication/behavioral      — STAR method evaluation
GET  /communication/history         — all past assessments
GET  /communication/question        — get a generated spoken question
"""

import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from loguru import logger
from pydantic import BaseModel
from typing import Optional

from backend.db.database import get_db
from backend.models.score_tracking import CommunicationAssessment, ServiceScore
from backend.services.communication_eval import (
    evaluate_communication, evaluate_behavioral_answer,
    generate_interview_question,
)
from backend.utils.llm_factory import transcribe_audio
from backend.schemas.schemas import CommunicationEvalRequest, CommunicationEvalResponse

router = APIRouter(prefix="/communication", tags=["Communication Evaluation"])


class BehavioralRequest(BaseModel):
    question:        str
    answer:          str
    candidate_email: Optional[str] = None


def _save_comm_score(db: Session, candidate_email: str, result: dict,
                     transcript: str, context: str, mode: str):
    """Persist communication assessment to DB + unified score tracker."""
    if not candidate_email:
        return

    overall = float(result.get("overall_score", 0))

    # Save detailed assessment
    db.add(CommunicationAssessment(
        candidate_email=candidate_email,
        assessment_mode=mode,
        transcript=transcript[:3000],
        context=context,
        grammar_score=result.get("grammar_score", 0),
        clarity_score=result.get("clarity_score", 0),
        confidence_score=result.get("confidence_score", 0),
        technical_articulation_score=result.get("technical_articulation_score", 0),
        conciseness_score=result.get("conciseness_score", 0),
        overall_score=overall,
        feedback=result.get("overall_feedback", ""),
    ))

    # Save to unified score tracker
    prev_count = db.query(ServiceScore).filter(
        ServiceScore.candidate_email == candidate_email,
        ServiceScore.service_type == "communication",
    ).count()

    last = db.query(ServiceScore).filter(
        ServiceScore.candidate_email == candidate_email,
        ServiceScore.service_type == "communication",
    ).order_by(ServiceScore.created_at.desc()).first()

    is_improvement = 1 if (last and overall * 10 > last.score) else 0

    db.add(ServiceScore(
        candidate_email=candidate_email,
        service_type="communication",
        score=overall * 10,        # normalise 0-10 → 0-100
        raw_score=overall,
        label=f"{mode.title()} — {context[:60]}",
        details=json.dumps({
            "grammar":               result.get("grammar_score"),
            "clarity":               result.get("clarity_score"),
            "confidence":            result.get("confidence_score"),
            "technical_articulation": result.get("technical_articulation_score"),
            "conciseness":           result.get("conciseness_score"),
            "filler_words":          result.get("filler_words_detected", []),
            "mode":                  mode,
        }),
        is_improvement=is_improvement,
        session_number=prev_count + 1,
    ))
    db.commit()


# ── Voice Evaluation ──────────────────────────────────────────────────────────

@router.post("/evaluate-voice")
async def evaluate_voice(
    audio:           UploadFile = File(..., description="Audio file (WebM, MP3, WAV, OGG)"),
    candidate_email: str        = Form(...),
    context:         str        = Form(default="technical interview answer"),
    db:              Session    = Depends(get_db),
):
    """
    Voice interview assessment pipeline:
    1. Receive recorded audio from browser
    2. Transcribe with OpenAI Whisper
    3. Evaluate transcript with LLM
    4. Save scores + return full evaluation
    """
    try:
        audio_bytes = await audio.read()
        if len(audio_bytes) < 1000:
            raise HTTPException(status_code=400, detail="Audio too short. Please record at least 5 seconds.")

        # Step 1: Transcribe
        transcript = transcribe_audio(audio_bytes, filename=audio.filename or "recording.webm")
        if not transcript or len(transcript.strip()) < 10:
            raise HTTPException(status_code=400, detail="Could not transcribe audio. Please speak clearly and try again.")

        # Step 2: Evaluate
        result = evaluate_communication(transcript, context)
        result["transcript"] = transcript
        result["mode"] = "voice"

        # Step 3: Save
        _save_comm_score(db, candidate_email, result, transcript, context, "voice")

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Voice eval error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Text Evaluation ───────────────────────────────────────────────────────────

@router.post("/evaluate", response_model=CommunicationEvalResponse)
async def evaluate_text(
    request: CommunicationEvalRequest,
    candidate_email: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Text-based communication evaluation."""
    try:
        result = evaluate_communication(request.text, request.context)
        if candidate_email:
            _save_comm_score(db, candidate_email, result, request.text, request.context, "text")
        return CommunicationEvalResponse(**result)
    except Exception as e:
        logger.error(f"Communication eval error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Behavioral ────────────────────────────────────────────────────────────────

@router.post("/behavioral")
async def evaluate_behavioral(
    request: BehavioralRequest,
    db: Session = Depends(get_db),
):
    """Evaluate a STAR-method behavioral interview answer."""
    try:
        result = evaluate_behavioral_answer(request.question, request.answer)
        if request.candidate_email:
            overall = float(result.get("overall_score", 0))
            prev_count = db.query(ServiceScore).filter(
                ServiceScore.candidate_email == request.candidate_email,
                ServiceScore.service_type == "communication",
            ).count()
            db.add(ServiceScore(
                candidate_email=request.candidate_email,
                service_type="communication",
                score=overall * 10,
                raw_score=overall,
                label=f"Behavioral — {request.question[:60]}",
                details=json.dumps(result),
                session_number=prev_count + 1,
            ))
            db.commit()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Generated Question ────────────────────────────────────────────────────────

@router.get("/question")
async def get_question(
    topic:      str = Query(default="general"),
    difficulty: str = Query(default="medium"),
):
    """Generate a fresh interview question for voice practice."""
    question = generate_interview_question(topic, difficulty)
    return {"question": question, "topic": topic, "difficulty": difficulty}


# ── History ───────────────────────────────────────────────────────────────────

@router.get("/history")
async def comm_history(
    email: str = Query(...),
    db:    Session = Depends(get_db),
):
    """Return all past communication assessments for a candidate."""
    rows = db.query(CommunicationAssessment).filter(
        CommunicationAssessment.candidate_email == email
    ).order_by(CommunicationAssessment.assessed_at.desc()).all()

    return [
        {
            "id":              r.id,
            "mode":            r.assessment_mode,
            "context":         r.context,
            "overall_score":   r.overall_score,
            "grammar_score":   r.grammar_score,
            "clarity_score":   r.clarity_score,
            "confidence_score": r.confidence_score,
            "feedback":        r.feedback,
            "assessed_at":     r.assessed_at.isoformat(),
        }
        for r in rows
    ]
