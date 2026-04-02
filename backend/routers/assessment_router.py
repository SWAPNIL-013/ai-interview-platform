"""
routers/assessment_router.py — Technical Assessment Engine.

Fixes in this version:
  - Session row only committed AFTER question is confirmed retrieved (not before)
  - SQLite + ChromaDB writes only happen AFTER LLM evaluation succeeds
  - Difficulty defaults to "easy" (not "beginner") consistent with DSA dataset
  - Prompt trimming applied for Ollama to prevent timeouts
"""

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from loguru import logger
import datetime

from backend.db.database import get_db
from backend.models.candidate import Candidate, CandidateSession
from backend.models.assessment import AssessmentAttempt
from backend.rag.assessment_rag import retrieve_question, evaluate_answer, get_hint
from backend.rag.memory_rag import store_candidate_memory
from backend.services.adaptive_difficulty import calculate_next_difficulty, get_topic_query_for_session
from backend.schemas.schemas import (
    AssessmentStartRequest, AssessmentStartResponse,
    AnswerSubmitRequest, AnswerSubmitResponse,
)

router = APIRouter(prefix="/assessment", tags=["Technical Assessment"])

# Valid difficulty values — must match DSA dataset
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def _get_candidate_or_404(email: str, db: Session) -> Candidate:
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail=f"Candidate '{email}' not found. Register first.")
    return candidate


def _safe_difficulty(diff: str) -> str:
    """Ensure difficulty is always a valid DSA level — fixes legacy 'beginner' values."""
    d = (diff or "easy").lower()
    return d if d in VALID_DIFFICULTIES else "easy"


def _get_recent_stats(candidate_email: str, db: Session, n: int = 3):
    attempts = (
        db.query(AssessmentAttempt)
        .filter(AssessmentAttempt.candidate_id == candidate_email)
        .order_by(AssessmentAttempt.submitted_at.desc())
        .limit(n).all()
    )
    return [a.score for a in attempts], [a.is_correct for a in attempts]


@router.post("/start", response_model=AssessmentStartResponse)
async def start_assessment(
    request: AssessmentStartRequest,
    db:      Session = Depends(get_db),
):
    """
    Start a new session:
    1. Retrieve question first (no DB write yet)
    2. Only create session row AFTER question confirmed
    """
    candidate   = _get_candidate_or_404(request.candidate_email, db)
    difficulty  = _safe_difficulty(candidate.current_difficulty)

    # Already-asked IDs — exclude from retrieval
    asked_ids = [
        a.question_id for a in
        db.query(AssessmentAttempt)
        .filter(AssessmentAttempt.candidate_id == request.candidate_email)
        .all()
    ]

    topic_query = (
        request.topic_preference
        or get_topic_query_for_session(request.candidate_email, difficulty, use_weak_topics=True)
    )

    # ── Retrieve question BEFORE touching DB ──────────────────────────────
    question = retrieve_question(
        difficulty=difficulty,
        topic_query=topic_query,
        exclude_ids=asked_ids,
    )

    # Fallback: try other difficulties if current level is exhausted
    if not question:
        for fallback in ["easy", "medium", "hard"]:
            if fallback != difficulty:
                question = retrieve_question(fallback, topic_query, asked_ids)
                if question:
                    logger.info(f"Fallback difficulty used: {fallback}")
                    difficulty = fallback
                    break

    if not question:
        raise HTTPException(
            status_code=404,
            detail="All questions at this difficulty have been answered. Great job! Reset your history to restart."
        )

    # ── Only now create the session row ──────────────────────────────────
    session = CandidateSession(
        candidate_id=candidate.id,
        session_type="technical",
        started_at=datetime.datetime.utcnow(),
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    logger.info(f"Session {session.id} started | {request.candidate_email} | Q:{question['id']} | diff:{difficulty}")

    return AssessmentStartResponse(
        session_id=session.id,
        question_id=question["id"],
        title=question["title"],
        question=question["question"],
        difficulty=question["difficulty"],
        tags=question["tags"],
        example=question.get("example"),
        hint=question["hints"][0] if question.get("hints") else None,
    )


@router.post("/answer", response_model=AnswerSubmitResponse)
async def submit_answer(
    request: AnswerSubmitRequest,
    db:      Session = Depends(get_db),
):
    """
    Submit answer:
    1. Run LLM evaluation (may take 30-180s on Ollama)
    2. ONLY IF successful: save to SQLite + ChromaDB
    3. Calculate next difficulty
    Data is never saved if LLM call fails.
    """
    candidate = _get_candidate_or_404(request.candidate_email, db)

    # ── Step 1: LLM evaluation (no DB write yet) ──────────────────────────
    logger.info(f"Evaluating answer | Q:{request.question_id} | candidate:{request.candidate_email}")

    try:
        eval_result = evaluate_answer(
            question_id=request.question_id,
            candidate_answer=request.answer,
            hints_used=request.hints_used,
        )
    except Exception as e:
        logger.error(f"LLM evaluation failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"LLM evaluation failed: {str(e)}. "
                   "If using Ollama, try increasing OLLAMA_TIMEOUT in .env or use a smaller model."
        )

    if "error" in eval_result:
        raise HTTPException(status_code=404, detail=eval_result["error"])

    score      = float(eval_result.get("score", 5.0))
    is_correct = bool(eval_result.get("is_correct", False))
    feedback   = eval_result.get("feedback", "")

    # ── Step 2: Save to DB only after successful eval ─────────────────────
    from backend.rag.assessment_rag import load_dsa_questions
    all_q  = {q["id"]: q for q in load_dsa_questions()}
    q_data = all_q.get(request.question_id, {})

    # Save attempt to SQLite
    attempt = AssessmentAttempt(
        candidate_id=request.candidate_email,
        session_id=request.session_id,
        question_id=request.question_id,
        question_text=q_data.get("question", "")[:1000],
        difficulty=q_data.get("difficulty", "easy"),
        tags=",".join(q_data.get("tags", [])),
        candidate_answer=request.answer[:2000],
        score=score,
        feedback=feedback[:1000],
        hints_used=request.hints_used,
        is_correct=is_correct,
    )
    db.add(attempt)

    # Save to candidate memory in ChromaDB
    try:
        store_candidate_memory(
            candidate_email=request.candidate_email,
            question_id=request.question_id,
            question_text=q_data.get("question", ""),
            difficulty=q_data.get("difficulty", "easy"),
            tags=q_data.get("tags", []),
            answer=request.answer,
            score=score,
            feedback=feedback,
            is_correct=is_correct,
        )
    except Exception as e:
        logger.warning(f"ChromaDB memory store failed (non-fatal): {e}")

    # ── Step 3: Update adaptive difficulty ────────────────────────────────
    recent_scores, recent_correct = _get_recent_stats(request.candidate_email, db, n=3)
    recent_scores  = recent_scores  + [score]
    recent_correct = recent_correct + [is_correct]

    new_difficulty, diff_reason = calculate_next_difficulty(
        current_difficulty=_safe_difficulty(candidate.current_difficulty),
        recent_scores=recent_scores,
        recent_correct=recent_correct,
    )

    candidate.current_difficulty = new_difficulty
    candidate.total_sessions     = (candidate.total_sessions or 0) + 1
    n = candidate.total_sessions
    candidate.avg_score = (((candidate.avg_score or 0.0) * (n - 1)) + score) / n

    db.commit()

    logger.info(f"Answer saved | {request.candidate_email} | score={score} | correct={is_correct} | next_diff={new_difficulty}")

    return AnswerSubmitResponse(
        score=score,
        is_correct=is_correct,
        feedback=feedback,
        strengths=eval_result.get("strengths", []),
        weaknesses=eval_result.get("weaknesses", []),
        optimal_approach=eval_result.get("optimal_approach"),
        next_difficulty=new_difficulty,
        difficulty_change_reason=diff_reason,
        communication_eval=None,  # removed auto comm-eval to cut Ollama load
    )


@router.get("/hint")
async def get_question_hint(
    question_id: str = Query(...),
    hint_level:  int = Query(default=1, ge=1, le=3),
):
    hint_text = get_hint(question_id, hint_level)
    return {"question_id": question_id, "hint_level": hint_level, "hint": hint_text}
