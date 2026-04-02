"""
routers/resume_router.py — Resume upload and direct LLM analysis (no RAG).

POST /resume/upload-and-analyze  — parse file + JD → instant analysis
POST /resume/analyze-text        — re-analyze stored resume against new JD
GET  /resume/history             — all past analyses for a candidate
"""

import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from loguru import logger
from pydantic import BaseModel

from backend.db.database import get_db
from backend.models.candidate import Candidate
from backend.models.score_tracking import ResumeAnalysis, ServiceScore
from backend.services.resume_service import analyze_resume_from_bytes, analyze_resume_direct
from backend.schemas.schemas import ResumeAnalyzeResponse, MessageResponse

router = APIRouter(prefix="/resume", tags=["Resume Screening"])


class ResumeTextAnalyzeRequest(BaseModel):
    candidate_email: str
    jd_text:         str


def _save_resume_score(db: Session, candidate_email: str, result: dict, jd_text: str):
    """Persist analysis to ResumeAnalysis history + unified ServiceScore table."""
    analysis = ResumeAnalysis(
        candidate_email=candidate_email,
        jd_snippet=jd_text[:500],
        match_score=result.get("match_score", 0),
        matched_skills=json.dumps(result.get("matched_skills", [])),
        missing_skills=json.dumps(result.get("missing_skills", [])),
        recommendation=result.get("hiring_recommendation", ""),
    )
    db.add(analysis)

    prev_count = db.query(ServiceScore).filter(
        ServiceScore.candidate_email == candidate_email,
        ServiceScore.service_type == "resume",
    ).count()

    last = db.query(ServiceScore).filter(
        ServiceScore.candidate_email == candidate_email,
        ServiceScore.service_type == "resume",
    ).order_by(ServiceScore.created_at.desc()).first()

    score = float(result.get("match_score", 0))
    is_improvement = 1 if (last and score > last.score) else 0

    db.add(ServiceScore(
        candidate_email=candidate_email,
        service_type="resume",
        score=score,
        raw_score=score,
        label=result.get("hiring_recommendation", "Resume Analysis"),
        details=json.dumps({
            "matched_skills":  result.get("matched_skills", []),
            "missing_skills":  result.get("missing_skills", []),
            "strongest_areas": result.get("strongest_areas", []),
            "red_flags":       result.get("red_flags", []),
        }),
        is_improvement=is_improvement,
        session_number=prev_count + 1,
    ))
    db.commit()


@router.post("/upload-and-analyze", response_model=ResumeAnalyzeResponse)
async def upload_and_analyze(
    file:            UploadFile = File(...),
    candidate_email: str        = Form(...),
    jd_text:         str        = Form(...),
    db:              Session    = Depends(get_db),
):
    """One-shot: upload resume + JD → direct LLM analysis. DB saved only on success."""
    candidate = db.query(Candidate).filter(Candidate.email == candidate_email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found. Register first.")
    if len(jd_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Job description too short (min 50 chars).")

    try:
        file_bytes = await file.read()

        # ── Step 1: LLM analysis — no DB write yet ────────────────────────
        result = analyze_resume_from_bytes(file_bytes, file.filename, jd_text, candidate_email)

        # ── Step 2: Save to DB only after success ─────────────────────────
        candidate.resume_text = result.get("resume_text", "")[:5000]
        db.commit()
        _save_resume_score(db, candidate_email, result, jd_text)

        return ResumeAnalyzeResponse(
            match_score=result.get("match_score"),
            matched_skills=result.get("matched_skills", []),
            missing_skills=result.get("missing_skills", []),
            required_skills=result.get("required_skills", []),
            explanation=result.get("explanation"),
            hiring_recommendation=result.get("hiring_recommendation"),
            chunks_used=0,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Resume analysis failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Analysis failed: {str(e)}. "
                   "If using Ollama, try increasing OLLAMA_TIMEOUT in .env or use a smaller model."
        )


@router.post("/analyze-text", response_model=ResumeAnalyzeResponse)
async def analyze_stored_resume(
    request: ResumeTextAnalyzeRequest,
    db:      Session = Depends(get_db),
):
    """Re-analyze stored resume text against a new JD (no file upload needed)."""
    candidate = db.query(Candidate).filter(Candidate.email == request.candidate_email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    if not candidate.resume_text:
        raise HTTPException(status_code=400, detail="No resume on file. Use /resume/upload-and-analyze first.")

    try:
        result = analyze_resume_direct(candidate.resume_text, request.jd_text)
        _save_resume_score(db, request.candidate_email, result, request.jd_text)
        return ResumeAnalyzeResponse(
            match_score=result.get("match_score"),
            matched_skills=result.get("matched_skills", []),
            missing_skills=result.get("missing_skills", []),
            required_skills=result.get("required_skills", []),
            explanation=result.get("explanation"),
            hiring_recommendation=result.get("hiring_recommendation"),
            chunks_used=0,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
async def resume_history(
    email: str = Query(...),
    db:    Session = Depends(get_db),
):
    """Return all past resume analyses for a candidate."""
    rows = db.query(ResumeAnalysis).filter(
        ResumeAnalysis.candidate_email == email
    ).order_by(ResumeAnalysis.analyzed_at.desc()).all()

    return [
        {
            "id":             r.id,
            "match_score":    r.match_score,
            "recommendation": r.recommendation,
            "jd_snippet":     r.jd_snippet,
            "matched_skills": json.loads(r.matched_skills or "[]"),
            "missing_skills": json.loads(r.missing_skills or "[]"),
            "analyzed_at":    r.analyzed_at.isoformat(),
        }
        for r in rows
    ]
