"""
routers/candidate_router.py — Candidate registration and insight endpoints.

POST /candidate/register    — create candidate profile
GET  /candidate/insights    — RAG-based performance analysis
GET  /candidate/{email}     — get candidate profile
"""

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from loguru import logger

from backend.db.database import get_db
from backend.models.candidate import Candidate
from backend.rag.memory_rag import generate_insights
from backend.schemas.schemas import (
    CandidateCreate, CandidateResponse,
    InsightsResponse, MessageResponse,
)

router = APIRouter(prefix="/candidate", tags=["Candidate"])


@router.post("/register", response_model=CandidateResponse)
async def register_candidate(
    request: CandidateCreate,
    db:      Session = Depends(get_db),
):
    """Register a new candidate. Email must be unique."""
    existing = db.query(Candidate).filter(Candidate.email == request.email).first()
    if existing:
        # Return existing candidate (idempotent)
        logger.info(f"Candidate {request.email} already exists — returning profile")
        return existing

    candidate = Candidate(
        name=request.name,
        email=request.email,
        target_role=request.target_role,
    )
    db.add(candidate)
    db.commit()
    db.refresh(candidate)

    logger.info(f"Registered new candidate: {request.email}")
    return candidate


@router.get("/insights", response_model=InsightsResponse)
async def get_candidate_insights(
    email: str = Query(..., description="Candidate email"),
    db:    Session = Depends(get_db),
):
    """
    Generate AI-powered insights using candidate memory (Strong RAG):
    - Retrieve past patterns from ChromaDB
    - LLM generates weakness analysis + improvement plan + readiness prediction
    """
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    try:
        insights = generate_insights(email)
        return InsightsResponse(**insights)
    except Exception as e:
        logger.error(f"Insights generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{email}", response_model=CandidateResponse)
async def get_candidate(
    email: str,
    db:    Session = Depends(get_db),
):
    """Fetch candidate profile by email."""
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return candidate
