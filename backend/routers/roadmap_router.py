"""
routers/roadmap_router.py — Learning roadmap progress and suggestions.

GET  /roadmap/progress  — fetch candidate's roadmap completion
POST /roadmap/complete  — mark a topic as completed
GET  /roadmap/suggest   — RAG-based next-step recommendations
"""

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel
from loguru import logger

from backend.db.database import get_db
from backend.models.candidate import Candidate
from backend.models.roadmap import RoadmapProgress
from backend.rag.roadmap_rag import suggest_next_steps, ROADMAP
from backend.rag.memory_rag import get_weak_concepts
from backend.schemas.schemas import RoadmapProgressResponse, RoadmapSuggestResponse

router = APIRouter(prefix="/roadmap", tags=["Roadmap"])


class TopicCompleteRequest(BaseModel):
    candidate_email: str
    stage:           str   # beginner | intermediate | advanced
    topic:           str
    score:           int   = 0


@router.get("/progress", response_model=RoadmapProgressResponse)
async def get_progress(
    email: str = Query(...),
    db:    Session = Depends(get_db),
):
    """Return roadmap completion status for all stages."""
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    rows = db.query(RoadmapProgress).filter(
        RoadmapProgress.candidate_id == email
    ).all()

    completed_map = {r.topic: r for r in rows}
    stages_data = {}

    for stage, topics in ROADMAP.items():
        completed_topics = [r.topic for r in rows if r.stage == stage and r.is_completed]
        stages_data[stage] = {
            "total":     len(topics),
            "completed": len(completed_topics),
            "topics": [
                {
                    "topic":     t["topic"],
                    "completed": t["topic"] in completed_topics,
                    "score":     completed_map.get(t["topic"], RoadmapProgress()).score or 0,
                    "description": t["description"],
                }
                for t in topics
            ],
        }

    total_topics    = sum(len(t) for t in ROADMAP.values())
    completed_count = sum(1 for r in rows if r.is_completed)

    return RoadmapProgressResponse(
        total_topics=total_topics,
        completed_count=completed_count,
        stages=stages_data,
    )


@router.post("/complete")
async def mark_topic_complete(
    request: TopicCompleteRequest,
    db:      Session = Depends(get_db),
):
    """Mark a roadmap topic as completed for a candidate."""
    candidate = db.query(Candidate).filter(Candidate.email == request.candidate_email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    # Validate stage and topic
    if request.stage not in ROADMAP:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {request.stage}")

    valid_topics = [t["topic"] for t in ROADMAP[request.stage]]
    if request.topic not in valid_topics:
        raise HTTPException(status_code=400, detail=f"Topic '{request.topic}' not found in stage '{request.stage}'")

    # Upsert progress row
    existing = db.query(RoadmapProgress).filter(
        RoadmapProgress.candidate_id == request.candidate_email,
        RoadmapProgress.topic == request.topic,
    ).first()

    if existing:
        existing.is_completed = True
        existing.score        = request.score
    else:
        progress = RoadmapProgress(
            candidate_id=request.candidate_email,
            stage=request.stage,
            topic=request.topic,
            is_completed=True,
            score=request.score,
        )
        db.add(progress)

    # Auto-advance candidate stage if all topics in current stage done
    stage_topics = [t["topic"] for t in ROADMAP[request.stage]]
    completed_in_stage = db.query(RoadmapProgress).filter(
        RoadmapProgress.candidate_id == request.candidate_email,
        RoadmapProgress.stage == request.stage,
        RoadmapProgress.is_completed == True,
    ).count()

    stage_order = ["beginner", "intermediate", "advanced"]
    if completed_in_stage >= len(stage_topics):
        current_idx = stage_order.index(request.stage)
        if current_idx < len(stage_order) - 1:
            candidate.roadmap_stage = stage_order[current_idx + 1]
            logger.info(f"{request.candidate_email} advanced to {candidate.roadmap_stage} stage!")

    db.commit()
    return {"message": f"Topic '{request.topic}' marked complete", "stage": request.stage}


@router.get("/suggest", response_model=RoadmapSuggestResponse)
async def suggest_topics(
    email: str = Query(...),
    db:    Session = Depends(get_db),
):
    """
    RAG-powered next-step suggestions:
    - Retrieve current progress
    - Fetch weak concepts from memory
    - LLM generates personalized recommendations
    """
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    current_stage = candidate.roadmap_stage or "beginner"

    completed_topics = [
        r.topic for r in
        db.query(RoadmapProgress).filter(
            RoadmapProgress.candidate_id == email,
            RoadmapProgress.is_completed == True,
        ).all()
    ]

    weak_concepts = get_weak_concepts(email, top_k=5)

    try:
        suggestions = suggest_next_steps(
            candidate_email=email,
            current_stage=current_stage,
            completed_topics=completed_topics,
            weak_topics=weak_concepts,
        )
        return RoadmapSuggestResponse(**suggestions)
    except Exception as e:
        logger.error(f"Roadmap suggest failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
