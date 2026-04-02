"""
routers/analytics_router.py — Unified analytics API for the dashboard.

GET /analytics/summary      — all KPIs in one shot
GET /analytics/scores       — time-series scores per service
GET /analytics/breakdown    — per-service detailed breakdown
GET /analytics/progress     — improvement trend (up/down/flat)
"""

import json
from datetime import datetime, timedelta
from typing import List, Dict, Any
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
from loguru import logger

from backend.db.database import get_db
from backend.models.score_tracking import ServiceScore, ResumeAnalysis, CommunicationAssessment
from backend.models.assessment import AssessmentAttempt
from backend.models.roadmap import RoadmapProgress
from backend.models.candidate import Candidate
from backend.rag.roadmap_rag import ROADMAP

router = APIRouter(prefix="/analytics", tags=["Analytics Dashboard"])


def _safe_avg(values: List[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


@router.get("/summary")
async def get_summary(
    email: str = Query(...),
    db:    Session = Depends(get_db),
):
    """
    One-shot dashboard summary — all KPIs across every service.
    Returns everything the analytics dashboard needs in a single call.
    """
    # ── Candidate profile ──────────────────────────────────────────────────
    candidate = db.query(Candidate).filter(Candidate.email == email).first()
    if not candidate:
        return {"error": "Candidate not found"}

    # ── Resume analyses ────────────────────────────────────────────────────
    resume_rows = db.query(ResumeAnalysis).filter(
        ResumeAnalysis.candidate_email == email
    ).order_by(ResumeAnalysis.analyzed_at.asc()).all()

    resume_scores    = [r.match_score for r in resume_rows]
    latest_resume    = resume_rows[-1] if resume_rows else None
    best_resume      = max(resume_scores) if resume_scores else 0

    # ── Assessment attempts ────────────────────────────────────────────────
    attempts = db.query(AssessmentAttempt).filter(
        AssessmentAttempt.candidate_id == email
    ).order_by(AssessmentAttempt.submitted_at.asc()).all()

    attempt_scores   = [a.score for a in attempts]
    correct_count    = sum(1 for a in attempts if a.is_correct)
    latest_attempt   = attempts[-1] if attempts else None
    best_attempt     = max(attempt_scores) if attempt_scores else 0
    avg_attempt      = _safe_avg(attempt_scores)

    # Difficulty distribution
    diff_dist = {"easy": 0, "medium": 0, "hard": 0}
    for a in attempts:
        d = (a.difficulty or "easy").lower()
        if d in diff_dist:
            diff_dist[d] += 1

    # Tags frequency (weak vs strong areas)
    tag_scores: Dict[str, List[float]] = {}
    for a in attempts:
        for tag in (a.tags or "").split(","):
            tag = tag.strip()
            if tag:
                tag_scores.setdefault(tag, []).append(a.score)
    tag_avg = {t: _safe_avg(s) for t, s in tag_scores.items()}
    sorted_tags = sorted(tag_avg.items(), key=lambda x: x[1])
    weak_tags   = [t for t, _ in sorted_tags[:3]]
    strong_tags = [t for t, _ in sorted_tags[-3:]][::-1]

    # ── Communication assessments ──────────────────────────────────────────
    comm_rows = db.query(CommunicationAssessment).filter(
        CommunicationAssessment.candidate_email == email
    ).order_by(CommunicationAssessment.assessed_at.asc()).all()

    comm_scores      = [r.overall_score for r in comm_rows]
    latest_comm      = comm_rows[-1] if comm_rows else None
    best_comm        = max(comm_scores) if comm_scores else 0
    avg_comm         = _safe_avg(comm_scores)
    voice_count      = sum(1 for r in comm_rows if r.assessment_mode == "voice")
    text_count       = len(comm_rows) - voice_count

    # ── Roadmap progress ───────────────────────────────────────────────────
    roadmap_rows = db.query(RoadmapProgress).filter(
        RoadmapProgress.candidate_id == email
    ).all()
    completed_topics  = [r.topic for r in roadmap_rows if r.is_completed]
    total_topics      = sum(len(t) for t in ROADMAP.values())
    roadmap_pct       = round(len(completed_topics) / total_topics * 100, 1) if total_topics else 0

    # ── Overall health score (composite) ──────────────────────────────────
    # Weighted: assessment 40%, resume 30%, communication 30%
    parts = []
    if avg_attempt:       parts.append(avg_attempt * 10 * 0.4)    # 0-10 → 0-100, weight 40%
    if resume_scores:     parts.append(_safe_avg(resume_scores) * 0.3)
    if comm_scores:       parts.append(_safe_avg(comm_scores) * 10 * 0.3)
    overall_health = round(sum(parts) / max(len(parts) * 0.3 + 0.4 * bool(avg_attempt), 1), 1) if parts else 0

    # ── Score trends (last 7 days vs previous 7 days) ─────────────────────
    now  = datetime.utcnow()
    week_ago = now - timedelta(days=7)
    two_weeks_ago = now - timedelta(days=14)

    recent_attempts = [a for a in attempts if a.submitted_at and a.submitted_at >= week_ago]
    older_attempts  = [a for a in attempts if a.submitted_at and two_weeks_ago <= a.submitted_at < week_ago]
    trend_assessment = (
        "improving"  if (recent_attempts and older_attempts and
                        _safe_avg([a.score for a in recent_attempts]) >
                        _safe_avg([a.score for a in older_attempts]))
        else "declining" if (recent_attempts and older_attempts and
                            _safe_avg([a.score for a in recent_attempts]) <
                            _safe_avg([a.score for a in older_attempts]))
        else "stable"
    )

    # ── Time-series for sparklines ─────────────────────────────────────────
    resume_series = [
        {"date": r.analyzed_at.strftime("%Y-%m-%d"), "score": r.match_score}
        for r in resume_rows[-10:]
    ]
    attempt_series = [
        {"date": a.submitted_at.strftime("%Y-%m-%d") if a.submitted_at else "",
         "score": round(a.score * 10, 1), "difficulty": a.difficulty}
        for a in attempts[-20:]
    ]
    comm_series = [
        {"date": r.assessed_at.strftime("%Y-%m-%d"), "score": round(r.overall_score * 10, 1),
         "mode": r.assessment_mode}
        for r in comm_rows[-10:]
    ]

    return {
        "candidate": {
            "name":              candidate.name,
            "email":             candidate.email,
            "target_role":       candidate.target_role,
            "current_difficulty": candidate.current_difficulty,
            "roadmap_stage":     candidate.roadmap_stage,
            "member_since":      candidate.created_at.strftime("%b %Y"),
        },
        "overview": {
            "overall_health_score":  overall_health,
            "total_activities":      len(resume_rows) + len(attempts) + len(comm_rows),
            "assessment_trend":      trend_assessment,
        },
        "resume": {
            "total_analyses":    len(resume_rows),
            "latest_score":      latest_resume.match_score if latest_resume else None,
            "best_score":        best_resume,
            "avg_score":         _safe_avg(resume_scores),
            "latest_recommendation": latest_resume.recommendation if latest_resume else None,
            "series":            resume_series,
        },
        "assessment": {
            "total_questions":   len(attempts),
            "correct_answers":   correct_count,
            "accuracy_pct":      round(correct_count / len(attempts) * 100, 1) if attempts else 0,
            "avg_score":         avg_attempt,
            "best_score":        round(best_attempt * 10, 1),
            "latest_score":      round(latest_attempt.score * 10, 1) if latest_attempt else None,
            "difficulty_distribution": diff_dist,
            "weak_topics":       weak_tags,
            "strong_topics":     strong_tags,
            "series":            attempt_series,
        },
        "communication": {
            "total_assessments": len(comm_rows),
            "voice_sessions":    voice_count,
            "text_sessions":     text_count,
            "avg_score":         avg_comm,
            "best_score":        best_comm,
            "latest_score":      latest_comm.overall_score if latest_comm else None,
            "latest_breakdown":  {
                "grammar":    latest_comm.grammar_score,
                "clarity":    latest_comm.clarity_score,
                "confidence": latest_comm.confidence_score,
                "technical":  latest_comm.technical_articulation_score,
                "conciseness": latest_comm.conciseness_score,
            } if latest_comm else {},
            "series": comm_series,
        },
        "roadmap": {
            "completed_topics": len(completed_topics),
            "total_topics":     total_topics,
            "completion_pct":   roadmap_pct,
            "current_stage":    candidate.roadmap_stage or "beginner",
        },
        "service_scores_timeline": _get_all_scores_timeline(email, db),
    }


def _get_all_scores_timeline(email: str, db: Session) -> List[Dict]:
    """Return unified sorted timeline of scores across all services."""
    rows = db.query(ServiceScore).filter(
        ServiceScore.candidate_email == email
    ).order_by(ServiceScore.created_at.asc()).all()

    return [
        {
            "date":    r.created_at.strftime("%Y-%m-%d"),
            "service": r.service_type,
            "score":   round(r.score, 1),
            "label":   r.label or "",
            "session": r.session_number,
            "improved": bool(r.is_improvement),
        }
        for r in rows
    ]


@router.get("/scores")
async def get_scores_timeline(
    email:   str = Query(...),
    service: str = Query(default="all"),  # all | resume | assessment | communication
    db:      Session = Depends(get_db),
):
    """Time-series of scores filtered by service type."""
    query = db.query(ServiceScore).filter(ServiceScore.candidate_email == email)
    if service != "all":
        query = query.filter(ServiceScore.service_type == service)
    rows = query.order_by(ServiceScore.created_at.asc()).all()

    return [
        {
            "id":      r.id,
            "date":    r.created_at.isoformat(),
            "service": r.service_type,
            "score":   round(r.score, 1),
            "label":   r.label,
            "session": r.session_number,
            "improved": bool(r.is_improvement),
            "details": json.loads(r.details or "{}"),
        }
        for r in rows
    ]
