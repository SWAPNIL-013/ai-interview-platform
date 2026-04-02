"""
models/score_tracking.py — Unified score tracking across ALL services.

Every interaction across Resume, Assessment, Communication, Roadmap
writes a row here. The analytics dashboard reads from this table.
"""

import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON
from backend.db.database import Base


class ServiceScore(Base):
    """
    One row per scored interaction — across every service.
    service_type: "resume" | "assessment" | "communication" | "roadmap"
    """
    __tablename__ = "service_scores"

    id              = Column(Integer, primary_key=True, index=True)
    candidate_email = Column(String(200), index=True, nullable=False)
    service_type    = Column(String(50),  index=True, nullable=False)

    # Shared fields
    score           = Column(Float, default=0.0)       # normalised 0–100
    raw_score       = Column(Float, default=0.0)       # original scale (0-10, 0-100)
    label           = Column(String(200), nullable=True)  # question title / jd role / topic

    # Service-specific payload stored as JSON
    details         = Column(Text, nullable=True)      # JSON string

    # Trend helpers
    is_improvement  = Column(Integer, default=0)       # 1 = better than last attempt
    session_number  = Column(Integer, default=1)       # nth attempt at this service

    created_at      = Column(DateTime, default=datetime.datetime.utcnow)


class ResumeAnalysis(Base):
    """Full history of every resume analysis run."""
    __tablename__ = "resume_analyses"

    id              = Column(Integer, primary_key=True, index=True)
    candidate_email = Column(String(200), index=True, nullable=False)
    jd_snippet      = Column(String(500), nullable=True)   # first 500 chars of JD
    match_score     = Column(Float, default=0.0)
    matched_skills  = Column(Text, nullable=True)          # JSON list
    missing_skills  = Column(Text, nullable=True)          # JSON list
    recommendation  = Column(String(100), nullable=True)
    analyzed_at     = Column(DateTime, default=datetime.datetime.utcnow)


class CommunicationAssessment(Base):
    """Full history of every communication assessment (voice or text)."""
    __tablename__ = "communication_assessments"

    id                          = Column(Integer, primary_key=True, index=True)
    candidate_email             = Column(String(200), index=True, nullable=False)
    assessment_mode             = Column(String(20), default="voice")  # voice | text
    transcript                  = Column(Text, nullable=True)
    context                     = Column(String(200), nullable=True)

    # Scores (0–10)
    grammar_score               = Column(Float, default=0.0)
    clarity_score               = Column(Float, default=0.0)
    confidence_score            = Column(Float, default=0.0)
    technical_articulation_score = Column(Float, default=0.0)
    conciseness_score           = Column(Float, default=0.0)
    overall_score               = Column(Float, default=0.0)

    feedback                    = Column(Text, nullable=True)
    assessed_at                 = Column(DateTime, default=datetime.datetime.utcnow)
