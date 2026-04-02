"""
models/candidate.py — Candidate profile and session tracking.
"""

import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from backend.db.database import Base


class Candidate(Base):
    __tablename__ = "candidates"

    id            = Column(Integer, primary_key=True, index=True)
    name          = Column(String(120), nullable=False)
    email         = Column(String(200), unique=True, index=True, nullable=False)
    resume_text   = Column(Text, nullable=True)     # raw parsed resume text
    target_role   = Column(String(120), nullable=True)
    created_at    = Column(DateTime, default=datetime.datetime.utcnow)

    # Aggregated stats (updated after each session)
    total_sessions       = Column(Integer, default=0)
    avg_score            = Column(Float, default=0.0)
    current_difficulty   = Column(String(20), default="easy")  # easy/medium/hard — matches DSA question difficulties
    roadmap_stage        = Column(String(50), default="beginner")


class CandidateSession(Base):
    """One complete interview / assessment session per candidate."""
    __tablename__ = "candidate_sessions"

    id              = Column(Integer, primary_key=True, index=True)
    candidate_id    = Column(Integer, index=True, nullable=False)
    session_type    = Column(String(50))      # "technical" | "communication" | "resume"
    score           = Column(Float, default=0.0)
    feedback        = Column(Text, nullable=True)
    started_at      = Column(DateTime, default=datetime.datetime.utcnow)
    ended_at        = Column(DateTime, nullable=True)
