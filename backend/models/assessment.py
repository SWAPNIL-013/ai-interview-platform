"""
models/assessment.py — Individual question attempts stored per candidate.
"""

import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean
from backend.db.database import Base


class AssessmentAttempt(Base):
    """Stores each answer a candidate submits during a technical assessment."""
    __tablename__ = "assessment_attempts"

    id              = Column(Integer, primary_key=True, index=True)
    candidate_id    = Column(Integer, index=True, nullable=False)
    session_id      = Column(Integer, index=True, nullable=True)

    question_id     = Column(String(50), nullable=False)   # maps to DSA dataset
    question_text   = Column(Text)
    difficulty      = Column(String(20))                   # easy/medium/hard
    tags            = Column(String(200))                  # comma-separated

    candidate_answer = Column(Text, nullable=True)
    score            = Column(Float, default=0.0)          # 0–10
    feedback         = Column(Text, nullable=True)
    hints_used       = Column(Integer, default=0)
    is_correct       = Column(Boolean, default=False)

    submitted_at    = Column(DateTime, default=datetime.datetime.utcnow)
