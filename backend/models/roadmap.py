"""
models/roadmap.py — Tracks a candidate's learning roadmap progress.
"""

import datetime
from sqlalchemy import Column, Integer, String, DateTime, Boolean, Text
from backend.db.database import Base


class RoadmapProgress(Base):
    """One row per (candidate, topic) pair — tracks completion status."""
    __tablename__ = "roadmap_progress"

    id              = Column(Integer, primary_key=True, index=True)
    candidate_id    = Column(Integer, index=True, nullable=False)
    stage           = Column(String(50))     # beginner / intermediate / advanced
    topic           = Column(String(200))    # e.g. "Arrays", "Dynamic Programming"
    is_completed    = Column(Boolean, default=False)
    score           = Column(Integer, default=0)   # 0–100
    notes           = Column(Text, nullable=True)
    updated_at      = Column(DateTime, default=datetime.datetime.utcnow,
                             onupdate=datetime.datetime.utcnow)
