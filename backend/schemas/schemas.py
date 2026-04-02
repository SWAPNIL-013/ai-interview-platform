"""
schemas/schemas.py — Pydantic v2 request/response models.

All API input validation and output serialization happens here.
Keep schemas separate from ORM models (separation of concerns).
"""

from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Any, Dict
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# CANDIDATE
# ─────────────────────────────────────────────────────────────────────────────

class CandidateCreate(BaseModel):
    name:        str        = Field(..., min_length=2, max_length=120)
    email:       str        = Field(..., description="Candidate email (unique ID)")
    target_role: Optional[str] = Field(None, max_length=120)


class CandidateResponse(BaseModel):
    id:                  int
    name:                str
    email:               str
    target_role:         Optional[str]
    total_sessions:      int
    avg_score:           float
    current_difficulty:  str
    roadmap_stage:       str
    created_at:          datetime

    model_config = {"from_attributes": True}


# ─────────────────────────────────────────────────────────────────────────────
# RESUME SCREENING
# ─────────────────────────────────────────────────────────────────────────────

class ResumeAnalyzeRequest(BaseModel):
    candidate_email: str  = Field(..., description="Candidate email (must exist)")
    jd_text:         str  = Field(..., min_length=50, description="Full job description text")


class ResumeAnalyzeResponse(BaseModel):
    match_score:           Optional[float]       = None
    matched_skills:        List[str]              = []
    missing_skills:        List[str]              = []
    required_skills:       List[str]              = []
    explanation:           Optional[str]          = None
    hiring_recommendation: Optional[str]          = None
    chunks_used:           int                    = 0
    error:                 Optional[str]          = None


# ─────────────────────────────────────────────────────────────────────────────
# TECHNICAL ASSESSMENT
# ─────────────────────────────────────────────────────────────────────────────

class AssessmentStartRequest(BaseModel):
    candidate_email: str
    topic_preference: Optional[str] = Field(
        None, description="Optional topic hint e.g. 'graphs', 'dynamic programming'"
    )


class AssessmentStartResponse(BaseModel):
    session_id:   int
    question_id:  str
    title:        str
    question:     str
    difficulty:   str
    tags:         List[str]
    example:      Optional[str] = None
    hint:         Optional[str] = None
    message:      str           = "Assessment started"


class AnswerSubmitRequest(BaseModel):
    candidate_email: str
    session_id:      int
    question_id:     str
    answer:          str  = Field(..., min_length=10, description="Candidate's answer/code")
    hints_used:      int  = Field(default=0, ge=0)


class AnswerSubmitResponse(BaseModel):
    score:                    float
    is_correct:               bool
    feedback:                 str
    strengths:                List[str]          = []
    weaknesses:               List[str]          = []
    optimal_approach:         Optional[str]      = None
    next_difficulty:          str
    difficulty_change_reason: str
    communication_eval:       Optional[Dict]     = None


class HintRequest(BaseModel):
    question_id: str
    hint_level:  int = Field(default=1, ge=1, le=3)


# ─────────────────────────────────────────────────────────────────────────────
# CANDIDATE INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────

class InsightsResponse(BaseModel):
    overall_score:                Optional[float]    = None
    readiness_level:              Optional[str]      = None
    weak_topics:                  List[str]          = []
    strong_topics:                List[str]          = []
    recurring_mistakes:           List[str]          = []
    improvement_plan:             List[Dict]         = []
    readiness_prediction:         Optional[str]      = None
    recommended_next_topics:      List[str]          = []
    history_entries_analyzed:     int                = 0
    has_data:                     bool               = False
    message:                      Optional[str]      = None


# ─────────────────────────────────────────────────────────────────────────────
# ROADMAP
# ─────────────────────────────────────────────────────────────────────────────

class RoadmapProgressResponse(BaseModel):
    total_topics:    int
    completed_count: int
    stages:          Dict[str, Any]


class RoadmapSuggestResponse(BaseModel):
    current_stage:     str
    completed_count:   int
    recommendations:   List[Dict]  = []
    raw:               Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# COMMUNICATION EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

class CommunicationEvalRequest(BaseModel):
    text:    str  = Field(..., min_length=20, description="Text to evaluate")
    context: str  = Field(default="technical interview answer")


class CommunicationEvalResponse(BaseModel):
    grammar_score:                Optional[float] = None
    clarity_score:                Optional[float] = None
    confidence_score:             Optional[float] = None
    technical_articulation_score: Optional[float] = None
    conciseness_score:            Optional[float] = None
    overall_score:                Optional[float] = None
    grammar_issues:               List[str]       = []
    strengths:                    List[str]       = []
    improvements:                 List[str]       = []
    corrected_example:            Optional[str]   = None
    overall_feedback:             Optional[str]   = None
    error:                        Optional[str]   = None


# ─────────────────────────────────────────────────────────────────────────────
# GENERIC
# ─────────────────────────────────────────────────────────────────────────────

class MessageResponse(BaseModel):
    message: str
    data:    Optional[Any] = None


class ErrorResponse(BaseModel):
    error:   str
    detail:  Optional[str] = None
